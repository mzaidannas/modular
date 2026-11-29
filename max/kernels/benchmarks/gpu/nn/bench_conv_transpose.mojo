# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Benchmark 2D transposed convolution on the CPU against the GPU.

For each shape and dtype (fp32, then bf16), times the register-tiled CPU
kernel (`conv_transposed_cpu`) and the GPU dispatcher (`conv_transposed_gpu`)
in NHWC / RSFC, and the GPU again in NCHW / CFRS. Off NVIDIA the dispatcher
runs NHWC shapes it can serve as stride-phase forward convolutions on the
Apple M5 Neural Accelerators (`m5_mma` rows), filters equal to their stride
as one GEMM on them (`m5_gemm` rows), and everything else on the native
gather kernel. bf16 always takes the M5 paths; fp32 does unless
`MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL=0`, since the M5 MMA reads fp32 as
fp19. The gather kernel is also timed on its own as the baseline. Each GPU
NHWC result is checked before its time is reported.

FLOPs count every multiply-add of the uncropped transposed convolution,
`2 * N * H * W * C_in * C_out * R * S`, the same work the CPU kernel's
scatter does.

Usage:
    ./bazelw run //max/kernels/benchmarks:gpu/nn/bench_conv_transpose
    ./bazelw run //max/kernels/benchmarks:gpu/nn/bench_conv_transpose -- \\
        --cpu=False --max_runtime_secs=2
"""

from std.os import getenv
from std.benchmark import (
    Bench,
    BenchConfig,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
    keep,
)
from internal_utils import arg_parse
from layout import Coord, TileTensor, row_major
from layout._fillers import random
from max.benchmark import bencher_iter_custom
from max.gpu.host import DeviceContext
from nn.conv.conv_transpose import (
    conv_transposed_cpu,
    conv_transposed_gpu,
    conv_transposed_gpu_gather,
)
from nn.conv.conv_utils import no_conv_simd_epilogue_fn

from std.utils.index import IndexList


def bench_conv_transpose[
    dtype: DType
](
    ctx: DeviceContext[],
    mut b: Bench,
    n: Int,
    h: Int,
    w: Int,
    c: Int,
    f: Int,
    r: Int,
    s: Int,
    stride: Int,
    pad_h: Int,
    pad_w: Int,
    run_cpu: Bool,
) raises:
    var ho = (h - 1) * stride + r - 2 * pad_h
    var wo = (w - 1) * stride + s - 2 * pad_w
    var input_size = n * h * w * c
    var filter_size = r * s * f * c
    var output_size = n * ho * wo * f
    var flops = 2 * n * h * w * c * f * r * s

    # The native kernel stages a block's filter slice in shared memory when
    # `R * S * 4 * C_in` elements fit in 4096.
    var gpu_path = "staged" if r * s * 4 * c <= 4096 else "global"
    # Mirrors the gates of the M5 Neural Accelerator path in the dispatcher.
    var min_taps = (r // stride) * (s // stride)
    # fp32 takes the M5 paths under the default lossy-fp32 policy.
    var m5_dtype = dtype == .bfloat16 or (
        dtype == .float32
        and getenv("MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL", "1") != "0"
    )
    var m5_mma = (
        m5_dtype
        and ctx.target.is_apple_gpu()
        and ctx.compute_capability() >= 5
        and r >= stride
        and s >= stride
        and min_taps >= 2
        and min_taps * c >= 16
    )
    # Mirrors the gates of the M5 GEMM path (filter equal to stride).
    var m5_gemm = (
        m5_dtype
        and ctx.target.is_apple_gpu()
        and ctx.compute_capability() >= 5
        and r == stride
        and s == stride
        and n * h * w > 1
        and r * s * f >= 64
        and c >= 16
    )
    var m5_path = String(
        "m5_gemm" if m5_gemm else ("m5_mma" if m5_mma else gpu_path)
    )
    # NCHW runs on channels-last copies from 32 input channels, or for bf16
    # shapes the M5 polyphase path serves; otherwise on the NCHW gather kernel.
    var nchw_path = String("via_nhwc_", m5_path) if (
        c >= 32 or (m5_mma and dtype == .bfloat16)
    ) else gpu_path
    var shape_id = String(
        dtype,
        "/N=",
        n,
        "/HxW=",
        h,
        "x",
        w,
        "/Cin=",
        c,
        "/Cout=",
        f,
        "/RxS=",
        r,
        "x",
        s,
        "/stride=",
        stride,
        "/pad=",
        pad_h,
        "x",
        pad_w,
        "/out=",
        ho,
        "x",
        wo,
    )

    var input_host = ctx.enqueue_create_host_buffer[dtype](input_size)
    var filter_host = ctx.enqueue_create_host_buffer[dtype](filter_size)
    var cpu_out_host = ctx.enqueue_create_host_buffer[dtype](output_size)
    var gpu_out_host = ctx.enqueue_create_host_buffer[dtype](output_size)
    ctx.synchronize()

    var input_cpu = TileTensor(
        input_host, row_major(Coord(IndexList[4](n, h, w, c)))
    )
    var filter_cpu = TileTensor(
        filter_host, row_major(Coord(IndexList[4](r, s, f, c)))
    )
    var output_cpu = TileTensor(
        cpu_out_host, row_major(Coord(IndexList[4](n, ho, wo, f)))
    )
    random(input_cpu)
    random(filter_cpu)

    var d_input = ctx.enqueue_create_buffer[dtype](input_size)
    var d_filter = ctx.enqueue_create_buffer[dtype](filter_size)
    var d_output = ctx.enqueue_create_buffer[dtype](output_size)
    ctx.enqueue_copy(d_input, input_host)
    ctx.enqueue_copy(d_filter, filter_host)
    ctx.synchronize()

    if run_cpu:

        @inline(.always)
        def cpu_bench(
            mut bencher: Bencher,
        ) raises {var input_cpu, var filter_cpu, var output_cpu, imm}:
            @inline(.always)
            def run() raises {imm}:
                conv_transposed_cpu[
                    filter_packed=False,
                    filter_is_cfrs=False,
                    has_epilogue_fusion=False,
                ](
                    output_cpu,
                    input_cpu.as_imm(),
                    filter_cpu,
                    Coord(stride, stride),
                    Coord(1, 1),
                    Coord(0, 0),
                    Coord(pad_h, pad_h),
                    Coord(pad_w, pad_w),
                    no_conv_simd_epilogue_fn,
                )
                keep(output_cpu.ptr)

            bencher.iter(run)

        b.bench_function(
            cpu_bench,
            BenchId("conv_transpose_cpu_nhwc", input_id=shape_id),
            [ThroughputMeasure(BenchMetric.flops, flops)],
        )

    comptime for layout_idx in range(2):
        comptime channels_first = layout_idx == 1
        var input_gpu = TileTensor(
            d_input,
            row_major(
                Coord(
                    IndexList[4](n, c, h, w) if channels_first else IndexList[
                        4
                    ](n, h, w, c)
                )
            ),
        )
        var filter_gpu = TileTensor(
            d_filter,
            row_major(
                Coord(
                    IndexList[4](c, f, r, s) if channels_first else IndexList[
                        4
                    ](r, s, f, c)
                )
            ),
        )
        var output_gpu = TileTensor(
            d_output,
            row_major(
                Coord(
                    IndexList[4](n, f, ho, wo) if channels_first else IndexList[
                        4
                    ](n, ho, wo, f)
                )
            ),
        )

        @inline(.always)
        def gpu_bench(
            mut bencher: Bencher,
        ) raises {var input_gpu, var filter_gpu, var output_gpu, imm}:
            @inline(.always)
            def kernel(ctx: DeviceContext[]) raises {imm}:
                conv_transposed_gpu[
                    dtype,
                    dtype,
                    dtype,
                    channels_first=channels_first,
                    filter_is_cfrs=channels_first,
                ](
                    output_gpu,
                    input_gpu.as_imm(),
                    filter_gpu.as_imm(),
                    Coord(stride, stride),
                    Coord(1, 1),
                    Coord(pad_h, pad_w),
                    ctx,
                )

            bencher_iter_custom(bencher, kernel, ctx)

        comptime if not channels_first:
            # Check the GPU result before timing it. The CPU kernel
            # accumulates in the output dtype, so for bf16 the reference is
            # the gather kernel, which accumulates in fp32.
            var reference = List[Float64](capacity=output_size)
            comptime if dtype == .bfloat16:
                var unit = 1

                @inline(.always)
                def ref_store[
                    _dtype: DType, width: SIMDLength, alignment: Int = 1
                ](coords: Coord, val: SIMD[_dtype, width]) {var output_gpu}:
                    output_gpu.store[width=Int(width), alignment=alignment](
                        coords, val.cast[dtype]()
                    )

                conv_transposed_gpu_gather[dtype](
                    input_gpu.as_imm(),
                    filter_gpu.as_imm(),
                    Coord(n, ho, wo, f),
                    Coord(stride, stride),
                    Coord(unit, unit),
                    Coord(pad_h, pad_w),
                    ref_store,
                    ctx,
                )
                ctx.enqueue_copy(gpu_out_host, d_output)
                ctx.synchronize()
                for i in range(output_size):
                    reference.append(Float64(gpu_out_host[i]))
            else:
                if run_cpu:
                    for i in range(output_size):
                        reference.append(Float64(cpu_out_host[i]))

            if len(reference) == output_size:
                conv_transposed_gpu[dtype, dtype, dtype](
                    output_gpu,
                    input_gpu.as_imm(),
                    filter_gpu.as_imm(),
                    Coord(stride, stride),
                    Coord(1, 1),
                    Coord(pad_h, pad_w),
                    ctx,
                )
                ctx.enqueue_copy(gpu_out_host, d_output)
                ctx.synchronize()
                var max_rel = Float64(0)
                var cpu_rel = Float64(0)
                for i in range(output_size):
                    var scale = max(abs(reference[i]), 1.0)
                    max_rel = max(
                        max_rel,
                        abs(Float64(gpu_out_host[i]) - reference[i]) / scale,
                    )
                    if run_cpu:
                        cpu_rel = max(
                            cpu_rel,
                            abs(Float64(cpu_out_host[i]) - reference[i])
                            / scale,
                        )
                print(
                    "check",
                    shape_id,
                    "gpu_max_rel_err=",
                    max_rel,
                    "cpu_max_rel_err=",
                    cpu_rel,
                )
                # bf16 rounds to 8 mantissa bits; fp32 on the M5 paths reads
                # fp19 inputs (10 bits); the other fp32 paths are exact.
                var tolerance = 2e-2 if dtype == .bfloat16 else (
                    5e-3 if (m5_mma or m5_gemm) else 1e-3
                )
                if max_rel > tolerance:
                    raise Error(
                        "GPU result differs from reference: " + shape_id
                    )

        b.bench_function(
            gpu_bench,
            BenchId(
                String(
                    "conv_transpose_gpu_",
                    "nchw_cfrs" if channels_first else "nhwc_rsfc",
                    "_",
                    nchw_path if channels_first else m5_path,
                ),
                input_id=shape_id,
            ),
            [ThroughputMeasure(BenchMetric.flops, flops)],
        )

        comptime if not channels_first:
            # The gather kernel alone, as the baseline for the M5 paths.
            var unit = 1

            @inline(.always)
            def gather_bench(
                mut bencher: Bencher,
            ) raises {var input_gpu, var filter_gpu, var output_gpu, imm}:
                @inline(.always)
                def store[
                    _dtype: DType, width: SIMDLength, alignment: Int = 1
                ](coords: Coord, val: SIMD[_dtype, width]) {var output_gpu}:
                    output_gpu.store[width=Int(width), alignment=alignment](
                        coords, val.cast[dtype]()
                    )

                @inline(.always)
                def kernel(ctx: DeviceContext[]) raises {imm}:
                    conv_transposed_gpu_gather[dtype](
                        input_gpu.as_imm(),
                        filter_gpu.as_imm(),
                        Coord(n, ho, wo, f),
                        Coord(stride, stride),
                        Coord(unit, unit),
                        Coord(pad_h, pad_w),
                        store,
                        ctx,
                    )

                bencher_iter_custom(bencher, kernel, ctx)

            b.bench_function(
                gather_bench,
                BenchId(
                    String("conv_transpose_gpu_nhwc_rsfc_gather_", gpu_path),
                    input_id=shape_id,
                ),
                [ThroughputMeasure(BenchMetric.flops, flops)],
            )

    _ = input_host^
    _ = filter_host^
    _ = cpu_out_host^
    _ = gpu_out_host^
    _ = d_input^
    _ = d_filter^
    _ = d_output^


def run_sweep[
    dtype: DType
](ctx: DeviceContext[], mut m: Bench, run_cpu: Bool) raises:
    # (N, H, W, C_in, C_out, R, S, stride, pad_h, pad_w)
    # Decoder upsampling (DCGAN / VAE style), 4x4 stride 2.
    bench_conv_transpose[dtype](
        ctx, m, 1, 32, 32, 256, 128, 4, 4, 2, 1, 1, run_cpu
    )
    bench_conv_transpose[dtype](
        ctx, m, 1, 64, 64, 128, 64, 4, 4, 2, 1, 1, run_cpu
    )
    bench_conv_transpose[dtype](
        ctx, m, 1, 128, 128, 64, 32, 4, 4, 2, 1, 1, run_cpu
    )
    # Batched decoder layer.
    bench_conv_transpose[dtype](
        ctx, m, 8, 16, 16, 512, 256, 4, 4, 2, 1, 1, run_cpu
    )
    # U-Net 2x2 stride-2 upsampling (one tap per phase: never M5 MMA).
    bench_conv_transpose[dtype](
        ctx, m, 1, 64, 64, 256, 128, 2, 2, 2, 0, 0, run_cpu
    )
    # Small-channel 3x3 stride 1.
    bench_conv_transpose[dtype](
        ctx, m, 1, 112, 112, 16, 16, 3, 3, 1, 1, 1, run_cpu
    )
    # 1-D vocoder upsampling, `512 -> 1024`, 550 columns, 7 taps.
    bench_conv_transpose[dtype](
        ctx, m, 1, 1, 550, 512, 1024, 1, 7, 1, 0, 3, run_cpu
    )


def main() raises:
    var run_cpu = arg_parse("cpu", True)
    var max_iters = arg_parse("max_iters", 100)
    var max_runtime_secs = arg_parse("max_runtime_secs", 2.0)

    var m = Bench(
        BenchConfig(
            num_repetitions=1,
            num_warmup_iters=2,
            max_iters=max_iters,
            max_runtime_secs=max_runtime_secs,
        )
    )

    with DeviceContext() as ctx:
        run_sweep[DType.float32](ctx, m, run_cpu)
        run_sweep[DType.bfloat16](ctx, m, run_cpu)

    m.dump_report()

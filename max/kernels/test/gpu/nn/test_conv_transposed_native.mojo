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
"""Validates the vendor-neutral gather-based transposed-convolution GPU kernel.

Compares the native gather kernel against the `conv_transpose_naive` CPU
reference on whatever GPU the `DeviceContext` selects. Off NVIDIA, the plain
cases go through `conv_transposed_gpu`, the dispatcher the graph op calls; on
NVIDIA, where that dispatcher picks cuDNN, they call the gather launcher
directly. The fused cases hand the kernel an epilogue that scales each value.
"""

from max.gpu.host import DeviceContext
from layout import Coord, TileTensor, row_major
from layout._fillers import random
from nn.conv.conv_transpose import (
    conv_transpose_naive,
    conv_transposed_gpu,
    conv_transposed_gpu_gather,
)
from std.os import setenv
from std.testing import assert_almost_equal

from std.utils.index import Index, IndexList


def test_conv_transposed_native[
    H: Int,
    W: Int,
    R: Int,
    S: Int,
    in_channels: Int = 1,
    out_channels: Int = 1,
    N: Int = 1,
    stride_val: Int = 1,
    dilation_val: Int = 1,
    pad_val: Int = 0,
    fused: Bool = False,
    channels_first: Bool = False,
    dtype: DType = DType.float32,
    rtol: Float64 = 1e-4,
](ctx: DeviceContext) raises:
    """Compares the native gather kernel against the naive reference for one 2D
    transposed-convolution configuration.

    Parameters:
        H: Input height.
        W: Input width.
        R: Filter height.
        S: Filter width.
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        N: Batch size.
        stride_val: Stride along both spatial axes.
        dilation_val: Dilation along both spatial axes.
        pad_val: Symmetric padding along both spatial axes.
        fused: Whether the kernel stores through an epilogue that doubles
            each value.
        channels_first: Whether the device tensors are NCHW with a CFRS
            filter instead of NHWC with an RSFC filter.
        dtype: Element type used throughout.
        rtol: Relative tolerance against the reference.

    Args:
        ctx: Device context used to launch the kernel.
    """
    comptime HO = stride_val * (H - 1) + dilation_val * (
        R - 1
    ) - 2 * pad_val + 1
    comptime WO = stride_val * (W - 1) + dilation_val * (
        S - 1
    ) - 2 * pad_val + 1

    print(
        "N=",
        N,
        " H=",
        H,
        " W=",
        W,
        " R=",
        R,
        " S=",
        S,
        " Cin=",
        in_channels,
        " Cout=",
        out_channels,
        " stride=",
        stride_val,
        " dilation=",
        dilation_val,
        " pad=",
        pad_val,
        " fused=",
        fused,
        " nchw=",
        channels_first,
        " -> HO=",
        HO,
        " WO=",
        WO,
    )

    comptime input_size = N * H * W * in_channels
    comptime filter_size = R * S * out_channels * in_channels
    comptime output_size = N * HO * WO * out_channels

    # NHWC input, RSFC filter, NHWC output.
    var input_host_ptr = ctx.enqueue_create_host_buffer[dtype](input_size)
    var filter_host_ptr = ctx.enqueue_create_host_buffer[dtype](filter_size)
    var output_ref_ptr = ctx.enqueue_create_host_buffer[dtype](output_size)
    var output_dev_host_ptr = ctx.enqueue_create_host_buffer[dtype](output_size)

    var input_host = TileTensor(
        input_host_ptr, row_major(Coord(IndexList[4](N, H, W, in_channels)))
    )
    var filter_host = TileTensor(
        filter_host_ptr,
        row_major(Coord(IndexList[4](R, S, out_channels, in_channels))),
    )
    random(input_host)
    random(filter_host)
    ctx.synchronize()

    # ---- Reference: naive CPU kernel (NDHWC / QRSFC with D = Q = 1). ----
    conv_transpose_naive[dtype](
        TileTensor(
            output_ref_ptr,
            row_major(Coord(IndexList[5](N, 1, HO, WO, out_channels))),
        ),
        TileTensor(
            input_host_ptr,
            row_major(Coord(IndexList[5](N, 1, H, W, in_channels))),
        ),
        TileTensor(
            filter_host_ptr,
            row_major(Coord(IndexList[5](1, R, S, out_channels, in_channels))),
        ),
        Coord(Index(1, stride_val, stride_val)),
        Coord(Index(1, dilation_val, dilation_val)),
        Coord(Index(0, 0)),  # pad_d
        Coord(Index(pad_val, pad_val)),  # pad_h
        Coord(Index(pad_val, pad_val)),  # pad_w
    )

    # ---- Device: native gather kernel. ----
    # Channels-first runs take NCHW / CFRS copies of the same data.
    comptime input_dims = IndexList[4](
        N, in_channels, H, W
    ) if channels_first else IndexList[4](N, H, W, in_channels)
    comptime filter_dims = IndexList[4](
        in_channels, out_channels, R, S
    ) if channels_first else IndexList[4](R, S, out_channels, in_channels)
    comptime output_dims = IndexList[4](
        N, out_channels, HO, WO
    ) if channels_first else IndexList[4](N, HO, WO, out_channels)

    var input_staging = ctx.enqueue_create_host_buffer[dtype](input_size)
    var filter_staging = ctx.enqueue_create_host_buffer[dtype](filter_size)
    ctx.synchronize()
    var input_staging_tt = TileTensor(
        input_staging, row_major(Coord(input_dims))
    )
    var filter_staging_tt = TileTensor(
        filter_staging, row_major(Coord(filter_dims))
    )
    for n in range(N):
        for h in range(H):
            for w in range(W):
                for c in range(in_channels):
                    var coord = Coord(n, c, h, w) if channels_first else Coord(
                        n, h, w, c
                    )
                    input_staging_tt.store(coord, input_host[n, h, w, c])
    for r in range(R):
        for s in range(S):
            for f in range(out_channels):
                for c in range(in_channels):
                    var coord = Coord(c, f, r, s) if channels_first else Coord(
                        r, s, f, c
                    )
                    filter_staging_tt.store(coord, filter_host[r, s, f, c])

    var d_input = ctx.enqueue_create_buffer[dtype](input_size)
    var d_filter = ctx.enqueue_create_buffer[dtype](filter_size)
    var d_output = ctx.enqueue_create_buffer[dtype](output_size)

    ctx.enqueue_copy(d_input, input_staging)
    ctx.enqueue_copy(d_filter, filter_staging)

    var output_dev = TileTensor(d_output, row_major(Coord(output_dims)))
    var input_dev = TileTensor(d_input, row_major(Coord(input_dims)))
    var filter_dev = TileTensor(d_filter, row_major(Coord(filter_dims)))
    comptime scale = 2 if fused else 1

    comptime if not fused and not ctx.target.is_nvidia_gpu():
        conv_transposed_gpu[
            dtype,
            dtype,
            dtype,
            channels_first=channels_first,
            filter_is_cfrs=channels_first,
        ](
            output_dev,
            input_dev.as_imm(),
            filter_dev.as_imm(),
            Coord(Index(stride_val, stride_val)),
            Coord(Index(dilation_val, dilation_val)),
            Coord(Index(pad_val, pad_val)),
            ctx,
        )
    else:

        @inline(.always)
        def scaled_store[
            _dtype: DType, width: SIMDLength, alignment: Int = 1
        ](coords: Coord, val: SIMD[_dtype, width]) {var output_dev}:
            output_dev.store[width=Int(width), alignment=alignment](
                coords, val.cast[dtype]() * Scalar[dtype](scale)
            )

        conv_transposed_gpu_gather[
            dtype,
            channels_first=channels_first,
            filter_is_cfrs=channels_first,
        ](
            input_dev.as_imm(),
            filter_dev.as_imm(),
            Coord(
                output_dims[0], output_dims[1], output_dims[2], output_dims[3]
            ),
            Coord(stride_val, stride_val),
            Coord(dilation_val, dilation_val),
            Coord(pad_val, pad_val),
            scaled_store,
            ctx,
        )

    ctx.enqueue_copy(output_dev_host_ptr, d_output)
    ctx.synchronize()

    # ---- Compare. ----
    var output_ref = TileTensor(
        output_ref_ptr, row_major(Coord(IndexList[4](N, HO, WO, out_channels)))
    )
    var output_got = TileTensor(
        output_dev_host_ptr, row_major(Coord(output_dims))
    )
    for n in range(N):
        for ho in range(HO):
            for wo in range(WO):
                for f in range(out_channels):
                    var coord = Coord(
                        n, f, ho, wo
                    ) if channels_first else Coord(n, ho, wo, f)
                    assert_almost_equal(
                        output_ref[n, ho, wo, f] * Scalar[dtype](scale),
                        output_got.load[width=1](coord),
                        rtol=rtol,
                    )
    print("  Succeed")

    _ = input_staging^
    _ = filter_staging^
    _ = d_input^
    _ = d_filter^
    _ = d_output^


def test_conv_transposed_bf16[
    H: Int,
    W: Int,
    R: Int,
    S: Int,
    in_channels: Int,
    out_channels: Int,
    N: Int = 1,
    stride_val: Int = 1,
    pad_val: Int = 0,
    fused: Bool = False,
    channels_first: Bool = False,
](ctx: DeviceContext) raises:
    """Compares a bf16 NHWC / RSFC (or NCHW / CFRS) transposed convolution
    through
    `conv_transposed_gpu` against an fp32 reference on the same bf16 values.

    On Apple M5 the eligible shapes run as stride-phase forward convolutions
    on the Neural Accelerators; the rest, and older GPUs, use the gather
    kernel.

    Parameters:
        H: Input height.
        W: Input width.
        R: Filter height.
        S: Filter width.
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        N: Batch size.
        stride_val: Stride along both spatial axes.
        pad_val: Symmetric padding along both spatial axes.
        fused: Whether to go through the epilogue overload with an epilogue
            that doubles each value.
        channels_first: Whether the device tensors are NCHW with a CFRS
            filter, which run on channels-last copies.

    Args:
        ctx: Device context used to launch the kernels.
    """
    comptime HO = stride_val * (H - 1) + R - 2 * pad_val
    comptime WO = stride_val * (W - 1) + S - 2 * pad_val
    comptime input_size = N * H * W * in_channels
    comptime filter_size = R * S * out_channels * in_channels
    comptime output_size = N * HO * WO * out_channels
    comptime scale = 2 if fused else 1
    print(
        "bf16 N=",
        N,
        " H=",
        H,
        " W=",
        W,
        " R=",
        R,
        " S=",
        S,
        " Cin=",
        in_channels,
        " Cout=",
        out_channels,
        " stride=",
        stride_val,
        " pad=",
        pad_val,
        " fused=",
        fused,
        " nchw=",
        channels_first,
    )
    comptime input_dims = IndexList[4](
        N, in_channels, H, W
    ) if channels_first else IndexList[4](N, H, W, in_channels)
    comptime filter_dims = IndexList[4](
        in_channels, out_channels, R, S
    ) if channels_first else IndexList[4](R, S, out_channels, in_channels)
    comptime output_dims = IndexList[4](
        N, out_channels, HO, WO
    ) if channels_first else IndexList[4](N, HO, WO, out_channels)

    var input_f32 = ctx.enqueue_create_host_buffer[DType.float32](input_size)
    var filter_f32 = ctx.enqueue_create_host_buffer[DType.float32](filter_size)
    var output_ref = ctx.enqueue_create_host_buffer[DType.float32](output_size)
    var input_bf16 = ctx.enqueue_create_host_buffer[DType.bfloat16](input_size)
    var filter_bf16 = ctx.enqueue_create_host_buffer[DType.bfloat16](
        filter_size
    )
    var output_got = ctx.enqueue_create_host_buffer[DType.bfloat16](output_size)
    ctx.synchronize()
    random(TileTensor(input_f32, row_major(Coord(IndexList[1](input_size)))))
    random(TileTensor(filter_f32, row_major(Coord(IndexList[1](filter_size)))))
    # The reference sees the same bf16-rounded values the GPU does.
    var input_ref_tt = TileTensor(
        input_f32, row_major(Coord(IndexList[4](N, H, W, in_channels)))
    )
    var filter_ref_tt = TileTensor(
        filter_f32,
        row_major(Coord(IndexList[4](R, S, out_channels, in_channels))),
    )
    var input_dev_tt = TileTensor(input_bf16, row_major(Coord(input_dims)))
    var filter_dev_tt = TileTensor(filter_bf16, row_major(Coord(filter_dims)))
    for n in range(N):
        for h in range(H):
            for w in range(W):
                for c in range(in_channels):
                    var v = input_ref_tt[n, h, w, c].cast[DType.bfloat16]()
                    input_ref_tt.store(
                        Coord(n, h, w, c), v.cast[DType.float32]()
                    )
                    var coord = Coord(n, c, h, w) if channels_first else Coord(
                        n, h, w, c
                    )
                    input_dev_tt.store(coord, v)
    for r in range(R):
        for s in range(S):
            for f in range(out_channels):
                for c in range(in_channels):
                    var v = filter_ref_tt[r, s, f, c].cast[DType.bfloat16]()
                    filter_ref_tt.store(
                        Coord(r, s, f, c), v.cast[DType.float32]()
                    )
                    var coord = Coord(c, f, r, s) if channels_first else Coord(
                        r, s, f, c
                    )
                    filter_dev_tt.store(coord, v)

    conv_transpose_naive[DType.float32](
        TileTensor(
            output_ref,
            row_major(Coord(IndexList[5](N, 1, HO, WO, out_channels))),
        ),
        TileTensor(
            input_f32, row_major(Coord(IndexList[5](N, 1, H, W, in_channels)))
        ),
        TileTensor(
            filter_f32,
            row_major(Coord(IndexList[5](1, R, S, out_channels, in_channels))),
        ),
        Coord(Index(1, stride_val, stride_val)),
        Coord(Index(1, 1, 1)),
        Coord(Index(0, 0)),
        Coord(Index(pad_val, pad_val)),
        Coord(Index(pad_val, pad_val)),
    )

    var d_input = ctx.enqueue_create_buffer[DType.bfloat16](input_size)
    var d_filter = ctx.enqueue_create_buffer[DType.bfloat16](filter_size)
    var d_output = ctx.enqueue_create_buffer[DType.bfloat16](output_size)
    ctx.enqueue_copy(d_input, input_bf16)
    ctx.enqueue_copy(d_filter, filter_bf16)
    var input_dev = TileTensor(d_input, row_major(Coord(input_dims)))
    var filter_dev = TileTensor(d_filter, row_major(Coord(filter_dims)))
    var output_dev = TileTensor(d_output, row_major(Coord(output_dims)))

    comptime if fused:

        @inline(.always)
        def scaled_store[
            _dtype: DType, width: SIMDLength, alignment: Int = 1
        ](coords: Coord, val: SIMD[_dtype, width]) {var output_dev}:
            output_dev.store[width=Int(width), alignment=alignment](
                coords,
                val.cast[DType.bfloat16]() * Scalar[DType.bfloat16](scale),
            )

        conv_transposed_gpu[
            DType.bfloat16,
            DType.bfloat16,
            DType.bfloat16,
            channels_first=channels_first,
            filter_is_cfrs=channels_first,
        ](
            row_major(Coord(output_dims)),
            input_dev.as_imm(),
            filter_dev.as_imm(),
            Coord(Index(stride_val, stride_val)),
            Coord(Index(1, 1)),
            Coord(Index(pad_val, pad_val)),
            scaled_store,
            ctx,
        )
    else:
        conv_transposed_gpu[
            DType.bfloat16,
            DType.bfloat16,
            DType.bfloat16,
            channels_first=channels_first,
            filter_is_cfrs=channels_first,
        ](
            output_dev,
            input_dev.as_imm(),
            filter_dev.as_imm(),
            Coord(Index(stride_val, stride_val)),
            Coord(Index(1, 1)),
            Coord(Index(pad_val, pad_val)),
            ctx,
        )

    ctx.enqueue_copy(output_got, d_output)
    ctx.synchronize()

    # bf16 keeps 8 significant bits, so the output rounds by up to 2^-8.
    var output_ref_tt = TileTensor(
        output_ref, row_major(Coord(IndexList[4](N, HO, WO, out_channels)))
    )
    var output_got_tt = TileTensor(output_got, row_major(Coord(output_dims)))
    for n in range(N):
        for ho in range(HO):
            for wo in range(WO):
                for f in range(out_channels):
                    var coord = Coord(
                        n, f, ho, wo
                    ) if channels_first else Coord(n, ho, wo, f)
                    assert_almost_equal(
                        output_ref_tt[n, ho, wo, f] * Float32(scale),
                        output_got_tt.load[width=1](coord).cast[
                            DType.float32
                        ](),
                        rtol=2e-2,
                        atol=5e-2,
                    )
    print("  Succeed")

    _ = input_f32^
    _ = filter_f32^
    _ = output_ref^
    _ = input_bf16^
    _ = filter_bf16^
    _ = output_got^
    _ = d_input^
    _ = d_filter^
    _ = d_output^


def main() raises:
    # Keep fp32 precise: on Apple M5 the Neural Accelerator paths truncate
    # fp32 inputs to fp19 unless this is 0. The lossy section below re-enables
    # it.
    _ = setenv("MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL", "0")
    with DeviceContext() as ctx:
        # Basic 1x1 in/out channel sweeps over stride / dilation / padding.
        test_conv_transposed_native[H=5, W=7, R=3, S=3](ctx)
        test_conv_transposed_native[H=5, W=7, R=3, S=3, stride_val=2](ctx)
        test_conv_transposed_native[H=5, W=7, R=4, S=4, stride_val=2](ctx)
        test_conv_transposed_native[H=5, W=7, R=3, S=3, dilation_val=2](ctx)
        test_conv_transposed_native[H=6, W=6, R=3, S=3, pad_val=1](ctx)
        test_conv_transposed_native[
            H=6, W=6, R=4, S=4, stride_val=2, pad_val=1
        ](ctx)
        test_conv_transposed_native[
            H=6, W=6, R=3, S=3, stride_val=2, dilation_val=2, pad_val=1
        ](ctx)

        # Multi-channel / multi-batch, incl. a non-SIMD-aligned channel count
        # to exercise the scalar remainder tail of the C contraction.
        test_conv_transposed_native[
            H=8, W=8, R=3, S=3, in_channels=8, out_channels=16, stride_val=2
        ](ctx)
        test_conv_transposed_native[
            H=8,
            W=8,
            R=3,
            S=3,
            in_channels=3,
            out_channels=5,
            stride_val=2,
            pad_val=1,
        ](ctx)
        test_conv_transposed_native[
            H=4,
            W=5,
            R=3,
            S=3,
            in_channels=6,
            out_channels=4,
            N=2,
            stride_val=2,
            pad_val=1,
        ](ctx)

        # Large channel count so the filter slice exceeds the shared-memory cap
        # and the global-memory (non-staged) kernel path is exercised. 520 is
        # also non-SIMD-aligned.
        test_conv_transposed_native[
            H=4, W=4, R=3, S=3, in_channels=520, out_channels=8, stride_val=2
        ](ctx)

        # Fused epilogue, on both kernel paths: a full channel tile goes to the
        # epilogue as one vector and the ragged tail of F channel by channel.
        test_conv_transposed_native[
            H=8,
            W=8,
            R=3,
            S=3,
            in_channels=3,
            out_channels=6,
            stride_val=2,
            pad_val=1,
            fused=True,
        ](ctx)
        test_conv_transposed_native[
            H=4,
            W=4,
            R=3,
            S=3,
            in_channels=520,
            out_channels=6,
            stride_val=2,
            fused=True,
        ](ctx)

        # NCHW input and output with a CFRS filter: the scalar contraction,
        # per-channel stores, both kernel paths, plain and fused.
        test_conv_transposed_native[
            H=8,
            W=8,
            R=3,
            S=3,
            in_channels=3,
            out_channels=5,
            stride_val=2,
            pad_val=1,
            channels_first=True,
        ](ctx)
        test_conv_transposed_native[
            H=6,
            W=6,
            R=3,
            S=3,
            in_channels=4,
            out_channels=6,
            N=2,
            stride_val=2,
            dilation_val=2,
            pad_val=1,
            channels_first=True,
            fused=True,
        ](ctx)
        test_conv_transposed_native[
            H=4,
            W=4,
            R=3,
            S=3,
            in_channels=520,
            out_channels=6,
            stride_val=2,
            channels_first=True,
        ](ctx)
        # NCHW with enough channels to run on channels-last copies.
        test_conv_transposed_native[
            H=6,
            W=5,
            R=4,
            S=4,
            in_channels=40,
            out_channels=12,
            N=2,
            stride_val=2,
            pad_val=1,
            channels_first=True,
        ](ctx)
        test_conv_transposed_native[
            H=6,
            W=5,
            R=3,
            S=3,
            in_channels=40,
            out_channels=6,
            stride_val=2,
            dilation_val=2,
            pad_val=1,
            channels_first=True,
            fused=True,
        ](ctx)

        # bf16 NHWC through the dispatcher. On Apple M5 the first four run as
        # stride-phase forward convolutions on the Neural Accelerators; 3x3
        # stride 2 has a one-tap phase, so it takes the gather kernel.
        comptime if not ctx.target.is_nvidia_gpu():
            test_conv_transposed_bf16[
                H=8,
                W=8,
                R=4,
                S=4,
                in_channels=16,
                out_channels=24,
                N=2,
                stride_val=2,
                pad_val=1,
            ](ctx)
            test_conv_transposed_bf16[
                H=9,
                W=7,
                R=3,
                S=3,
                in_channels=8,
                out_channels=5,
                pad_val=1,
            ](ctx)
            test_conv_transposed_bf16[
                H=1,
                W=40,
                R=1,
                S=7,
                in_channels=32,
                out_channels=16,
                pad_val=0,
            ](ctx)
            test_conv_transposed_bf16[
                H=8,
                W=8,
                R=4,
                S=4,
                in_channels=16,
                out_channels=24,
                stride_val=2,
                pad_val=1,
                fused=True,
            ](ctx)
            test_conv_transposed_bf16[
                H=8,
                W=8,
                R=3,
                S=3,
                in_channels=16,
                out_channels=8,
                stride_val=2,
                pad_val=1,
            ](ctx)
            # Filter equal to stride: one GEMM on M5. 2x2 stride 2 (U-Net),
            # padded and fused, a C_out whose GEMM runs cross filter columns,
            # 3x3 stride 3, and NCHW.
            test_conv_transposed_bf16[
                H=6,
                W=7,
                R=2,
                S=2,
                in_channels=32,
                out_channels=48,
                N=2,
                stride_val=2,
            ](ctx)
            test_conv_transposed_bf16[
                H=6,
                W=7,
                R=2,
                S=2,
                in_channels=16,
                out_channels=20,
                stride_val=2,
                pad_val=1,
                fused=True,
            ](ctx)
            test_conv_transposed_bf16[
                H=5,
                W=4,
                R=3,
                S=3,
                in_channels=24,
                out_channels=10,
                stride_val=3,
                pad_val=1,
            ](ctx)
            test_conv_transposed_bf16[
                H=6,
                W=7,
                R=2,
                S=2,
                in_channels=32,
                out_channels=48,
                stride_val=2,
                channels_first=True,
            ](ctx)
            # NCHW / CFRS bf16: on M5 the channels-last copies feed the
            # Neural Accelerators, plain and fused.
            test_conv_transposed_bf16[
                H=8,
                W=8,
                R=4,
                S=4,
                in_channels=16,
                out_channels=24,
                N=2,
                stride_val=2,
                pad_val=1,
                channels_first=True,
            ](ctx)
            test_conv_transposed_bf16[
                H=1,
                W=40,
                R=1,
                S=7,
                in_channels=32,
                out_channels=16,
                channels_first=True,
                fused=True,
            ](ctx)

        # Lossy fp32 (the default): on M5 these take the Neural Accelerator
        # paths, whose fp19 inputs keep 10 mantissa bits; elsewhere they are
        # the precise kernels. Polyphase NHWC, plain and fused, NCHW, and a
        # filter equal to its stride.
        _ = setenv("MODULAR_APPLE_M5_ALLOW_LOSSY_F32_MATMUL", "1")
        comptime if not ctx.target.is_nvidia_gpu():
            test_conv_transposed_native[
                H=8,
                W=8,
                R=4,
                S=4,
                in_channels=16,
                out_channels=24,
                N=2,
                stride_val=2,
                pad_val=1,
                rtol=5e-3,
            ](ctx)
            test_conv_transposed_native[
                H=1,
                W=40,
                R=1,
                S=7,
                in_channels=32,
                out_channels=16,
                fused=True,
                rtol=5e-3,
            ](ctx)
            test_conv_transposed_native[
                H=8,
                W=8,
                R=4,
                S=4,
                in_channels=40,
                out_channels=12,
                stride_val=2,
                pad_val=1,
                channels_first=True,
                rtol=5e-3,
            ](ctx)
            test_conv_transposed_native[
                H=6,
                W=7,
                R=2,
                S=2,
                in_channels=32,
                out_channels=48,
                N=2,
                stride_val=2,
                rtol=5e-3,
            ](ctx)
        print("All native conv_transpose tests passed.")

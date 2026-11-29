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

"""Benchmarks the two GPU linear resize kernels on a stream of video frames.

Reads raw 1920x1080 planar 8-bit frames from stdin, so ffmpeg can decode any
clip straight into it:

    ffmpeg -loglevel error -i clip.mp4 -pix_fmt gbrp -f rawvideo - \
        | bench_resize_video [dump_dir]

For every frame and target size, it times `resize_linear_gpu` (one pass
per axis) and `resize_linear_single_pass` three ways: the GPU time of a
float32 to float32 resize, the GPU time of a resize that reads the 8-bit
frame and writes float32 directly, and the wall time of the whole
per-frame pipeline a video filter runs (upload the 8-bit frame, resize
and convert, download). It checks that both kernels agree. With
`dump_dir`, it writes frame 300 of every output as a PPM image.
"""

from std.math import sqrt
from std.memory import unsafe_memcpy
from std.sys import argv
from std.time import perf_counter_ns

from layout import Coord, TileTensor, row_major
from max.algorithm.functional import elementwise
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from nn.resize import (
    CoordinateTransformationMode,
    resize_linear_gpu,
    resize_linear_single_pass,
)

comptime IN_H = 1080
comptime IN_W = 1920
comptime FRAME_BYTES = 3 * IN_H * IN_W
comptime WARMUP_FRAMES = 5
comptime DUMP_FRAME = 300


struct Stats(Movable):
    var samples: List[Int]

    def __init__(out self):
        self.samples = List[Int]()

    def mean_ms(self) -> Float64:
        var total = 0
        for s in self.samples:
            total += s
        return Float64(total) / Float64(len(self.samples)) / 1e6

    def percentile_ms(self, p: Float64) -> Float64:
        var sorted = self.samples.copy()
        sort(sorted)
        var idx = min(len(sorted) - 1, Int(p * Float64(len(sorted))))
        return Float64(sorted[idx]) / 1e6

    def stddev_ms(self) -> Float64:
        var mean = self.mean_ms()
        var acc = Float64(0)
        for s in self.samples:
            var d = Float64(s) / 1e6 - mean
            acc += d * d
        return sqrt(acc / Float64(len(self.samples)))


struct Scenario[out_h: Int, out_w: Int, antialias: Bool](Movable):
    comptime out_elems = 3 * Self.out_h * Self.out_w
    comptime mode = CoordinateTransformationMode.HalfPixel

    var name: String
    var out_multi: DeviceBuffer[.float32]
    var out_single: DeviceBuffer[.float32]
    var host_multi: HostBuffer[.float32]
    var host_single: HostBuffer[.float32]
    var gpu_multi: Stats
    var gpu_single: Stats
    var fused_multi: Stats
    var fused_single: Stats
    var e2e_multi: Stats
    var e2e_single: Stats
    var max_abs_diff: Float32

    def __init__(out self, var name: String, ctx: DeviceContext[]) raises:
        self.name = name^
        self.out_multi = ctx.enqueue_create_buffer[.float32](Self.out_elems)
        self.out_single = ctx.enqueue_create_buffer[.float32](Self.out_elems)
        self.host_multi = ctx.enqueue_create_host_buffer[.float32](
            Self.out_elems
        )
        self.host_single = ctx.enqueue_create_host_buffer[.float32](
            Self.out_elems
        )
        self.gpu_multi = Stats()
        self.gpu_single = Stats()
        self.fused_multi = Stats()
        self.fused_single = Stats()
        self.e2e_multi = Stats()
        self.e2e_single = Stats()
        self.max_abs_diff = 0

    def run(
        mut self,
        frame: Int,
        frame_host: HostBuffer[.uint8],
        mut frame_dev: DeviceBuffer[.uint8],
        mut image_dev: DeviceBuffer[.float32],
        ctx: DeviceContext[],
        dump_dir: String,
    ) raises:
        var frame_u8 = TileTensor(
            frame_dev, row_major[1, 3, IN_H, IN_W]()
        ).as_imm()
        var image = TileTensor(image_dev, row_major[1, 3, IN_H, IN_W]())
        var input = image.as_imm()
        var multi = TileTensor(
            self.out_multi, row_major[1, 3, Self.out_h, Self.out_w]()
        )
        var single = TileTensor(
            self.out_single, row_major[1, 3, Self.out_h, Self.out_w]()
        )

        def launch_multi(ctx: DeviceContext[]) raises {mut multi, imm input}:
            resize_linear_gpu[Self.mode, Self.antialias](input, multi, ctx)

        def launch_single(ctx: DeviceContext[]) raises {mut single, imm input}:
            resize_linear_single_pass[Self.mode, Self.antialias](
                input, single, ctx
            )

        def fused_multi(
            ctx: DeviceContext[],
        ) raises {mut multi, imm frame_u8}:
            resize_linear_gpu[Self.mode, Self.antialias](frame_u8, multi, ctx)

        def fused_single(
            ctx: DeviceContext[],
        ) raises {mut single, imm frame_u8}:
            resize_linear_single_pass[Self.mode, Self.antialias](
                frame_u8, single, ctx
            )

        # Whole per-frame pipeline, as a video filter would run it: the
        # resize reads the 8-bit frame and writes float32 in one call.
        var start = perf_counter_ns()
        ctx.enqueue_copy(frame_dev, frame_host)
        fused_multi(ctx)
        ctx.enqueue_copy(self.host_multi, self.out_multi)
        ctx.synchronize()
        var e2e_multi = Int(perf_counter_ns() - start)

        start = perf_counter_ns()
        ctx.enqueue_copy(frame_dev, frame_host)
        fused_single(ctx)
        ctx.enqueue_copy(self.host_single, self.out_single)
        ctx.synchronize()
        var e2e_single = Int(perf_counter_ns() - start)

        # GPU time of the resize alone, from 8-bit and from float32 input.
        var fused_multi_ns = ctx.execution_time(fused_multi, 1)
        var fused_single_ns = ctx.execution_time(fused_single, 1)
        var gpu_multi = ctx.execution_time(launch_multi, 1)
        var gpu_single = ctx.execution_time(launch_single, 1)

        for i in range(Self.out_elems):
            self.max_abs_diff = max(
                self.max_abs_diff, abs(self.host_multi[i] - self.host_single[i])
            )

        if frame >= WARMUP_FRAMES:
            self.e2e_multi.samples.append(e2e_multi)
            self.e2e_single.samples.append(e2e_single)
            self.gpu_multi.samples.append(gpu_multi)
            self.gpu_single.samples.append(gpu_single)
            self.fused_multi.samples.append(fused_multi_ns)
            self.fused_single.samples.append(fused_single_ns)

        if frame == DUMP_FRAME and dump_dir.byte_length() > 0:
            self._dump(dump_dir + "/" + self.name + "_multi_pass.ppm", True)
            self._dump(dump_dir + "/" + self.name + "_single_pass.ppm", False)

    def _dump(self, path: String, multi: Bool) raises:
        # Planes arrive in ffmpeg's gbrp order: G, B, R.
        comptime plane = Self.out_h * Self.out_w
        var pixels = List[UInt8](unsafe_uninit_length=3 * plane)
        for p in range(plane):
            comptime for c in range(3):
                comptime src_plane = (2, 0, 1)[c]
                var v = self.host_multi[
                    src_plane * plane + p
                ] if multi else self.host_single[src_plane * plane + p]
                pixels[3 * p + c] = UInt8(Int(v.clamp(0, 255) + 0.5))
        with open(path, "w") as f:
            f.write(t"P6\n{Self.out_w} {Self.out_h}\n255\n")
            f.write_bytes(pixels)

    def report(self):
        var frames = len(self.gpu_multi.samples)
        print(
            t"\n{self.name}: 1920x1080 -> {Self.out_w}x{Self.out_h},"
            t" antialias={Self.antialias}, {frames} frames,"
            t" max |multi - single| = {self.max_abs_diff}"
        )
        print(
            "  kernel        GPU mean   GPU p50   GPU p99   GPU sd  "
            " GPU fps  | u8 GPU mean | e2e mean  e2e p99   e2e fps"
        )
        _row("  multi-pass ", self.gpu_multi, self.fused_multi, self.e2e_multi)
        _row(
            "  single-pass", self.gpu_single, self.fused_single, self.e2e_single
        )
        print(
            t"  single-pass speedup (GPU mean): "
            t"{_fmt(self.gpu_multi.mean_ms() / self.gpu_single.mean_ms())}x"
        )


def _fmt(v: Float64) -> String:
    var scaled = Int(v * 1000 + 0.5)
    var frac = String(scaled % 1000)
    while frac.byte_length() < 3:
        frac = "0" + frac
    return String(scaled // 1000) + "." + frac


def _pad(var s: String, width: Int) -> String:
    while s.byte_length() < width:
        s = " " + s
    return s


def _row(label: String, gpu: Stats, fused: Stats, e2e: Stats):
    print(
        label,
        _pad(_fmt(gpu.mean_ms()), 9),
        _pad(_fmt(gpu.percentile_ms(0.5)), 9),
        _pad(_fmt(gpu.percentile_ms(0.99)), 9),
        _pad(_fmt(gpu.stddev_ms()), 8),
        _pad(String(Int(1000 / gpu.mean_ms())), 9),
        " |",
        _pad(_fmt(fused.mean_ms()), 11),
        " |",
        _pad(_fmt(e2e.mean_ms()), 8),
        _pad(_fmt(e2e.percentile_ms(0.99)), 9),
        _pad(String(Int(1000 / e2e.mean_ms())), 9),
    )


def _to_float32(
    frame_dev: DeviceBuffer[.uint8],
    mut image_dev: DeviceBuffer[.float32],
    ctx: DeviceContext[],
) raises:
    """Converts the 8-bit frame to the float32 input of the float32 resizes."""
    var frame_u8 = TileTensor(frame_dev, row_major[1, 3, IN_H, IN_W]())
    var image = TileTensor(image_dev, row_major[1, 3, IN_H, IN_W]())

    def convert[simd_width: Int, alignment: Int = 1](coords: Coord) {var}:
        image.store(coords, frame_u8.load[width=1](coords).cast[.float32]())

    elementwise[1](convert, image.layout.shape_coord(), ctx)


def main() raises:
    var args = argv()
    var dump_dir = String(args[1]) if len(args) > 1 else String()

    with DeviceContext() as ctx:
        print("device:", ctx.name(), " (times in ms)")
        var frame_host = ctx.enqueue_create_host_buffer[.uint8](FRAME_BYTES)
        var frame_dev = ctx.enqueue_create_buffer[.uint8](FRAME_BYTES)
        var image_dev = ctx.enqueue_create_buffer[.float32](FRAME_BYTES)

        var to_720p = Scenario[720, 1280, False]("720p", ctx)
        var to_720p_aa = Scenario[720, 1280, True]("720p_antialias", ctx)
        var to_540p_aa = Scenario[540, 960, True]("540p_antialias", ctx)
        var to_4k = Scenario[2160, 3840, False]("4k_upscale", ctx)
        var to_224_aa = Scenario[224, 224, True]("224_antialias", ctx)

        var stdin = open("/dev/stdin", "r")
        var frame = 0
        while True:
            var bytes = stdin.read_bytes(FRAME_BYTES)
            if len(bytes) < FRAME_BYTES:
                break
            unsafe_memcpy(
                dest=frame_host.unsafe_ptr(),
                src=bytes.unsafe_ptr(),
                count=FRAME_BYTES,
            )
            ctx.enqueue_copy(frame_dev, frame_host)
            _to_float32(frame_dev, image_dev, ctx)
            to_720p.run(frame, frame_host, frame_dev, image_dev, ctx, dump_dir)
            to_720p_aa.run(
                frame, frame_host, frame_dev, image_dev, ctx, dump_dir
            )
            to_540p_aa.run(
                frame, frame_host, frame_dev, image_dev, ctx, dump_dir
            )
            to_4k.run(frame, frame_host, frame_dev, image_dev, ctx, dump_dir)
            to_224_aa.run(
                frame, frame_host, frame_dev, image_dev, ctx, dump_dir
            )
            frame += 1

        print("frames read:", frame, " warmup frames dropped:", WARMUP_FRAMES)
        if frame <= WARMUP_FRAMES:
            print("not enough frames on stdin to report; pipe in a video")
            return
        to_720p.report()
        to_720p_aa.report()
        to_540p_aa.report()
        to_4k.report()
        to_224_aa.report()

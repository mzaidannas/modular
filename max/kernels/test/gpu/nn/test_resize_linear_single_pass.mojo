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

from layout import Coord, TileTensor, coord, row_major
from max.gpu.host import DeviceContext
from nn.resize import (
    CoordinateTransformationMode,
    resize_linear,
    resize_linear_single_pass,
)
from std.testing import assert_almost_equal, TestSuite


def _check_against_cpu[
    coordinate_transformation_mode: CoordinateTransformationMode,
    antialias: Bool,
](input_dim: Coord, output_dim: Coord, ctx: DeviceContext) raises where (
    input_dim.all_dims_known and output_dim.all_dims_known
):
    """Checks the single-pass kernel against the CPU `resize_linear`."""
    comptime in_n = input_dim.static_product
    comptime out_n = output_dim.static_product

    var in_host = ctx.enqueue_create_host_buffer[.float32](in_n)
    var out_cpu = ctx.enqueue_create_host_buffer[.float32](out_n)
    var out_single_pass = ctx.enqueue_create_host_buffer[.float32](out_n)
    ctx.synchronize()
    for i in range(in_n):
        in_host[i] = Float32(i % 7) * 0.5 + Float32(i // 7)

    resize_linear[coordinate_transformation_mode, antialias](
        TileTensor(in_host, row_major(input_dim)).as_imm(),
        TileTensor(out_cpu, row_major(output_dim)),
    )

    var in_dev = ctx.enqueue_create_buffer[.float32](in_n)
    var out_dev = ctx.enqueue_create_buffer[.float32](out_n)
    ctx.enqueue_copy(in_dev, in_host)
    var input = TileTensor(in_dev, row_major(input_dim)).as_imm()
    var output = TileTensor(out_dev, row_major(output_dim))

    resize_linear_single_pass[coordinate_transformation_mode, antialias](
        input, output, ctx
    )
    ctx.enqueue_copy(out_single_pass, out_dev)
    ctx.synchronize()

    for i in range(out_n):
        assert_almost_equal(
            out_single_pass[i], out_cpu[i], atol=1e-4, rtol=1e-4
        )


def test_matches_cpu_for_every_mode() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 1, 2, 2], coord[1, 1, 4, 4], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.AlignCorners, False](
            coord[1, 1, 2, 2], coord[1, 1, 4, 4], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.Asymmetric, False](
            coord[1, 3, 4, 4], coord[1, 3, 9, 7], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.HalfPixel1D, False](
            coord[1, 2, 5, 1], coord[1, 2, 3, 1], ctx
        )


def test_matches_cpu_when_downsampling() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 2, 8, 8], coord[1, 2, 3, 5], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[1, 1, 4, 4], coord[1, 1, 2, 2], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[1, 2, 16, 12], coord[1, 2, 3, 2], ctx
        )


def test_matches_cpu_when_axes_scale_differently() raises:
    """Mixes upsampled and downsampled axes, and walks three resized axes
    before the innermost."""
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[1, 1, 4, 12], coord[1, 1, 6, 3], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.Asymmetric, False](
            coord[3, 9, 2, 10], coord[2, 4, 5, 3], ctx
        )


def _check_converting_resize[
    in_dtype: DType, out_dtype: DType, antialias: Bool
](
    input_dim: Coord, output_dim: Coord, atol: Float64, ctx: DeviceContext
) raises where (input_dim.all_dims_known and output_dim.all_dims_known):
    """Checks that the single-pass kernel resizes and converts in one call:
    its output must match the float32 CPU `resize_linear` of the input,
    converted to `out_dtype`."""
    comptime in_n = input_dim.static_product
    comptime out_n = output_dim.static_product
    comptime mode = CoordinateTransformationMode.HalfPixel

    var in_host = ctx.enqueue_create_host_buffer[in_dtype](in_n)
    var in_f32 = ctx.enqueue_create_host_buffer[.float32](in_n)
    var out_cpu = ctx.enqueue_create_host_buffer[.float32](out_n)
    var out_single_pass = ctx.enqueue_create_host_buffer[out_dtype](out_n)
    ctx.synchronize()
    for i in range(in_n):
        in_host[i] = Scalar[in_dtype]((i * 37) % 251)
        in_f32[i] = in_host[i].cast[.float32]()

    resize_linear[mode, antialias](
        TileTensor(in_f32, row_major(input_dim)).as_imm(),
        TileTensor(out_cpu, row_major(output_dim)),
    )

    var in_dev = ctx.enqueue_create_buffer[in_dtype](in_n)
    var out_dev = ctx.enqueue_create_buffer[out_dtype](out_n)
    ctx.enqueue_copy(in_dev, in_host)
    var input = TileTensor(in_dev, row_major(input_dim)).as_imm()
    var output = TileTensor(out_dev, row_major(output_dim))
    resize_linear_single_pass[mode, antialias](input, output, ctx)
    ctx.enqueue_copy(out_single_pass, out_dev)
    ctx.synchronize()

    for i in range(out_n):
        var expected = out_cpu[i].cast[out_dtype]().cast[.float64]()
        assert_almost_equal(
            out_single_pass[i].cast[.float64](), expected, atol=atol, rtol=1e-3
        )


def test_converts_while_resizing() raises:
    with DeviceContext() as ctx:
        _check_converting_resize[.uint8, .float32, False](
            coord[1, 3, 6, 10], coord[1, 3, 4, 7], 1e-3, ctx
        )
        _check_converting_resize[.uint8, .float32, True](
            coord[1, 3, 12, 9], coord[1, 3, 5, 4], 1e-3, ctx
        )
        _check_converting_resize[.float32, .float16, False](
            coord[1, 2, 5, 6], coord[1, 2, 8, 11], 0.25, ctx
        )


def test_matches_cpu_across_three_axes() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 4, 2, 2], coord[1, 6, 4, 4], ctx
        )


def test_matches_cpu_with_partial_vectors() raises:
    """Covers rows whose length is not a multiple of the outputs each thread
    writes, so the kernels take their scalar tail paths."""
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 2, 3, 7], coord[1, 2, 5, 10], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[1, 1, 9, 13], coord[1, 1, 4, 5], ctx
        )


def test_matches_cpu_channels_last() raises:
    """Resizes the middle axes of channels-last tensors, so the innermost
    axis keeps its size and is read as contiguous vectors."""
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 5, 6, 3], coord[1, 9, 4, 3], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[2, 8, 6, 8], coord[2, 3, 4, 8], ctx
        )


def test_matches_cpu_for_one_axis() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, True](
            coord[11], coord[4], ctx
        )
        _check_against_cpu[CoordinateTransformationMode.AlignCorners, False](
            coord[3, 4], coord[7, 4], ctx
        )


def test_same_shape_copies() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[CoordinateTransformationMode.HalfPixel, False](
            coord[1, 3, 5, 5], coord[1, 3, 5, 5], ctx
        )


def test_single_pass_matches_torch() raises:
    """Checks the single-pass kernel against an independent reference.

    torch.nn.functional.interpolate(
        torch.Tensor([[[[1, 2], [3, 4]]]]), (4, 4), mode="bilinear")
    """
    var expected: List[Float32] = [
        1.0, 1.25, 1.75, 2.0,
        1.5, 1.75, 2.25, 2.5,
        2.5, 2.75, 3.25, 3.5,
        3.0, 3.25, 3.75, 4.0,
    ]  # fmt: skip
    with DeviceContext() as ctx:
        var in_host = ctx.enqueue_create_host_buffer[.float32](4)
        var out_host = ctx.enqueue_create_host_buffer[.float32](16)
        ctx.synchronize()
        for i in range(4):
            in_host[i] = Float32(i + 1)

        var in_dev = ctx.enqueue_create_buffer[.float32](4)
        var out_dev = ctx.enqueue_create_buffer[.float32](16)
        ctx.enqueue_copy(in_dev, in_host)
        resize_linear_single_pass[
            CoordinateTransformationMode.HalfPixel, False
        ](
            TileTensor(in_dev, row_major[1, 1, 2, 2]()).as_imm(),
            TileTensor(out_dev, row_major[1, 1, 4, 4]()),
            ctx,
        )
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()

        for i in range(16):
            assert_almost_equal(out_host[i], expected[i], atol=1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

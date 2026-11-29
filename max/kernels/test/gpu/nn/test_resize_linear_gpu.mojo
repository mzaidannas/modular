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
    resize_linear_gpu,
)
from std.testing import assert_almost_equal, assert_equal, TestSuite


def _check_against_cpu[
    in_dtype: DType,
    out_dtype: DType,
    coordinate_transformation_mode: CoordinateTransformationMode,
    antialias: Bool,
](
    input_dim: Coord, output_dim: Coord, atol: Float64, ctx: DeviceContext
) raises where (input_dim.all_dims_known and output_dim.all_dims_known):
    """Checks `resize_linear_gpu` against the CPU `resize_linear`.

    The CPU reference resizes a float32 copy of the input; the GPU resize
    reads `in_dtype` and writes `out_dtype` in one call, so its output must
    match the reference converted to `out_dtype`.
    """
    comptime in_n = input_dim.static_product
    comptime out_n = output_dim.static_product

    var in_host = ctx.enqueue_create_host_buffer[in_dtype](in_n)
    var in_f32 = ctx.enqueue_create_host_buffer[.float32](in_n)
    var out_cpu = ctx.enqueue_create_host_buffer[.float32](out_n)
    var out_gpu = ctx.enqueue_create_host_buffer[out_dtype](out_n)
    ctx.synchronize()
    for i in range(in_n):
        in_host[i] = Scalar[in_dtype]((i * 37) % 251)
        in_f32[i] = in_host[i].cast[.float32]()

    resize_linear[coordinate_transformation_mode, antialias](
        TileTensor(in_f32, row_major(input_dim)).as_imm(),
        TileTensor(out_cpu, row_major(output_dim)),
    )

    var in_dev = ctx.enqueue_create_buffer[in_dtype](in_n)
    var out_dev = ctx.enqueue_create_buffer[out_dtype](out_n)
    ctx.enqueue_copy(in_dev, in_host)
    resize_linear_gpu[coordinate_transformation_mode, antialias](
        TileTensor(in_dev, row_major(input_dim)).as_imm(),
        TileTensor(out_dev, row_major(output_dim)),
        ctx,
    )
    ctx.enqueue_copy(out_gpu, out_dev)
    ctx.synchronize()

    for i in range(out_n):
        assert_almost_equal(
            out_gpu[i].cast[.float64](),
            out_cpu[i].cast[out_dtype]().cast[.float64](),
            atol=atol,
            rtol=1e-4,
        )


def test_resize_linear_gpu_upsample() raises:
    """Upsamples 2x2 to 4x4 with half_pixel on the GPU.

    Mirrors the CPU test_upsample_sizes_linear fixture: torch reference
    `interpolate(x, (4, 4), mode="bilinear")`. Two axes resize, so the
    kernel runs two passes through a scratch buffer.
    """
    comptime input_layout = row_major[1, 1, 2, 2]()
    comptime output_layout = row_major[1, 1, 4, 4]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float32](4)
        input_host[0] = Float32(1.0)
        input_host[1] = Float32(2.0)
        input_host[2] = Float32(3.0)
        input_host[3] = Float32(4.0)

        var input_device = ctx.enqueue_create_buffer[.float32](4)
        var output_device = ctx.enqueue_create_buffer[.float32](16)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.HalfPixel,
            antialias=False,
        ](
            TileTensor(input_device, input_layout),
            TileTensor(output_device, output_layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float32](16)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        # torch.nn.functional.interpolate(torch.Tensor([1,2],[3,4]), (4,4))
        var expected = [
            1.0,
            1.25,
            1.75,
            2.0,
            1.5,
            1.75,
            2.25,
            2.5,
            2.5,
            2.75,
            3.25,
            3.5,
            3.0,
            3.25,
            3.75,
            4.0,
        ]
        for i in range(16):
            assert_almost_equal(
                output_host[i], Float32(expected[i]), atol=1e-5, rtol=1e-4
            )


def test_resize_linear_gpu_upsample_align_corners() raises:
    """Upsamples 2x2 to 4x4 with align_corners on the GPU.

    torch reference `interpolate(x, (4, 4), mode="bilinear",
    align_corners=True)`. The coordinate transform must stay in float32,
    since Metal has no float64 and fails to compile the kernel otherwise.
    """
    comptime input_layout = row_major[1, 1, 2, 2]()
    comptime output_layout = row_major[1, 1, 4, 4]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float32](4)
        input_host[0] = Float32(1.0)
        input_host[1] = Float32(2.0)
        input_host[2] = Float32(3.0)
        input_host[3] = Float32(4.0)

        var input_device = ctx.enqueue_create_buffer[.float32](4)
        var output_device = ctx.enqueue_create_buffer[.float32](16)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.AlignCorners,
            antialias=False,
        ](
            TileTensor(input_device, input_layout),
            TileTensor(output_device, output_layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float32](16)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        var expected = [
            1.0,
            1.33333,
            1.66667,
            2.0,
            1.66667,
            2.0,
            2.33333,
            2.66667,
            2.33333,
            2.66667,
            3.0,
            3.33333,
            3.0,
            3.33333,
            3.66667,
            4.0,
        ]
        for i in range(16):
            assert_almost_equal(
                output_host[i], Float32(expected[i]), atol=1e-4, rtol=1e-4
            )


def test_resize_linear_gpu_upsample_float16() raises:
    """Upsamples the 2x2->4x4 fixture at float16.

    The kernel accumulates in float32 and narrows on store, so these
    small-integer fixtures store exactly; a per-tap float16 rounding would
    shift the 0.25-tap values.
    """
    comptime input_layout = row_major[1, 1, 2, 2]()
    comptime output_layout = row_major[1, 1, 4, 4]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float16](4)
        input_host[0] = Float16(1.0)
        input_host[1] = Float16(2.0)
        input_host[2] = Float16(3.0)
        input_host[3] = Float16(4.0)

        var input_device = ctx.enqueue_create_buffer[.float16](4)
        var output_device = ctx.enqueue_create_buffer[.float16](16)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.HalfPixel,
            antialias=False,
        ](
            TileTensor(input_device, input_layout),
            TileTensor(output_device, output_layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float16](16)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        var expected = [
            1.0,
            1.25,
            1.75,
            2.0,
            1.5,
            1.75,
            2.25,
            2.5,
            2.5,
            2.75,
            3.25,
            3.5,
            3.0,
            3.25,
            3.75,
            4.0,
        ]
        for i in range(16):
            assert_equal(output_host[i], Float16(expected[i]))


def test_resize_linear_gpu_downsample_antialias() raises:
    """Downsamples 4x4 to 2x2 with half_pixel and antialias on the GPU.

    Mirrors the CPU test_downsample_sizes_linear_antialias fixture:
    torch reference `interpolate(x, (2, 2), mode="bilinear",
    antialias=True)`.
    """
    comptime input_layout = row_major[1, 1, 4, 4]()
    comptime output_layout = row_major[1, 1, 2, 2]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float32](16)
        for i in range(16):
            input_host[i] = Float32(i)

        var input_device = ctx.enqueue_create_buffer[.float32](16)
        var output_device = ctx.enqueue_create_buffer[.float32](4)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.HalfPixel,
            antialias=True,
        ](
            TileTensor(input_device, input_layout),
            TileTensor(output_device, output_layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float32](4)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        var expected = [3.57143, 5.14286, 9.85714, 11.42857]
        for i in range(4):
            assert_almost_equal(
                output_host[i], Float32(expected[i]), atol=1e-4, rtol=1e-4
            )


def test_resize_linear_gpu_two_axis_pass() raises:
    """Resizes two axes at different scales: 2x2 to 4x6.

    The height and width passes run through one scratch buffer in turn;
    a wrong ping-pong order scrambles both axes.
    """
    comptime input_layout = row_major[1, 1, 2, 2]()
    comptime output_layout = row_major[1, 1, 4, 6]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float32](4)
        input_host[0] = Float32(1.0)
        input_host[1] = Float32(2.0)
        input_host[2] = Float32(3.0)
        input_host[3] = Float32(4.0)

        var input_device = ctx.enqueue_create_buffer[.float32](4)
        var output_device = ctx.enqueue_create_buffer[.float32](24)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.HalfPixel,
            antialias=False,
        ](
            TileTensor(input_device, input_layout),
            TileTensor(output_device, output_layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float32](24)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        var expected = [
            1.0,
            1.0,
            1.33333,
            1.66667,
            2.0,
            2.0,
            1.5,
            1.5,
            1.83333,
            2.16667,
            2.5,
            2.5,
            2.5,
            2.5,
            2.83333,
            3.16667,
            3.5,
            3.5,
            3.0,
            3.0,
            3.33333,
            3.66667,
            4.0,
            4.0,
        ]
        for i in range(24):
            assert_almost_equal(
                output_host[i], Float32(expected[i]), atol=1e-4, rtol=1e-4
            )


def test_resize_linear_gpu_same_shape_copies() raises:
    """An unchanged shape takes the elementwise copy path, which must write."""

    comptime layout = row_major[1, 2, 3, 4]()

    with DeviceContext() as ctx:
        var input_host = ctx.enqueue_create_host_buffer[.float32](24)
        for i in range(24):
            input_host[i] = Float32(i)

        var input_device = ctx.enqueue_create_buffer[.float32](24)
        var output_device = ctx.enqueue_create_buffer[.float32](24)
        ctx.enqueue_copy(input_device, input_host)

        resize_linear_gpu[
            coordinate_transformation_mode=CoordinateTransformationMode.HalfPixel,
            antialias=False,
        ](
            TileTensor(input_device, layout),
            TileTensor(output_device, layout),
            ctx,
        )

        var output_host = ctx.enqueue_create_host_buffer[.float32](24)
        ctx.enqueue_copy(output_host, output_device)
        ctx.synchronize()

        for i in range(24):
            assert_equal(output_host[i], Float32(i))


def test_resize_linear_gpu_partial_vectors() raises:
    """Covers rows whose length is not a multiple of the outputs each thread
    writes, so the passes take their scalar tail paths."""
    comptime HalfPixel = CoordinateTransformationMode.HalfPixel
    with DeviceContext() as ctx:
        _check_against_cpu[.float32, .float32, HalfPixel, False](
            coord[1, 2, 3, 7], coord[1, 2, 5, 10], 1e-4, ctx
        )
        _check_against_cpu[.float32, .float32, HalfPixel, True](
            coord[1, 1, 9, 13], coord[1, 1, 4, 5], 1e-4, ctx
        )


def test_resize_linear_gpu_channels_last() raises:
    """Resizes the middle axes of channels-last tensors, so the innermost
    axis keeps its size and is read as contiguous vectors."""
    comptime HalfPixel = CoordinateTransformationMode.HalfPixel
    with DeviceContext() as ctx:
        _check_against_cpu[.float32, .float32, HalfPixel, False](
            coord[1, 5, 6, 3], coord[1, 9, 4, 3], 1e-4, ctx
        )
        _check_against_cpu[.float32, .float32, HalfPixel, True](
            coord[2, 8, 6, 8], coord[2, 3, 4, 8], 1e-4, ctx
        )


def test_resize_linear_gpu_low_rank() raises:
    with DeviceContext() as ctx:
        _check_against_cpu[
            .float32, .float32, CoordinateTransformationMode.HalfPixel, True
        ](coord[11], coord[4], 1e-4, ctx)
        _check_against_cpu[
            .float32, .float32, CoordinateTransformationMode.AlignCorners, False
        ](coord[3, 4], coord[7, 4], 1e-4, ctx)


def test_resize_linear_gpu_four_axes() raises:
    """Mixes upsampled and downsampled axes; four resized axes run the
    passes through both scratch buffers."""
    with DeviceContext() as ctx:
        _check_against_cpu[
            .float32, .float32, CoordinateTransformationMode.Asymmetric, False
        ](coord[3, 9, 2, 10], coord[2, 4, 5, 3], 1e-4, ctx)
        _check_against_cpu[
            .float32, .float32, CoordinateTransformationMode.HalfPixel, True
        ](coord[1, 1, 4, 12], coord[1, 1, 6, 3], 1e-4, ctx)


def test_resize_linear_gpu_converts_while_resizing() raises:
    """Reads 8-bit pixels or writes float16 in the same call as the resize."""
    comptime HalfPixel = CoordinateTransformationMode.HalfPixel
    with DeviceContext() as ctx:
        _check_against_cpu[.uint8, .float32, HalfPixel, False](
            coord[1, 3, 6, 10], coord[1, 3, 4, 7], 1e-3, ctx
        )
        _check_against_cpu[.uint8, .float32, HalfPixel, True](
            coord[1, 3, 12, 9], coord[1, 3, 5, 4], 1e-3, ctx
        )
        _check_against_cpu[.float32, .float16, HalfPixel, False](
            coord[1, 2, 5, 6], coord[1, 2, 8, 11], 0.25, ctx
        )


def main() raises:
    var suite = TestSuite()
    suite.test[test_resize_linear_gpu_upsample]()
    suite.test[test_resize_linear_gpu_upsample_align_corners]()
    suite.test[test_resize_linear_gpu_upsample_float16]()
    suite.test[test_resize_linear_gpu_downsample_antialias]()
    suite.test[test_resize_linear_gpu_two_axis_pass]()
    suite.test[test_resize_linear_gpu_same_shape_copies]()
    suite.test[test_resize_linear_gpu_partial_vectors]()
    suite.test[test_resize_linear_gpu_channels_last]()
    suite.test[test_resize_linear_gpu_low_rank]()
    suite.test[test_resize_linear_gpu_four_axes]()
    suite.test[test_resize_linear_gpu_converts_while_resizing]()
    suite^.run()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for native imaging index bounds and dtype checks."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import textwrap
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CORE_SRC = ROOT / "src" / "cuphoton" / "core" / "src"


def _gpu_ext():
    if importlib.util.find_spec("cuphoton.core._imaging_ext") is None:
        pytest.skip("native imaging extension is not built")
    cp = pytest.importorskip("cupy")
    if cp.cuda.runtime.getDeviceCount() == 0:
        pytest.skip("CUDA device is unavailable")
    from cuphoton.core._native_imaging import extension

    return cp, extension()


def test_native_selection_and_reproject_arithmetic_ubsan(tmp_path: Path):
    """Exercise production imaging_bounds.h helpers under host UBSan."""
    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")

    program = textwrap.dedent(
        """
        #include "imaging_bounds.h"

        #include <cassert>
        #include <climits>
        #include <cmath>
        #include <cstddef>
        #include <cstdint>
        #include <limits>
        #include <stdexcept>

        using cuphoton::imaging::clamp_round;
        using cuphoton::imaging::floor_in_support;
        using cuphoton::imaging::grid_blocks_1d;
        using cuphoton::imaging::is_supported_dtype;
        using cuphoton::imaging::is_supported_typestr;
        using cuphoton::imaging::kMaxExactDoubleIndex;
        using cuphoton::imaging::stamp_box_offset;
        using cuphoton::imaging::stamp_pixel_index;
        using cuphoton::imaging::stamp_tile_pixels;

        static bool throws_invalid(std::int64_t count, unsigned int block) {
            try {
                (void)grid_blocks_1d(count, block);
                return false;
            } catch (const std::invalid_argument&) {
                return true;
            }
        }

        int main() {
            const std::int64_t bounds[4] = {0, 1, 0, 2147483393LL};
            const std::int64_t width = 2147483393LL;
            std::int64_t span = 0;
            const std::int64_t total_pixels = stamp_tile_pixels(bounds, span);
            assert(span == 2147483393LL);
            assert(total_pixels == 2147483393LL);
            std::int64_t pixel = 2147483392LL;
            assert(pixel < total_pixels);
            const std::int64_t index =
                stamp_pixel_index(bounds, span, width, pixel);
            assert(index == 2147483392LL);
            assert(static_cast<std::size_t>(index / 32) == 67108856U);
            pixel += 256;
            assert(pixel == 2147483648LL);
            assert(!(pixel < total_pixels));

            assert(stamp_box_offset(536870912LL) == 2147483648ULL);

            const unsigned int blocks = grid_blocks_1d(INT_MAX, 256);
            assert(blocks == 8388608U);
            const std::int64_t last_i =
                static_cast<std::int64_t>(blocks - 1) * 256 + 255;
            assert(last_i == INT_MAX);
            assert(grid_blocks_1d(1, 256) == 1U);
            assert(grid_blocks_1d(
                       static_cast<std::int64_t>(INT_MAX) * 256LL, 256)
                == static_cast<unsigned int>(INT_MAX));
            assert(throws_invalid(0, 256));
            assert(throws_invalid(-1, 256));
            assert(throws_invalid(10, 0));
            assert(throws_invalid(
                static_cast<std::int64_t>(INT_MAX) * 256LL + 1LL, 256));

            assert(is_supported_dtype('b', 1));
            assert(!is_supported_dtype('b', 4));
            assert(!is_supported_dtype('f', 1));
            assert(is_supported_dtype('f', 2));

            char kind = 0;
            int itemsize = 0;
            assert(is_supported_typestr("|b1", kind, itemsize) && kind == 'b'
                && itemsize == 1);
            assert(is_supported_typestr("<u1", kind, itemsize) && kind == 'u'
                && itemsize == 1);
            assert(is_supported_typestr("=i1", kind, itemsize) && kind == 'i'
                && itemsize == 1);
            assert(is_supported_typestr("<f8", kind, itemsize) && kind == 'f'
                && itemsize == 8);
            assert(is_supported_typestr("=i4", kind, itemsize) && kind == 'i'
                && itemsize == 4);
            assert(!is_supported_typestr(nullptr, kind, itemsize));
            assert(!is_supported_typestr("", kind, itemsize));
            assert(!is_supported_typestr("<f16", kind, itemsize));
            assert(!is_supported_typestr("|f8", kind, itemsize));
            assert(!is_supported_typestr("|i4", kind, itemsize));
            assert(!is_supported_typestr(">f8", kind, itemsize));
            assert(!is_supported_typestr(">b1", kind, itemsize));
            assert(!is_supported_typestr("|b4", kind, itemsize));
            assert(!is_supported_typestr("<f1", kind, itemsize));
            assert(!is_supported_typestr("<fx", kind, itemsize));

            std::int64_t base = 0;
            const double nan_val = std::numeric_limits<double>::quiet_NaN();
            const double inf_val = std::numeric_limits<double>::infinity();
            assert(!floor_in_support(1e20, 100, 0, 2, base));
            assert(!floor_in_support(-1e20, 100, -3, 7, base));
            assert(!floor_in_support(nan_val, 100, 0, 2, base));
            assert(!floor_in_support(inf_val, 100, 0, 2, base));
            assert(!floor_in_support(-inf_val, 100, 0, 2, base));
            assert(!floor_in_support(
                1.0, kMaxExactDoubleIndex + 1, 0, 2, base));
            assert(floor_in_support(-0.25, 10, 0, 2, base) && base == -1);
            assert(!floor_in_support(-1.1, 10, 0, 2, base));
            assert(floor_in_support(9.75, 10, 0, 2, base) && base == 9);
            assert(!floor_in_support(10.0, 10, 0, 2, base));
            assert(floor_in_support(-2.5, 10, -3, 7, base) && base == -3);
            assert(floor_in_support(12.2, 10, -3, 7, base) && base == 12);
            assert(clamp_round(1e20, 10) == 9);
            assert(clamp_round(-1e20, 10) == 0);
            assert(clamp_round(nan_val, 10) == 0);
            assert(clamp_round(inf_val, 10) == 0);
            assert(clamp_round(-inf_val, 10) == 0);
            assert(clamp_round(3.6, 10) == 4);
            assert(clamp_round(1.0, kMaxExactDoubleIndex + 1)
                == kMaxExactDoubleIndex);
            return 0;
        }
        """
    )
    cpp_path = tmp_path / "check_native_bounds.cpp"
    bin_path = tmp_path / "check_native_bounds"
    cpp_path.write_text(program, encoding="utf-8")

    compile_cmd = [
        compiler,
        "-std=c++17",
        "-O1",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fsanitize=undefined",
        f"-I{CORE_SRC}",
        str(cpp_path),
        "-o",
        str(bin_path),
    ]
    compiled = subprocess.run(
        compile_cmd, capture_output=True, text=True, timeout=60
    )
    if compiled.returncode != 0:
        pytest.skip(f"UBSan host compile unavailable: {compiled.stderr}")

    ran = subprocess.run(
        [str(bin_path)], capture_output=True, text=True, timeout=60
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr


@pytest.mark.parametrize(
    "typestr",
    ["|b4", "|b2", "|f1", "<f1", "|b8", "|f8", "|i4", ">f8", "<fx"],
)
def test_native_array_rejects_malformed_dtype_pairs(typestr: str):
    """Reject malformed CUDA Array Interface typestrs."""
    cp, ext = _gpu_ext()
    buf = cp.zeros((2, 2), dtype=cp.uint8)

    class BadInterface:
        __cuda_array_interface__ = {
            "shape": (2, 2),
            "typestr": typestr,
            "data": (buf.data.ptr, False),
            "version": 3,
        }

    with pytest.raises(ValueError, match="unsupported CUDA array dtype"):
        ext.validate_mask(BadInterface(), cp.cuda.get_current_stream().ptr)


def test_native_array_rejects_invalid_data_pointer():
    """Raise ValueError cleanly when data[0] fails PyLong_AsVoidPtr."""
    cp, ext = _gpu_ext()

    class BadPointer:
        __cuda_array_interface__ = {
            "shape": (2, 2),
            "typestr": "<f8",
            "data": ("not-a-pointer", False),
            "version": 3,
        }

    with pytest.raises(ValueError, match="invalid CUDA array pointer"):
        ext.validate_mask(BadPointer(), cp.cuda.get_current_stream().ptr)


def test_native_array_rejects_raising_readonly_flag():
    """Clear Python error when data[1].__bool__ raises."""
    cp, ext = _gpu_ext()
    buf = cp.zeros((2, 2), dtype=cp.float64)

    class RaisingFlag:
        def __bool__(self) -> bool:
            raise RuntimeError("boom")

    class BadFlag:
        __cuda_array_interface__ = {
            "shape": (2, 2),
            "typestr": "<f8",
            "data": (buf.data.ptr, RaisingFlag()),
            "version": 3,
        }

    with pytest.raises(ValueError, match="invalid CUDA array read-only flag"):
        ext.validate_mask(BadFlag(), cp.cuda.get_current_stream().ptr)


def test_native_array_rejects_lone_surrogate_typestr():
    """Clear UnicodeEncodeError when typestr contains a lone surrogate."""
    cp, ext = _gpu_ext()
    buf = cp.zeros((2, 2), dtype=cp.float64)

    class SurrogateTypestr:
        __cuda_array_interface__ = {
            "shape": (2, 2),
            "typestr": "\ud800",
            "data": (buf.data.ptr, False),
            "version": 3,
        }

    with pytest.raises(
        ValueError,
        match="invalid CUDA Array Interface shape, data or dtype",
    ):
        ext.validate_mask(
            SurrogateTypestr(), cp.cuda.get_current_stream().ptr
        )


def test_native_array_rejects_invalid_strides():
    """Clear Python error when strides contains non-integer entries."""
    cp, ext = _gpu_ext()
    buf = cp.zeros((2, 2), dtype=cp.float64)

    class BadStrides:
        __cuda_array_interface__ = {
            "shape": (2, 2),
            "typestr": "<f8",
            "data": (buf.data.ptr, False),
            "strides": ("bad", 8),
            "version": 3,
        }

    with pytest.raises(ValueError, match="invalid CUDA array strides"):
        ext.validate_mask(BadStrides(), cp.cuda.get_current_stream().ptr)


def test_native_stamp_mask_handles_empty_boxes_and_empty_mask():
    """Handle empty boxes and empty mask without null-buffer launches."""
    cp, ext = _gpu_ext()
    stream_ptr = cp.cuda.get_current_stream().ptr

    empty_boxes = cp.empty((0, 4), dtype=cp.int64)
    mask = cp.ones((4, 4), dtype=bool)
    ext.stamp_mask(empty_boxes, mask, stream_ptr)
    assert not bool(cp.any(mask))

    empty_mask = cp.empty((0, 10), dtype=bool)
    zero_box = cp.asarray([[0, 0, 0, 0]], dtype=cp.int64)
    ext.stamp_mask(zero_box, empty_mask, stream_ptr)
    assert empty_mask.shape == (0, 10)


def test_native_reproject_extreme_coordinates_do_not_overflow():
    """Extreme coordinates keep image and mask clean across modes."""
    cp, ext = _gpu_ext()
    stream_ptr = cp.cuda.get_current_stream().ptr
    source = cp.arange(16, dtype=cp.float64).reshape(4, 4)
    mask = cp.ones((4, 4), dtype=cp.uint8)
    x = cp.asarray(np.array([[1e20, -1e20], [-0.25, 3.75]], dtype=np.float64))
    y = cp.asarray(np.array([[1e20, -1e20], [1.0, 2.0]], dtype=np.float64))
    area = cp.ones((2, 2), dtype=cp.float64)
    valid_false = cp.zeros((2, 2), dtype=bool)
    out = cp.empty((2, 2), dtype=cp.float64)
    out_mask = cp.empty((2, 2), dtype=cp.uint8)

    ext.reproject(
        source,
        None,
        mask,
        x,
        y,
        area,
        valid_false,
        out,
        None,
        out_mask,
        0,
        3,
        0,
        0,
        0,
        float("nan"),
        float("nan"),
        2,
        stream_ptr,
    )
    host_mask = cp.asnumpy(out_mask)
    # Extreme coordinates receive only invalid_mask bit (2), no source bits.
    assert host_mask[0, 0] == 2
    assert host_mask[0, 1] == 2
    # Near-edge coordinates (-0.25, 1.0) and (3.75, 2.0) overlap source taps.
    assert host_mask[1, 0] == 3
    assert host_mask[1, 1] == 3

    # Exercise valid=True for bilinear (interpolation=0) and Lanczos (1).
    x_extreme = cp.asarray(
        np.array([[1e20, -1e20], [np.nan, np.inf]], dtype=np.float64)
    )
    y_extreme = cp.asarray(
        np.array([[1e20, -1e20], [1.0, -np.inf]], dtype=np.float64)
    )
    valid_true = cp.ones((2, 2), dtype=bool)
    fill = -999.0

    # Bilinear (interpolation=0): out-of-support coordinates keep fill.
    out_bilin = cp.empty((2, 2), dtype=cp.float64)
    ext.reproject(
        source,
        None,
        mask,
        x_extreme,
        y_extreme,
        area,
        valid_true,
        out_bilin,
        None,
        out_mask,
        0,
        3,
        0,
        0,
        0,
        fill,
        fill,
        2,
        stream_ptr,
    )
    assert np.all(cp.asnumpy(out_bilin) == fill)
    assert np.all(cp.asnumpy(out_mask) == 2)

    # Lanczos (interpolation=1): finite extremes clamp to corners;
    # NaN/Inf keep fill.
    out_lanczos = cp.empty((2, 2), dtype=cp.float64)
    ext.reproject(
        source,
        None,
        mask,
        x_extreme,
        y_extreme,
        area,
        valid_true,
        out_lanczos,
        None,
        out_mask,
        1,
        3,
        0,
        0,
        0,
        fill,
        fill,
        2,
        stream_ptr,
    )
    host_lanczos = cp.asnumpy(out_lanczos)
    assert host_lanczos[0, 0] == 15.0
    assert host_lanczos[0, 1] == 0.0
    assert host_lanczos[1, 0] == fill
    assert host_lanczos[1, 1] == fill
    assert np.all(cp.asnumpy(out_mask) == 2)

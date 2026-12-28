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
    """Verify widened selection indexing and reproject guards under UBSan."""
    compiler = shutil.which("clang++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable")

    api_source = (CORE_SRC / "imaging_api.h").read_text(encoding="utf-8")
    selection_source = (CORE_SRC / "imaging_selection.cu").read_text(
        encoding="utf-8"
    )
    reproject_source = (CORE_SRC / "imaging_reproject.cu").read_text(
        encoding="utf-8"
    )

    assert "is_supported_dtype(kind, itemsize)" in api_source
    assert "boxes.shape[0] > INT_MAX" in selection_source
    assert "static_cast<std::size_t>(box) * 4" in selection_source
    assert (
        "const std::int64_t total_pixels = height * span;" in selection_source
    )
    assert "floor_in_support(" in reproject_source
    assert "clamp_round(" in reproject_source

    program = textwrap.dedent(
        """
        #include <cassert>
        #include <climits>
        #include <cmath>
        #include <cstddef>
        #include <cstdint>
        #include <limits>

        using Index = std::int64_t;

        inline bool is_supported_dtype(char kind, int itemsize) {
            switch (kind) {
            case 'b':
                return itemsize == 1;
            case 'f':
                return itemsize == 2 || itemsize == 4 || itemsize == 8;
            case 'i':
            case 'u':
                return itemsize == 1 || itemsize == 2 || itemsize == 4
                    || itemsize == 8;
            default:
                return false;
            }
        }

        inline bool floor_in_support(
            double coord, Index limit, int start, int window, Index& base) {
            if (!std::isfinite(coord)) {
                return false;
            }
            const double floored = std::floor(coord);
            const double min_base = double(-(start + window - 1));
            const double max_base = double(limit - 1 - start);
            if (floored < min_base || floored > max_base) {
                return false;
            }
            base = Index(floored);
            return true;
        }

        inline Index clamp_round(double coord, Index limit) {
            if (coord <= 0.0) {
                return 0;
            }
            if (coord >= double(limit - 1)) {
                return limit - 1;
            }
            const Index rounded = std::llround(coord);
            return rounded < 0 ? 0 : (rounded >= limit ? limit - 1 : rounded);
        }

        int main() {
            const std::int64_t bounds[4] = {0, 1, 0, 2147483393LL};
            const std::int64_t width = 2147483393LL;
            const std::int64_t height = bounds[1] - bounds[0];
            const std::int64_t span = bounds[3] - bounds[2];
            const std::int64_t total_pixels = height * span;
            std::int64_t pixel = 2147483392LL;
            assert(pixel < total_pixels);
            const std::int64_t index =
                (bounds[0] + pixel / span) * width + bounds[2] + pixel % span;
            assert(index == 2147483392LL);
            assert(static_cast<std::size_t>(index / 32) == 67108856U);
            pixel += 256;
            assert(pixel == 2147483648LL);
            assert(!(pixel < total_pixels));

            const std::int64_t box = 536870912LL;
            assert(static_cast<std::size_t>(box) * 4 == 2147483648ULL);

            const std::int64_t max_size = INT_MAX;
            const unsigned int blocks =
                static_cast<unsigned int>((max_size + 255) / 256);
            assert(blocks == 8388608U);
            const std::int64_t last_i =
                static_cast<std::int64_t>(blocks - 1) * 256 + 255;
            assert(last_i == INT_MAX);

            assert(is_supported_dtype('b', 1));
            assert(!is_supported_dtype('b', 4));
            assert(!is_supported_dtype('f', 1));
            assert(is_supported_dtype('f', 2));

            Index base = 0;
            assert(!floor_in_support(1e20, 100, 0, 2, base));
            assert(!floor_in_support(-1e20, 100, -3, 7, base));
            assert(floor_in_support(-0.25, 10, 0, 2, base) && base == -1);
            assert(!floor_in_support(-1.1, 10, 0, 2, base));
            assert(floor_in_support(9.75, 10, 0, 2, base) && base == 9);
            assert(!floor_in_support(10.0, 10, 0, 2, base));
            assert(floor_in_support(-2.5, 10, -3, 7, base) && base == -3);
            assert(floor_in_support(12.2, 10, -3, 7, base) && base == 12);
            assert(clamp_round(1e20, 10) == 9);
            assert(clamp_round(-1e20, 10) == 0);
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
        "-fsanitize=undefined",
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


@pytest.mark.parametrize("typestr", ["|b4", "|b2", "|f1", "<f1", "|b8"])
def test_native_array_rejects_malformed_dtype_pairs(typestr: str):
    """Reject malformed (kind, itemsize) CUDA Array Interface typestrs."""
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


def test_native_reproject_extreme_coordinates_do_not_overflow():
    """Extreme finite coordinates outside support leave mask/image clean."""
    cp, ext = _gpu_ext()
    source = cp.arange(16, dtype=cp.float64).reshape(4, 4)
    mask = cp.ones((4, 4), dtype=cp.uint8)
    x = cp.asarray(np.array([[1e20, -1e20], [-0.25, 3.75]], dtype=np.float64))
    y = cp.asarray(np.array([[1e20, -1e20], [1.0, 2.0]], dtype=np.float64))
    area = cp.ones((2, 2), dtype=cp.float64)
    valid = cp.asarray(np.array([[False, False], [False, False]], dtype=bool))
    out = cp.empty((2, 2), dtype=cp.float64)
    out_mask = cp.empty((2, 2), dtype=cp.uint8)

    ext.reproject(
        source,
        None,
        mask,
        x,
        y,
        area,
        valid,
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
        cp.cuda.get_current_stream().ptr,
    )
    host_mask = cp.asnumpy(out_mask)
    # Extreme coordinates receive only invalid_mask bit (2), no source bits.
    assert host_mask[0, 0] == 2
    assert host_mask[0, 1] == 2
    # Near-edge coordinates (-0.25, 1.0) and (3.75, 2.0) overlap source taps.
    assert host_mask[1, 0] == 3
    assert host_mask[1, 1] == 3

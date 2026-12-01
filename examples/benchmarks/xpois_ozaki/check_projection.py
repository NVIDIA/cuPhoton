# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Check CUDA against integer dot products with exact rational rounding."""

import argparse
import ctypes as ct
import json
import math
from fractions import Fraction
from pathlib import Path

import cupy as cp
import numpy as np


def scaled_rows(matrix):
    rows, inverse_exponents = [], []
    for row in matrix:
        maximum = float(abs(row).max())
        exponent = math.frexp(maximum)[1] - 53 if maximum else 0
        rows.append([int(math.ldexp(float(v), -exponent)) for v in row])
        inverse_exponents.append(exponent)
    return rows, inverse_exponents


def reference(a, b):
    left, sa = scaled_rows(a)
    right, sb = scaled_rows(b)
    result = np.empty((len(b), len(a)))
    for j, col in enumerate(right):
        for i, row in enumerate(left):
            integer = sum(x * y for x, y in zip(row, col, strict=True))
            shift = sa[i] + sb[j]
            exact = (
                Fraction(integer * 2**shift)
                if shift >= 0
                else Fraction(integer, 2**-shift)
            )
            try:
                result[j, i] = float(exact)
            except OverflowError:
                result[j, i] = math.copysign(math.inf, integer)
    return result


def samples():
    rng = np.random.default_rng(20261201)
    for n in (1, 17, 197):
        a = rng.standard_normal((9, 225))
        b = rng.standard_normal((n, 225))
        a[0] = 0
        b[0] = 0 if n == 17 else b[0]
        a[1] = -1
        b[-1] = 1
        a[2] = np.ldexp(a[2], rng.integers(-53, 54, 225))
        b[:, 0::11] *= 2**-65
        yield f"signed_skewed_{n}", a, b
    a, b = np.zeros((9, 225)), np.zeros((7, 225))
    a[:, :4] = [
        (1, 0, 0, 0),
        (-1, 0, 0, 0),
        (0, 1, 0, 0),
        (0, 0, 1, 0),
        (1, 1, 1, 0),
        (1, -1, 0, 0),
        (0, 0, 0, 0),
        (0.5, 0.25, 0, 0),
        (1, -1, 1, -1),
    ]
    tiny = np.nextafter(0.0, 1.0)
    b[:, :4] = [
        (tiny, tiny, 0, -tiny),
        (0, 0, tiny, 0),
        (1, 1, 1, 1),
        (tiny, 2 * tiny, -tiny, 0),
        (2**-1022, -(2**-1022), tiny, tiny),
        (1.0, -1.0, 2**-52, -(2**-53)),
        (0, 0, 0, 0),
    ]
    yield "ties_subnormal_cancellation", a, b


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled for validation")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--library",
        type=Path,
        default=Path(__file__).with_name("paper_projection.so"),
    )
    args = p.parse_args()
    lib = ct.CDLL(str(args.library.resolve()))
    fn = lib.xpois_paper_project
    fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4
    fn.restype = ct.c_int
    checks = []
    for label, a, b in samples():
        expected = reference(a, b)
        da, db = cp.asarray(a), cp.asarray(b)
        stream = cp.cuda.get_current_stream()
        for fp4 in (True, False):
            result = cp.empty(expected.shape)
            assert (
                fn(
                    fp4,
                    len(b),
                    da.data.ptr,
                    db.data.ptr,
                    result.data.ptr,
                    stream.ptr,
                )
                == 0
            )
            actual = result.get()
            mismatches = actual.view("u8") != expected.view("u8")
            if mismatches.any():
                ij = tuple(np.argwhere(mismatches)[0])
                raise AssertionError(
                    (
                        label,
                        fp4,
                        ij,
                        actual[ij].hex(),
                        expected[ij].hex(),
                        int(mismatches.sum()),
                    )
                )
            checks.append(
                dict(
                    case=label,
                    format="E2M1" if fp4 else "E4M3",
                    bitwise_matches=actual.size,
                )
            )
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()

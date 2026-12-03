# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Verify the C++ tables and independent round-once CPU projection.

No import from generate_scheme. The reference uses exact binary64 rational
values and dot products of independently rounded-toward-zero scaled inputs.
Physical-result simulation uses exact, representable FP4/FP8 digits and FP32
matrix multiplication; this tests the numerical construction on CPU. The
hardware accumulation premise still needs separate testing for each GPU path.
"""

import argparse
import json
import math
import re
import struct
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read_scheme(path, fmt):
    text = path.read_text()
    digit_blocks = re.findall(
        r"inline constexpr int (fp[48]_\d+_[ab])\[\] = \{([^}]+)\};",
        text,
        re.S,
    )
    tables = {
        name: np.fromstring(
            body.rstrip().rstrip(","), dtype=np.int32, sep=","
        )
        for name, body in digit_blocks
    }
    body = re.search(
        rf"inline constexpr Modulus {fmt}_mods\[\] = \{{([^;]+)\}};",
        text,
        re.S,
    ).group(1)
    channels = []
    for m, q, w, a, b in re.findall(
        r"\{(\d+), (\d+), \{([\d, ]+)\}, (\w+), (\w+)\}", body
    ):
        m, q = int(m), int(q)
        left = tables[a].reshape(m, q)
        right = left if b == "nullptr" else tables[b].reshape(m, q)
        weights = [int(v) for v in w.split(",")]
        assert len(weights) == q
        channels.append((m, weights, left, right))
    assert channels
    return channels


def encodings(fmt):
    # Decode every finite bit pattern using the IEEE-like E/M fields. NV
    # E4M3 encodes NaN at exponent=15/fraction=7; E2M1 has no NaN/Inf.
    n_exp, n_frac, bias = (2, 1, 1) if fmt == "fp4" else (4, 3, 7)
    results = set()
    for raw in range(1 << (1 + n_exp + n_frac)):
        exponent = (raw >> n_frac) & ((1 << n_exp) - 1)
        fraction = raw & ((1 << n_frac) - 1)
        if fmt == "fp8" and exponent == 15 and fraction == 7:
            continue
        sign = -1 if raw >> (n_exp + n_frac) else 1
        value = (
            math.ldexp(fraction / (1 << n_frac), 1 - bias)
            if exponent == 0
            else math.ldexp(1 + fraction / (1 << n_frac), exponent - bias)
        )
        results.add(sign * value)
    return results


def quantize_row(row):
    # as_integer_ratio is exact even for subnormals. Integer shifting avoids
    # intermediate over-/underflow for exponents outside FP64's value range.
    scale = (
        53 - math.frexp(max(abs(float(x)) for x in row))[1] if any(row) else 0
    )
    result = []
    for value in row:
        n, d = float(value).as_integer_ratio()
        if scale >= 0:
            n = n << scale
        else:
            d = d << (-scale)
        q = (abs(n) // d) * (1 if n >= 0 else -1)
        assert abs(q) < 2**53
        result.append(q)
    return scale, result


def final_float(integer, shift):
    x = (
        Fraction(integer, 1 << shift)
        if shift > 0
        else Fraction(integer << -shift, 1)
    )
    try:
        return float(x)
    except OverflowError:
        return -math.inf if integer < 0 else math.inf


def simulate(left_rows, right_rows, channels, fmt):
    s_left, x = zip(*(quantize_row(v) for v in left_rows), strict=True)
    s_right, y = zip(*(quantize_row(v) for v in right_rows), strict=True)
    a, b = np.asarray(x, dtype=np.int64), np.asarray(y, dtype=np.int64)
    total = math.prod(c[0] for c in channels)
    reconstruction = np.full((len(a), len(b)), 0, dtype=object)
    factor = 2 if fmt == "fp4" else 1
    for m, weights, atable, btable in channels:
        residues = np.zeros((len(a), len(b)), dtype=np.int64)
        for k, w in enumerate(weights):
            lhs = atable[a % m, k].astype(np.float32) / np.float32(factor)
            rhs = btable[b % m, k].astype(np.float32) / np.float32(factor)
            physical = lhs @ rhs.T
            logical = physical * np.float32(factor**2)
            assert np.array_equal(logical, np.rint(logical))
            residues = (residues + w * (logical.astype(np.int64) % m)) % m
        partial = total // m
        reconstruction += residues.astype(object) * (
            partial * pow(partial, -1, m)
        )
    for i in range(len(a)):
        for j in range(len(b)):
            dot = sum(a * b for a, b in zip(x[i], y[j], strict=True))
            value = reconstruction[i, j] % total
            if 2 * value > total:
                value -= total
            assert value == dot, (i, j)
            reconstruction[i, j] = final_float(value, s_left[i] + s_right[j])
    return np.asarray(reconstruction, dtype=np.float64)


def verify_tables(channels, fmt, k=225):
    divisor = 2 if fmt == "fp4" else 1
    legal = encodings(fmt)
    modulus_pairs = 0
    peak_acc, peak_ep = 0, 0
    moduli = [c[0] for c in channels]
    for i, (m, w, left, right) in enumerate(channels):
        assert all(math.gcd(m, j) == 1 for j in moduli[:i])
        assert all(
            float(v) / divisor in legal
            for v in set(left.flat) | set(right.flat)
        )
        assert not left[0].any() and not right[0].any()
        # Outer products in Python integers verify every pair of residues.
        for a in range(m):
            result = (
                np.asarray(w, dtype=object) * left[a].astype(object)
            ) @ right.astype(object).T
            assert np.array_equal(result % m, (a * np.arange(m)) % m), (
                fmt,
                m,
                a,
            )
        modulus_pairs += m * m
        acc = int(
            (k * np.abs(left).max(axis=0) * np.abs(right).max(axis=0)).max()
        )
        ep = max(2 * m, (m - 1) * sum(w))
        assert acc <= 2**24 and ep <= 2**24
        peak_acc, peak_ep = max(peak_acc, acc), max(peak_ep, ep)
    P = math.prod(moduli)
    assert (k << 107) < P < (1 << 127)
    return {
        "all_residue_pairs": modulus_pairs,
        "upper_bound_each_logical_dot": peak_acc,
        "upper_bound_reduce_then_combine": peak_ep,
        "q": sum(len(c[1]) for c in channels),
        "channels": len(channels),
        "P_dec": str(P),
        "P_bits": P.bit_length(),
    }


def test_rows(k=225):
    rng = np.random.default_rng(754733)
    low = np.nextafter(0.0, 1.0)
    high = np.finfo(float).max
    rows = [rng.normal(size=k) for _ in range(4)]
    rows.extend(
        [
            np.zeros(k),
            np.ones(k),
            -np.ones(k),
            np.full(k, high),
            np.full(k, -high),
            np.full(k, low),
            np.full(k, -low),
            np.ldexp(
                rng.uniform(-1, 1, size=k), rng.integers(-1070, 1000, size=k)
            ),
            np.tile(np.array([1.0, -1.0]), (k + 1) // 2)[:k],
        ]
    )
    # Severe cancellation and shared-exponent tails; exact results include
    # zeros, +/- infinity on final overflow, and subnormal rounded outputs.
    one = np.zeros(k)
    one[0] = 1.0
    if k > 1:
        one[1] = 2**-54
    rows.append(one)
    right = [*rows, np.roll(rows[-2], 1)]
    return np.stack(rows), np.stack(right)


def reference(rows_a, rows_b):
    values = np.empty((len(rows_a), len(rows_b)))
    for i, a in enumerate(rows_a):
        sa, x = quantize_row(a)
        for j, b in enumerate(rows_b):
            sb, y = quantize_row(b)
            values[i, j] = final_float(
                sum(a * b for a, b in zip(x, y, strict=True)), sa + sb
            )
    return values


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled for validation")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--header", type=Path, default=HERE / "scheme_tables.h")
    p.add_argument(
        "--k", type=int, default=225, help="Certified dot-product length"
    )
    args = p.parse_args()
    if not 1 <= args.k <= 8192:
        p.error("k must be in [1, 8192]")
    rows_a, rows_b = test_rows(args.k)
    truth = reference(rows_a, rows_b)
    # Check exact halfway cases for round-to-nearest, ties-to-even.
    assert final_float(2**53 + 1, 53) == 1.0
    assert final_float(2**53 + 3, 53) == 1 + 2**-51
    assert (
        final_float(1, 1075) == 0.0
        and struct.pack(">d", final_float(-1, 1075)).hex()
        == "8000000000000000"
    )
    assert final_float(3, 1075) == 2**-1073
    # A two-step conversion to float and then ldexp incorrectly rounds down
    # when the exact intermediate is just above the subnormal midpoint.
    assert final_float((1 << 60) + 1, 1135) == np.nextafter(0.0, 1.0)
    assert quantize_row([1.0, 2**-54])[1][1] == 0
    v = {
        "header_sha256": sha256(args.header.read_bytes()).hexdigest(),
        "k": args.k,
        "reference_output_sha256": sha256(truth.tobytes()).hexdigest(),
        "formats": {},
    }
    for fmt in ("fp4", "fp8"):
        channels = read_scheme(args.header, fmt)
        record = verify_tables(channels, fmt, args.k)
        out = simulate(rows_a, rows_b, channels, fmt)
        assert np.array_equal(out.view(np.uint64), truth.view(np.uint64))
        record["matched_binary64_dots"] = truth.size
        v["formats"][fmt] = record
    result = json.dumps(v, indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()

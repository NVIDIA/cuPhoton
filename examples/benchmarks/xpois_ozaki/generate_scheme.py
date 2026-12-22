# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Build certified FP4/FP8 residue tables for a chosen dot-product length.

The finite search includes prime powers up to 225 (FP4) or 384 (FP8),
bases 2..32, one limb, two-limb Toom and two-limb schoolbook forms.
The prime-power restriction makes exact minimum-count selection over this
candidate pool an integer dynamic program with one group per prime.
"""

import argparse
import json
from dataclasses import dataclass
from math import gcd, isqrt, prod
from pathlib import Path

import numpy as np

LIMIT = 1 << 24
HERE = Path(__file__).resolve().parent


@dataclass
class Channel:
    modulus: int
    base: int
    form: str
    weights: tuple
    left: np.ndarray
    right: np.ndarray

    @property
    def rank(self):
        return len(self.weights)


def alphabet(fmt, k):
    if fmt == "fp4":
        magnitudes = [
            1,
            2,
            3,
            4,
            6,
            8,
            12,
        ]  # E2M1 binary spacing, logical = 2 * stored
    else:
        # Every E4M3 logical integer in this K-limited range is exactly
        # representable without scaling.
        magnitudes = [
            n
            for n in range(1, min(448, isqrt(LIMIT // k)) + 1)
            if n % (1 << max(n.bit_length() - 4, 0)) == 0
        ]
    return np.array(
        sorted({0, *magnitudes, *(-x for x in magnitudes)}), dtype=np.int32
    )


def prime_powers(limit):
    primes = [
        i
        for i in range(2, limit + 1)
        if all(i % d for d in range(2, isqrt(i) + 1))
    ]
    for p in primes:
        m = p
        values = []
        while m <= limit:
            values.append(m)
            m *= p
        yield p, values


def least_table(residue, cost, modulus):
    # Stable tie order follows the sorted limb alphabet. Rank rows by largest
    # absolute plane value, sum of absolute values, then original index.
    order = np.lexsort((np.arange(len(residue)), cost[1], cost[0], residue))
    sorted_r = residue[order]
    first = order[np.r_[True, sorted_r[1:] != sorted_r[:-1]]]
    return first if len(first) == modulus else None


def candidates(fmt, k):
    values = alphabet(fmt, k)
    x, y = np.meshgrid(values, values, indexing="ij")
    x = x.ravel()
    y = y.ravel()
    toom = np.isin(x + y, values)
    one_cost = (np.abs(values), np.abs(values))
    best = {}
    max_m = 225 if fmt == "fp4" else 384
    for _, powers in prime_powers(max_m):
        for m in powers:
            single = least_table(values % m, one_cost, m)
            if single is not None:
                left = values[single, None]
                best[m] = Channel(m, 0, "one", (1,), left, left)
                continue
            if m > len(x):
                continue
            score = None
            for b in range(2, min(32, m - 1) + 1):
                for kind in ("toom", "school"):
                    if kind == "toom":
                        xx, yy = x[toom], y[toom]
                        if len(xx) < m:
                            continue
                        planes = np.column_stack((xx, xx + yy, yy))
                        raw_weights = (1 - b, b, b * b - b)
                        swapped = (0, 1, 2)
                    else:
                        xx, yy = x, y
                        planes = np.column_stack((x, x, y, y))
                        raw_weights = (1, b, b, b * b)
                        swapped = (0, 2, 1, 3)
                    active = [i for i, w in enumerate(raw_weights) if w % m]
                    weights = tuple(raw_weights[i] % m for i in active)
                    if score is not None and len(weights) > score[0]:
                        continue
                    magnitude = np.abs(planes).max(axis=1)
                    cost = (magnitude, np.abs(planes).sum(axis=1))
                    ix = least_table((xx + b * yy) % m, cost, m)
                    if ix is None:
                        continue
                    left = planes[ix][:, active].copy()
                    right = planes[ix][:, [swapped[i] for i in active]].copy()
                    bound = (
                        k
                        * np.abs(left).max(axis=0).astype(np.int64)
                        * np.abs(right).max(axis=0)
                    )
                    if (
                        max(bound) > LIMIT
                        or max(2 * m, (m - 1) * sum(weights)) > LIMIT
                    ):
                        continue
                    key = (
                        len(weights),
                        max(bound),
                        sum(bound),
                        kind != "toom",
                        b,
                    )
                    if score is None or key < score:
                        best[m] = Channel(m, b, kind, weights, left, right)
                        score = key
    return best


def select(pool, k):
    # With only prime powers in the pool, selecting at most one power per
    # prime is necessary and sufficient for pairwise coprimality. Each state
    # retains the largest exact product at a given GEMM count.
    states = {0: (1, ())}
    for _, powers in prime_powers(max(pool)):
        before = states.copy()
        for q, (p, mods) in before.items():
            for m in powers:
                if m not in pool:
                    continue
                newq = q + pool[m].rank
                product = p * m
                if product > states.get(newq, (0, ()))[0]:
                    states[newq] = (product, mods + (m,))
    q = min(q for q, (p, _) in states.items() if p > (k << 107))
    product, mods = states[q]
    assert product < 2**127
    return [pool[m] for m in mods], max(
        p for cost, (p, _) in states.items() if cost < q
    )


def certify(fmt, channels, k):
    allowed = set(alphabet(fmt, k).tolist())
    for c in channels:
        m = c.modulus
        assert c.left.shape == c.right.shape == (m, c.rank) and c.rank <= 8
        assert set(c.left.flat) <= allowed and set(c.right.flat) <= allowed
        assert not c.left[0].any() and not c.right[0].any()
        residues = np.arange(m, dtype=np.int64)
        expected = np.outer(residues, residues) % m
        found = (
            c.left.astype(np.int64) * np.array(c.weights, dtype=np.int64)
        ) @ c.right.astype(np.int64).T
        assert np.array_equal(found % m, expected), (fmt, m, c.form)
        bounds = (
            k
            * np.abs(c.left).max(0).astype(np.int64)
            * np.abs(c.right).max(0)
        )
        assert (
            bounds.max() <= LIMIT
            and (m - 1) * sum(c.weights) <= LIMIT
            and 2 * m <= LIMIT
        )
    moduli = [c.modulus for c in channels]
    assert all(
        gcd(x, y) == 1 for i, x in enumerate(moduli) for y in moduli[:i]
    )
    assert (k << 107) < prod(moduli) < 2**127


def write_header(schemes, path):
    lines = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION"
        " & AFFILIATES.",
        "// Generated by generate_scheme.py. Each table has integer digits"
        " in [modulus][planes] order.",
        "// clang-format off",
        "#pragma once",
        "namespace xpois {",
        "struct Modulus { int m, planes, weights[8];"
        " const int *digits; const int *right_digits; };",
        "struct Scheme { int count; const Modulus *mods; };",
    ]
    for fmt, channels in schemes.items():
        for i, c in enumerate(channels):
            for name, t in (("a", c.left), ("b", c.right)):
                if name == "b" and np.array_equal(c.left, c.right):
                    continue
                lines.append(f"inline constexpr int {fmt}_{i}_{name}[] = {{")
                flat = t.flatten().tolist()
                for j in range(0, len(flat), 24):
                    lines.append(
                        "  " + ", ".join(map(str, flat[j : j + 24])) + ","
                    )
                lines.append("};")
        lines.append(f"inline constexpr Modulus {fmt}_mods[] = {{")
        for i, c in enumerate(channels):
            b = (
                "nullptr"
                if np.array_equal(c.left, c.right)
                else f"{fmt}_{i}_b"
            )
            weights = ", ".join(map(str, c.weights))
            left = f"{fmt}_{i}_a"
            lines.append(
                f"  {{{c.modulus}, {c.rank}, {{{weights}}}, {left}, {b}}},"
            )
        lines.append("};")
        lines.append(
            f"inline constexpr Scheme {fmt}_scheme"
            f" = {{{len(channels)}, {fmt}_mods}};"
        )
    lines.extend(
        [
            "inline constexpr const Scheme &get_scheme(bool fp4) {",
            "    return fp4 ? fp4_scheme : fp8_scheme;",
            "}",
            "} // namespace xpois",
            "// clang-format on",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def generate(k=225):
    schemes = {}
    reports = {}
    for fmt in ("fp4", "fp8"):
        pool = candidates(fmt, k)
        channels, smaller_max = select(pool, k)
        certify(fmt, channels, k)
        product = prod(c.modulus for c in channels)
        reports[fmt] = {
            "k": k,
            "q": sum(c.rank for c in channels),
            "moduli_product": str(product),
            "product_bits": product.bit_length(),
            "window_required_strictly_greater_than": str(k << 107),
            "max_product_at_any_smaller_q_in_pool": str(smaller_max),
            "feasible_prime_powers_in_pool": len(pool),
            "channels": [
                {
                    "m": c.modulus,
                    "base": c.base,
                    "form": c.form,
                    "rank": c.rank,
                    "weights": c.weights,
                }
                for c in channels
            ],
        }
        schemes[fmt] = channels
    return schemes, reports


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError(
            "Run with assertions enabled to certify the tables"
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--k", type=int, default=225, help="Dot-product length"
    )
    parser.add_argument(
        "--header", type=Path, default=HERE / "scheme_tables.h"
    )
    parser.add_argument(
        "--certificate", type=Path, default=HERE / "scheme_certificate.json"
    )
    args = parser.parse_args()
    if not 1 <= args.k <= 8192:
        parser.error("k must be in [1, 8192]")
    schemes, reports = generate(args.k)
    write_header(schemes, args.header)
    args.certificate.write_text(json.dumps(reports, indent=2) + "\n")
    for fmt, r in reports.items():
        print(
            fmt,
            r["q"],
            len(r["channels"]),
            r["product_bits"],
            r["moduli_product"],
            flush=True,
        )

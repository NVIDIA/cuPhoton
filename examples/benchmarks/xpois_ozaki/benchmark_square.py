# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Time square FP64 GEMM including conversion and reconstruction."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from benchmark_calibration import check_control_environment, contraction


def benchmark(order, build_dir, repeats):
    import cupy as cp

    check_control_environment()
    rng = cp.random.RandomState(2491)

    def matrix():
        return cp.ldexp(
            rng.standard_normal((order, order)),
            rng.randint(-20, 20, size=(order, 1), dtype="i"),
        )

    a, b = matrix(), matrix()
    rows, cols = np.random.default_rng(995).integers(0, order, size=(2, 64))
    left = cp.asnumpy(a[cols]).astype(np.longdouble)
    right = cp.asnumpy(b[rows]).astype(np.longdouble)
    terms = left * right
    expected = terms.sum(axis=1)
    scale = np.abs(terms).sum(axis=1)
    expression = "qyx,nyx->nq"
    sync = cp.cuda.get_current_stream().synchronize
    props = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    records = {}
    with ExitStack() as stack:
        operators = {}
        for mode in ("native", "dynamic", "fixed55", "fp8", "fp4"):
            operators[mode], digest = contraction(
                cp, stack, build_dir, order, order, mode
            )
            records[mode] = {"ms": [], "library_sha256": digest}
        base = operators["native"](expression, a, b)
        norm = cp.linalg.norm(base)
        for mode, project in operators.items():
            result = project(expression, a, b)
            relative = float(cp.linalg.norm(result - base) / norm)
            sample = cp.asnumpy(result[rows, cols]).astype(np.longdouble)
            error = float((np.abs(sample - expected) / scale).max())
            if not (relative <= 1e-12 and error <= 1e-12):
                raise ValueError(f"{mode} failed the square-product check")
            records[mode].update(
                relative_frobenius=relative, max_sample_scaled_error=error
            )
        del base, result
        for trial in range(repeats):
            for mode in np.random.default_rng(2027 + trial).permutation(
                list(operators)
            ):
                sync()
                start = perf_counter()
                result = operators[mode](expression, a, b)
                sync()
                records[mode]["ms"].append(1000 * (perf_counter() - start))
                del result
        for record in records.values():
            record["median_ms"] = median(record["ms"])
    return dict(
        gpu=props["name"].decode(),
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        cuda_driver=cp.cuda.runtime.driverGetVersion(),
        cupy=cp.__version__,
        numpy=np.__version__,
        order=order,
        sample_count=len(rows),
        cpu_significand_bits=int(np.finfo(np.longdouble).nmant) + 1,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--order", type=int, required=True, choices=(4096, 8192)
    )
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    report = json.dumps(
        benchmark(args.order, args.build_dir, args.repeats),
        indent=2,
        allow_nan=False,
    )
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()

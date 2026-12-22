# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Time the complete XPOIS empirical calibration for multiple weights."""

import argparse
import ctypes
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from cuphoton.xpois.correlation import (
    _empirical_correlation_factor,
    empirical_correlation_factor,
    psf_weights,
)

MODES = ("stock", "native", "dynamic", "fixed55", "fp8", "fp4")


def synthetic_inputs(count, side, width, seed):
    """Generate correlated noise and a nested bank of two-component PSFs."""
    rng = np.random.default_rng(seed)
    image = rng.normal(size=(256, 256))
    residual = image + 0.35 * np.roll(image, 1, axis=1)
    variance = np.full_like(residual, 1 + 0.35**2)
    xy = rng.integers(side // 2, len(image) - side // 2, size=(count, 2))
    axis = np.arange(side) - side // 2
    y, x = np.meshgrid(axis, axis, indexing="ij")
    bank = []
    for i in range(width):
        angle = rng.uniform(0, np.pi)
        dx, dy = rng.uniform(-0.5, 0.5, 2)
        u = (x - dx) * np.cos(angle) + (y - dy) * np.sin(angle)
        v = (y - dy) * np.cos(angle) - (x - dx) * np.sin(angle)
        sigma = rng.uniform(1.2, 3)
        w = np.exp(-(u**2 + 1.6 * v**2) / (2 * sigma**2))
        w += 0.08 * np.exp(
            -((u - sigma) ** 2 + (v + sigma) ** 2) / (4 * sigma**2)
        )
        if i % 3 != 0:
            w *= u if i % 3 == 1 else v
        bank.append(w / np.linalg.norm(w))
    return residual, variance, np.stack(bank), xy


def inputs(args):
    max_width = max(args.widths)
    if args.observation:
        with np.load(args.observation, allow_pickle=False) as f:
            residual, variance, xy = (
                f[k] for k in ("residual", "variance", "xy")
            )
            weights = (
                None if args.analytic_control else f["weights"][:max_width]
            )
        if args.positions and args.positions > len(xy):
            raise ValueError(
                "The requested position count exceeds the observation"
            )
        xy = xy[: args.positions]
    else:
        residual, variance, weights, xy = synthetic_inputs(
            args.positions or 4096, args.stamp_size, max_width, args.seed
        )
    if args.analytic_control:
        if args.widths != [3] or args.stamp_size != 15:
            raise ValueError(
                "--analytic-control requires --stamp-size 15 --widths 3"
            )
        weights = np.stack(
            [psf_weights(2.0, 15, derivative=d) for d in (None, "x", "y")]
        )
    expected = (max_width, args.stamp_size, args.stamp_size)
    if weights.shape != expected:
        raise ValueError(
            f"Need weights shaped {expected}, got {weights.shape}"
        )
    if residual.ndim != 2 or variance.shape != residual.shape:
        raise ValueError(
            "residual and variance must be matching two-dimensional images"
        )
    if (
        xy.ndim != 2
        or xy.shape[1] != 2
        or not np.isfinite(xy).all()
        or not 2 <= len(xy) <= 65536
    ):
        raise ValueError("xy must contain 2 to 65536 finite (x, y) positions")
    if (
        not np.isfinite(weights).all()
        or not (np.abs(weights).max(axis=(1, 2)) > 0).all()
    ):
        raise ValueError("Each weighting must be finite and nonzero")
    return tuple(
        np.ascontiguousarray(a, dtype=np.float64)
        for a in (residual, variance, weights, xy)
    )


def cpu_reference(residual, variance, weights, xy):
    """Independently cut each window, project it, and measure both spreads."""
    width, side, _ = weights.shape
    flat = weights.reshape(width, -1)
    center = np.rint(xy).astype(np.int64)
    left, top = (center - side // 2).T
    inside = (
        (left >= 0)
        & (top >= 0)
        & (left + side <= residual.shape[1])
        & (top + side <= residual.shape[0])
    )
    left, top = left[inside], top[inside]
    images = [
        np.lib.stride_tricks.sliding_window_view(a, (side, side))
        for a in (residual, variance)
    ]
    squared = flat**2
    samples = []
    for i in range(0, len(left), 256):
        # Bounded host storage even for many thousands of positions.
        windows, variances = [
            a[top[i : i + 256], left[i : i + 256]].reshape(-1, side**2)
            for a in images
        ]
        keep = (
            np.isfinite(windows).all(axis=1)
            & np.isfinite(variances).all(axis=1)
            & (variances > 0).all(axis=1)
        )
        samples.append(
            (windows[keep] @ flat.T) / np.sqrt(variances[keep] @ squared.T)
        )
    if not samples or sum(len(s) for s in samples) < 2:
        raise ValueError(
            "Calibration requires at least two valid noise windows"
        )
    z = np.concatenate(samples)
    med = np.median(z, axis=0)
    return (
        len(z),
        (1.4826 * np.median(np.abs(z - med), axis=0)) ** 2,
        np.var(z, axis=0, ddof=1),
    )


def bind(library, symbol, args, result=ctypes.c_int):
    fn = getattr(library, symbol)
    fn.argtypes = args
    fn.restype = result
    return fn


def check(status):
    if status:
        raise RuntimeError(f"CUDA contraction returned status {status}")


def contraction(cp, stack, build_dir, width, k, mode):
    p, i = ctypes.c_void_p, ctypes.c_int
    build_dir = build_dir.resolve()
    if mode in ("fp4", "fp8"):
        lib_path = build_dir / str(k) / f"paper-{width}.so"
        lib = ctypes.CDLL(str(lib_path))
        if not bind(lib, "calibration_shape_matches", [i, i], ctypes.c_bool)(
            k, width
        ):
            raise ValueError(
                f"Library shape mismatch for {k} taps and {width} weights"
            )
        dot = bind(lib, "xpois_paper_project", [i, i, p, p, p, p])
    else:
        lib_path = build_dir / "calibration_gemm.so"
        lib = ctypes.CDLL(str(lib_path))
        handle = p()
        create = bind(lib, "calibration_create", [i, ctypes.POINTER(p)])
        check(
            create(
                ("native", "dynamic", "fixed55").index(mode),
                ctypes.byref(handle),
            )
        )
        destroy = bind(lib, "calibration_destroy", [p])
        stack.callback(lambda: check(destroy(handle)))
        dot = bind(
            lib,
            "calibration_product",
            [p, ctypes.c_bool, i, i, i, p, p, p, p],
        )

    def project(expression, a, b):
        if (
            expression != "qyx,nyx->nq"
            or a.ndim not in (2, 3)
            or b.ndim != a.ndim
            or a.shape[0] != width
            or a.size != width * k
            or not 1 <= b.shape[0] <= 65536
            or b.shape[1:] != a.shape[1:]
        ):
            raise ValueError("Unexpected empirical calibration contraction")
        a = cp.ascontiguousarray(a, dtype=cp.float64)
        b = cp.ascontiguousarray(b, dtype=cp.float64)
        n = b.shape[0]
        result = cp.empty((n, width), dtype=cp.float64)
        buffers = (
            a.data.ptr,
            b.data.ptr,
            result.data.ptr,
            cp.cuda.get_current_stream().ptr,
        )
        if mode in ("fp4", "fp8"):
            check(dot(mode == "fp4", n, *buffers))
        else:
            check(dot(handle, mode != "native", width, n, k, *buffers))
        return result

    return project, hashlib.sha256(lib_path.read_bytes()).hexdigest()


def validate(cp, observed, oracle):
    n, robust, plain = oracle
    if observed.positions_used != n:
        raise AssertionError(
            f"Used {observed.positions_used} positions, expected {n}"
        )
    errors = {}
    for label, expected in (("factor", robust), ("plain_ratio", plain)):
        values = cp.asnumpy(getattr(observed, label))
        np.testing.assert_allclose(
            values, expected, rtol=0, atol=1e-10, equal_nan=False
        )
        errors[label] = float(np.abs(values - expected).max())
    return errors


def check_control_environment():
    for name in (
        "XPOIS_PROJECTION_MODE",
        "CUBLAS_EMULATE_DOUBLE_PRECISION",
        "CUBLAS_EMULATION_STRATEGY",
        "CUDA_EMULATION_STRATEGY",
    ):
        if os.environ.get(name):
            raise ValueError(f"Unset {name} when comparing cuBLAS modes")


def benchmark(args):
    import cupy as cp

    check_control_environment()
    host = inputs(args)
    oracle = cpu_reference(*host)
    residual, variance, weights, xy = map(cp.asarray, host)
    device = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    output = dict(
        gpu=device["name"].decode(),
        cupy=cp.__version__,
        numpy=np.__version__,
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
        cuda_driver=cp.cuda.runtime.driverGetVersion(),
        positions=len(xy),
        usable_positions=oracle[0],
        stamp_size=args.stamp_size,
        image_shape=residual.shape,
        image_source="observation" if args.observation else "synthetic",
        weight_source="analytic" if args.analytic_control else "bank",
        seed=args.seed if not args.observation else None,
        rounds=args.repeats,
        widths={},
    )
    if args.observation:
        with args.observation.open("rb") as f:
            output["input_sha256"] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    rng = np.random.default_rng(808)
    sync = cp.cuda.get_current_stream().synchronize
    for width in args.widths:
        with ExitStack() as stack:
            methods, records = {}, {}
            for mode in args.modes:
                records[mode] = {"ms": []}
                bank = weights[:width]
                if mode == "stock":
                    methods[mode] = partial(
                        empirical_correlation_factor,
                        residual,
                        variance,
                        bank,
                        xy,
                    )
                else:
                    op, digest = contraction(
                        cp,
                        stack,
                        args.build_dir,
                        width,
                        args.stamp_size**2,
                        mode,
                    )
                    records[mode]["library_sha256"] = digest
                    methods[mode] = partial(
                        _empirical_correlation_factor,
                        residual,
                        variance,
                        bank,
                        xy,
                        contract=op,
                    )
            expected = oracle[0], oracle[1][:width], oracle[2][:width]
            for mode, run in methods.items():
                sample = run()
                records[mode]["max_abs_error_vs_cpu"] = validate(
                    cp, sample, expected
                )
                records[mode]["factor"] = cp.asnumpy(sample.factor).tolist()
                records[mode]["plain_ratio"] = cp.asnumpy(
                    sample.plain_ratio
                ).tolist()
            for _ in range(args.repeats):
                for mode in rng.permutation(args.modes):
                    sync()
                    cp.cuda.nvtx.RangePush(f"calibration/{width}/{mode}")
                    try:
                        start = perf_counter()
                        sample = methods[mode]()
                        sync()
                        records[mode]["ms"].append(
                            1000 * (perf_counter() - start)
                        )
                    finally:
                        cp.cuda.nvtx.RangePop()
            for record in records.values():
                record["median_ms"] = median(record["ms"])
            output["widths"][width] = records
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build-dir", type=Path, default=Path("build"))
    p.add_argument(
        "--observation",
        type=Path,
        help="NPZ containing residual, variance, xy, weights",
    )
    p.add_argument(
        "--analytic-control",
        action="store_true",
        help="Use the three analytic 15x15 PSF flux and derivative weights",
    )
    p.add_argument(
        "--positions",
        type=int,
        help="Use the first N supplied positions (synthetic default: 4096)",
    )
    p.add_argument("--stamp-size", type=int, default=63)
    p.add_argument(
        "--widths", type=int, nargs="+", default=[32, 64, 128, 256, 512]
    )
    p.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (
        args.repeats < 1
        or args.stamp_size not in range(1, 64, 2)
        or any(w not in range(1, 1025) for w in args.widths)
    ):
        p.error(
            "Use positive repeats, odd stamp sides 1..63 and widths 1..1024"
        )
    if args.positions is not None and not 2 <= args.positions <= 65536:
        p.error("positions must be between 2 and 65536")
    if len(set(args.modes)) != len(args.modes) or len(
        set(args.widths)
    ) != len(args.widths):
        p.error("each mode and width must occur once")
    result = json.dumps(benchmark(args), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(result)
    else:
        sys.stdout.write(result)


if __name__ == "__main__":
    main()

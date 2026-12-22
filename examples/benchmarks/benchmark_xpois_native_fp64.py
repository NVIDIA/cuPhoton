# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Benchmark native FP64 constant-kernel image subtraction on synthetic data.

Every timed solve starts with host inputs and ends with complete host results.
See xpois_ozaki/CONSTANT.md for the science gates and a cold workspace recipe.
"""

import argparse
import json
import os
import platform
import sqlite3
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter

import numpy as np
import scipy
from xpois_native_fp64_fixture import (
    KERNEL_SHAPE,
    input_digests,
    make_scene,
    qr_controls,
    result_digest,
    validate,
)

from cuphoton import __version__, xpois


@contextmanager
def mark(cp, name):
    cp.cuda.nvtx.RangePush(name)
    try:
        yield
    finally:
        cp.cuda.nvtx.RangePop()


def milliseconds(start):
    return (perf_counter() - start) * 1000


def solve(scene, frame, args, reference, backend="native"):
    return xpois.solve_constant_kernel(
        reference,
        frame.target,
        scene.components,
        variance=frame.variance,
        fit_mask=frame.mask,
        kernel_shape=KERNEL_SHAPE,
        backend=backend,
        projection=getattr(args, "projection", "dense"),
        tile_width=getattr(args, "tile_width", 128),
    )


def prepare(cp, scene, args):
    start = perf_counter()
    with mark(cp, "xpois_prepare"):
        ref = xpois.prepare_constant_kernel_reference(
            scene.reference,
            scene.components,
            kernel_shape=KERNEL_SHAPE,
            projection=args.projection,
            tile_width=args.tile_width,
        )
        cp.cuda.runtime.deviceSynchronize()
    return ref, milliseconds(start)


def single(cp, scene, args):
    ref = scene.reference
    prep_ms = None
    if args.prepared:
        ref, prep_ms = prepare(cp, scene, args)
    samples = []
    for i in range(args.warmups + args.repeats):
        with mark(cp, "xpois_fit"):
            start = perf_counter()
            fit = solve(scene, scene.exposures[0], args, ref)
            cp.cuda.runtime.deviceSynchronize()
            elapsed = milliseconds(start)
        if i >= args.warmups:
            samples.append(elapsed)
        if i + 1 < args.warmups + args.repeats:
            del fit
    record = dict(
        prepare_ms=prep_ms,
        prepared_reference_bytes=ref.nbytes if args.prepared else 0,
        solve_ms=samples,
        median_solve_ms=median(samples),
    )
    return record, [(0, fit)], None


def threaded_runner(cp, scene, args, ref, frames, stack):
    """Assign exposures round-robin to persistent nonblocking streams."""
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=args.depth))
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(args.depth)]
    device = cp.cuda.runtime.getDevice()

    def run():
        gate = Barrier(args.depth)
        ready = [Future() for _ in frames]

        def partition(slot):
            indices = range(slot, len(frames), args.depth)
            try:
                with cp.cuda.Device(device), streams[slot]:
                    gate.wait(timeout=90)
                    for i in indices:
                        start = perf_counter()
                        fit = solve(scene, frames[i], args, ref)
                        streams[slot].synchronize()
                        ready[i].set_result((fit, start, milliseconds(start)))
            except Exception as exc:
                for i in indices:
                    if not ready[i].done():
                        ready[i].set_exception(exc)
                raise

        jobs = [pool.submit(partition, slot) for slot in range(args.depth)]
        results, service, delivery = [], [], []
        for future in ready:
            fit, start, latency = future.result()
            results.append(fit)
            service.append(latency)
            delivery.append(milliseconds(start))
        for job in jobs:
            job.result()
        return results, service, delivery

    return run


def batch(cp, scene, args):
    """Return ordered host outputs and retain the last cohort."""
    frames = [
        scene.exposures[i % len(scene.exposures)]
        for i in range(args.exposures)
    ]
    init = perf_counter()
    prep_ms = None
    ref = scene.reference
    if args.prepared:
        ref, prep_ms = prepare(cp, scene, args)
    with ExitStack() as stack:
        if args.scheduler == "pipeline":
            pipe = stack.enter_context(
                xpois.ConstantKernelPipeline(
                    scene.reference,
                    scene.components,
                    depth=args.depth,
                    prepared=ref if args.prepared else None,
                    projection=args.projection,
                    tile_width=args.tile_width,
                    kernel_shape=KERNEL_SHAPE,
                )
            )
            inputs = [(f.target, f.variance, f.mask) for f in frames]

            def run():
                out = list(pipe.solve(inputs))
                if [item.index for item in out] != list(range(len(inputs))):
                    raise RuntimeError(
                        "pipeline returned missing or unordered fits"
                    )
                return (
                    [v.result for v in out],
                    [v.latency_ms for v in out],
                    [v.delivery_latency_ms for v in out],
                )
        elif args.scheduler == "threaded":
            run = threaded_runner(cp, scene, args, ref, frames, stack)
        else:

            def run():
                results, times = [], []
                for f in frames:
                    tick = perf_counter()
                    results.append(solve(scene, f, args, ref))
                    cp.cuda.runtime.deviceSynchronize()
                    times.append(milliseconds(tick))
                return results, times, times

        cp.cuda.runtime.deviceSynchronize()
        init_ms = milliseconds(init)
        samples = []
        for i in range(args.warmups + args.repeats):
            with mark(cp, "xpois_batch"):
                start = perf_counter()
                results, service, delivery = run()
                cp.cuda.runtime.deviceSynchronize()
                elapsed = milliseconds(start)
            if i >= args.warmups:
                samples.append(
                    dict(
                        batch_ms=elapsed,
                        fits_per_s=len(frames) * 1000 / elapsed,
                        service_ms=service,
                        delivery_ms=delivery,
                    )
                )
            if i + 1 < args.warmups + args.repeats:
                del results
    record = dict(
        initialization_including_preparation_ms=init_ms,
        prepare_ms=prep_ms,
        prepared_reference_bytes=ref.nbytes if args.prepared else 0,
        samples=samples,
        median_fits_per_s=median(r["fits_per_s"] for r in samples),
        median_service_ms=median(t for r in samples for t in r["service_ms"]),
        median_delivery_ms=median(
            t for r in samples for t in r["delivery_ms"]
        ),
    )
    retained = [
        (i % len(scene.exposures), fit) for i, fit in enumerate(results)
    ]
    return record, retained, ref


def crossover(cp, scene, args):
    """Include one fresh preparation per paired reuse trial."""
    counts = sorted(set(args.counts))
    rows = []
    retained = []
    last_count = max(counts)
    keep_from = last_count - len(scene.exposures)
    for rep in range(args.warmups + args.repeats):
        for reuse in (False, True) if rep % 2 == 0 else (True, False):
            cp.cuda.runtime.deviceSynchronize()
            start = perf_counter()
            ref, prep_ms = (
                prepare(cp, scene, args) if reuse else (scene.reference, 0.0)
            )
            cumulative = {}
            for i in range(last_count):
                idx = i % len(scene.exposures)
                fit = solve(scene, scene.exposures[idx], args, ref)
                cp.cuda.runtime.deviceSynchronize()
                if i + 1 in counts:
                    cumulative[i + 1] = milliseconds(start)
                if rep + 1 == args.warmups + args.repeats and i >= keep_from:
                    retained.append((idx, fit, reuse))
                del fit
            if rep >= args.warmups:
                rows.append(
                    dict(
                        repetition=rep - args.warmups,
                        prepared=reuse,
                        prepare_ms=prep_ms,
                        cumulative_ms=cumulative,
                    )
                )
            del ref
    diffs = {
        n: median(r["cumulative_ms"][n] for r in rows if not r["prepared"])
        - median(r["cumulative_ms"][n] for r in rows if r["prepared"])
        for n in counts
    }
    first = next(
        (n for n in counts if all(diffs[m] > 0 for m in counts if m >= n)),
        None,
    )
    return (
        dict(
            paired_trials=rows,
            median_fresh_minus_reuse_ms=diffs,
            first_sustained_faster_measured_count=first,
        ),
        retained,
        None,
    )


def workspace(path):
    """Measure device allocation events inside one cold range."""
    with sqlite3.connect(
        path.resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        tables = {r[0] for r in db.execute("select name from sqlite_master")}
        if "CUDA_GPU_MEMORY_USAGE_EVENTS" not in tables:
            raise ValueError("profile with --cuda-memory-usage=true")
        ranges = db.execute("""
            SELECT start, end, globalTid FROM NVTX_EVENTS
            WHERE end IS NOT NULL AND COALESCE(text,
                (SELECT value FROM StringIds WHERE id=textId))
                = 'xpois_workload'
        """).fetchall()
        if len(ranges) != 1:
            raise ValueError("expected one xpois_workload NVTX range")
        start, end, tid = ranges[0]
        net = peak = count = 0
        for size, kind, op in db.execute(
            """
            SELECT bytes, k.label, o.label FROM CUDA_GPU_MEMORY_USAGE_EVENTS m
            JOIN ENUM_CUDA_MEM_KIND k ON k.id=m.memKind
            JOIN ENUM_CUDA_DEV_MEM_EVENT_OPER o ON o.id=m.memoryOperationType
            WHERE globalPid=? AND start BETWEEN ? AND ?
            ORDER BY start, m.rowid
        """,
            (tid & ~0xFFFFFF, start, end),
        ):
            if kind.lower() not in {
                "device",
                "array",
                "managed",
                "device static",
                "managed static",
            }:
                continue
            if op not in ("Allocation", "Deallocation"):
                raise ValueError(f"unexpected device memory event {op}")
            net += size if op == "Allocation" else -size
            peak = max(peak, net)
            count += 1
        if not count:
            raise ValueError("no device memory events in measured range")
        return dict(
            range_ms=(end - start) / 1e6,
            allocation_events=count,
            peak_incremental_device_allocation_bytes=peak,
            net_incremental_device_allocation_bytes=net,
        )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name, help_text in [
        (
            "oracle",
            "CPU host solve and independent weighted QR science checks",
        ),
        ("single", "measure complete host-to-host latency for one exposure"),
        ("batch", "measure ordered exposures sharing one reference"),
        ("crossover", "measure fresh versus prepared cumulative solve times"),
        ("workspace", "reduce a cold Nsight Systems SQLite capture"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument(
            "--output", type=Path, help="write JSON (default: stdout)"
        )
        if name == "workspace":
            p.add_argument("--trace", type=Path, required=True)
            continue
        p.add_argument(
            "--fixture",
            choices=("nominal", "stress", "stamps"),
            default="nominal",
        )
        p.add_argument("--size", type=int, default=512)
        if name == "oracle":
            continue
        p.add_argument(
            "--projection", choices=("dense", "separable"), default="dense"
        )
        p.add_argument(
            "--tile-width", type=int, choices=(32, 64, 128, 256), default=128
        )
        p.add_argument("--warmups", type=int, default=2)
        p.add_argument("--repeats", type=int, default=7)
        if name == "single":
            p.add_argument(
                "--paper-projection",
                choices=("fp4", "fp8", "fp4-gather", "fp8-gather"),
                help="use the preloaded experimental projection matching "
                "XPOIS_PROJECTION_MODE in a fresh dense solve",
            )
        if name == "crossover":
            p.add_argument(
                "--counts",
                type=int,
                nargs="+",
                default=[1, 2, 3, 4, 6, 8, 12, 16],
            )
        else:
            p.add_argument(
                "--prepared",
                action="store_true",
                help="prepare once before timed samples",
            )
        if name == "batch":
            p.add_argument(
                "--scheduler",
                choices=("serial", "threaded", "pipeline"),
                default="pipeline",
            )
            p.add_argument("--depth", type=int, choices=(1, 2, 4), default=1)
            p.add_argument("--exposures", type=int, default=12)
    a = parser.parse_args()
    if a.mode != "workspace" and (
        a.size < 32 or (a.fixture == "stress" and a.size < 121)
    ):
        parser.error(
            "size must be at least 32 (121 for the bright stress pixel)"
        )
    if (
        a.mode not in ("workspace", "oracle")
        and a.size**2 > np.iinfo("i").max
    ):
        parser.error(
            "image has more pixels than the native 32-bit index limit"
        )
    if getattr(a, "paper_projection", None) and (
        a.projection != "dense" or a.prepared
    ):
        parser.error("--paper-projection needs fresh dense projection")
    if a.mode == "batch" and (
        a.exposures < a.depth or (a.scheduler == "serial" and a.depth != 1)
    ):
        parser.error(
            "batch requires exposures >= depth and serial requires depth 1"
        )
    if a.mode == "crossover" and min(a.counts) < 1:
        parser.error("crossover counts must be positive")
    if getattr(a, "repeats", 1) < 1 or getattr(a, "warmups", 0) < 0:
        parser.error("repeats must be positive and warmups nonnegative")
    return a


def paper_counts():
    import ctypes

    count = ctypes.c_ulonglong
    try:
        getter = ctypes.CDLL(None).xpois_projection_counts
    except AttributeError as exc:
        raise ValueError(
            "preload paper_projection.so from this checkout"
        ) from exc
    getter.argtypes = [ctypes.POINTER(count), ctypes.POINTER(count)]
    getter.restype = None
    calls, rows = count(), count()
    getter(ctypes.byref(calls), ctypes.byref(rows))
    return calls.value, rows.value


def run(args):
    if args.mode == "workspace":
        return workspace(args.trace)
    n = (
        min(4, args.exposures)
        if args.mode == "batch"
        else min(4, max(args.counts))
        if args.mode == "crossover"
        else 1
    )
    scene = make_scene(args.fixture, args.size, n)
    record = dict(
        parameters={k: v for k, v in vars(args).items() if k != "output"},
        numpy=np.__version__,
        scipy=scipy.__version__,
        cuphoton=__version__,
        machine=platform.machine(),
        input_sha256=input_digests(scene),
    )
    if args.mode == "oracle":
        fit = solve(
            scene, scene.exposures[0], args, scene.reference, backend="cpu"
        )
        science = validate(scene, 0, fit, qr_controls(scene)[0], "cpu")
        return {**record, "science": [science], "passed": science["passed"]}
    import cupy as cp

    from cuphoton.core._native_imaging import extension

    paper = getattr(args, "paper_projection", None)
    mode = os.getenv("XPOIS_PROJECTION_MODE")
    if paper:
        if mode != paper:
            raise ValueError(f"set XPOIS_PROJECTION_MODE={paper}")
    elif mode:
        raise ValueError(
            "unset XPOIS_PROJECTION_MODE for a native FP64 control"
        )
    for var in (
        "CUBLAS_EMULATE_DOUBLE_PRECISION",
        "CUDA_EMULATION_STRATEGY",
        "CUBLAS_EMULATION_STRATEGY",
    ):
        if os.getenv(var):
            raise ValueError(f"unset {var} for a native FP64 control")
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    with Path(extension().__file__).open("rb") as stream:
        binary_sha = file_digest(stream, "sha256").hexdigest()
    record.update(
        gpu=name.decode() if isinstance(name, bytes) else name,
        gpu_pci=cp.cuda.Device().pci_bus_id,
        cupy=cp.__version__,
        native_binary_sha256=binary_sha,
        cuda_driver=cp.cuda.runtime.driverGetVersion(),
        cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
    )
    cp.cuda.runtime.deviceSynchronize()
    measure = {"single": single, "batch": batch, "crossover": crossover}
    if paper:
        calls_before, rows_before = paper_counts()
    try:
        with mark(cp, "xpois_workload"):
            timing, results, ref = measure[args.mode](cp, scene, args)
            cp.cuda.runtime.deviceSynchronize()
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        errors = []
        while exc is not None:
            errors.append({"type": type(exc).__name__, "message": str(exc)})
            exc = exc.__cause__
        return {**record, "passed": False, "solver_errors": errors}
    checks = []
    if paper:
        calls, rows = paper_counts()
        calls -= calls_before
        rows -= rows_before
        expected_rows = results[0][1].fit_pixel_count * (
            args.warmups + args.repeats
        )
        ok = calls > 0 and rows == expected_rows
        record["paper_dispatch"] = dict(
            calls=calls, rows=rows, expected_rows=expected_rows, passed=ok
        )
        checks.append(ok)
    controls = qr_controls(scene)
    if args.mode == "batch":
        fingerprints = [
            result_digest(solve(scene, f, args, ref)) for f in scene.exposures
        ]
        batch_hashes = [result_digest(fit) for _, fit in results]
        checks = [
            digest == fingerprints[index]
            for digest, (index, _) in zip(batch_hashes, results, strict=True)
        ]
        record.update(
            serial_exposure_sha256=fingerprints,
            batch_result_sha256=batch_hashes,
            exact_serial_result_parity=checks,
        )
        results = results[:n]
    if args.mode == "crossover":
        science = []
        for i, fit, reuse in results:
            check = validate(scene, i, fit, controls[i], "native")
            check["prepared"] = reuse
            science.append(check)
    else:
        science = [
            validate(scene, i, fit, controls[i], "native")
            for i, fit in results
        ]
    record.update(
        timing=timing,
        science=science,
        passed=all(checks) and all(s["passed"] for s in science),
    )
    return record


def main():
    args = parse_args()
    result = run(args)
    # Failed science checks can contain NaN or infinity. Preserve those
    # diagnostics as strings so the receipt remains valid standard JSON.
    result = json.loads(json.dumps(result), parse_constant=str)
    data = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data)
    else:
        sys.stdout.write(data)
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    sys.exit(main())

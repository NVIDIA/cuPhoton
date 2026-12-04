# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
"""Time an HDF5 detector cohort through delivery of the published files."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


@contextmanager
def tile_delivery(detector, result):
    original = detector._fit_detector_tiles

    @contextmanager
    def observe(*, tiles, **options):
        admitted = {}

        def track_inputs():
            for tile in tiles:
                admitted[tile.bounds] = perf_counter()
                yield tile

        with original(tiles=track_inputs(), **options) as fitted:

            def track_outputs():
                for tile in fitted:
                    result.append(
                        dict(
                            bounds=tile.bounds,
                            active_rows=int(
                                np.count_nonzero(
                                    ~np.asarray(tile.skip_rows, dtype=bool)
                                )
                            ),
                            prepared_to_ordered_delivery_ms=1000
                            * (perf_counter() - admitted.pop(tile.bounds)),
                            batched=bool(tile.batched),
                        )
                    )
                    yield tile

            yield track_outputs()

    detector._fit_detector_tiles = observe
    try:
        yield
    finally:
        detector._fit_detector_tiles = original


def main():
    with ExitStack() as stack:
        run(stack)


def run(stack):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--on", required=True)
    parser.add_argument("--off", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalization", type=Path, required=True)
    parser.add_argument("--zero-offset-index", type=int)
    parser.add_argument(
        "--phase",
        choices=("normalize", "time", "cold", "science"),
        default="time",
    )
    parser.add_argument(
        "--solver",
        choices=("existing", "serial-lstsq", "grouped-pinv"),
        default="existing",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--qr-pilot",
        choices=("native", "rank-guard"),
        help="Try batched Householder QR and small SVD for grouped P2 fits.",
    )
    parser.add_argument(
        "--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H")
    )
    parser.add_argument("--tile", type=int, nargs=2, default=(16, 16))
    parser.add_argument(
        "--exclude-y", type=int, nargs=2, action="append", default=[]
    )
    parser.add_argument(
        "--warmup-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H")
    )
    args = parser.parse_args()
    if args.qr_pilot and (
        args.solver != "grouped-pinv" or args.phase == "normalize"
    ):
        parser.error(
            "--qr-pilot requires --solver grouped-pinv in a fit phase"
        )
    source = args.source.resolve()
    sys.path.insert(0, str(source / "src"))
    from cuphoton.xray import detector_artifacts as detector
    from cuphoton.xray import linear_prediction
    from cuphoton.xray.detector_mask import AxisRange

    modules = (detector, linear_prediction)
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(source):
            parser.error(f"imported {module.__file__} outside {source}")
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = {
        "parameters": {
            key: str(v) if isinstance(v, Path) else v
            for key, v in vars(args).items()
        },
        "source_files": {
            m.__name__: digest(Path(m.__file__)) for m in modules
        },
        "harness_sha256": digest(Path(__file__)),
        "host": platform.node(),
        "python": sys.version,
        "numpy": np.__version__,
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "complete": False,
    }
    if (source / ".git").exists():
        receipt["source_head"] = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
        ).strip()
    receipt_path = args.output / "receipt.json"

    def save():
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")

    save()
    options = dict(
        h5dir=args.data,
        fon=args.on,
        foff=args.off,
        zero_offset_index=args.zero_offset_index,
    )
    if args.phase == "normalize":
        start = perf_counter()
        detector.write_detector_artifact_normalization(
            **options, output_dir=args.normalization
        )
        receipt["normalization_s"] = perf_counter() - start
    else:
        import cupy as cp
        import h5py

        if not args.roi:
            parser.error("--roi is required for a fit")
        options.update(
            normalization_cache=args.normalization,
            tile_shape=tuple(args.tile),
            exclude_y=tuple(AxisRange(*bounds) for bounds in args.exclude_y),
            artifact_layout="tile-rows",
            fit_threads=args.threads,
        )
        if args.solver != "existing":
            options["p2_solver"] = args.solver
        device = cp.cuda.Device()
        device.use()
        pilot = None
        if args.qr_pilot:
            from xray_p2_batched_qr import BatchedQR

            reference = linear_prediction._grouped_p2_lstsq
            pilot = BatchedQR(cp, reference, args.qr_pilot == "rank-guard")
            linear_prediction._grouped_p2_lstsq = pilot
            stack.callback(
                setattr, linear_prediction, "_grouped_p2_lstsq", reference
            )
            receipt["qr_pilot_sha256"] = digest(
                Path(__file__).with_name("xray_p2_batched_qr.py")
            )

            def save_dispatches():
                receipt["qr_pilot_dispatch"] = pilot.receipt()
                save()

            stack.callback(save_dispatches)
        prop = cp.cuda.runtime.getDeviceProperties(device.id)
        receipt.update(
            device=prop["name"].decode(),
            compute_capability=f"{prop['major']}.{prop['minor']}",
            cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),
            cuda_driver=cp.cuda.runtime.driverGetVersion(),
            cupy=cp.__version__,
            h5py=h5py.__version__,
        )

        def build(roi, directory):
            return detector.build_detector_artifacts_cupy(
                **options,
                roi_lower=tuple(roi[:2]),
                roi_dim=tuple(roi[2:]),
                output_dir=args.output / directory,
            )

        if args.warmup_roi and args.phase == "time":
            build(args.warmup_roi, "warmup")
            if pilot is not None:
                pilot.groups.clear()
        if args.phase == "science":
            from xray_p2_science import record_science

            receipt["science_driver_sha256"] = digest(
                Path(__file__).with_name("xray_p2_science.py")
            )
            record_science(detector, linear_prediction, cp, args.output)
        deliveries = []
        cp.cuda.runtime.deviceSynchronize()
        with tile_delivery(detector, deliveries):
            cp.cuda.nvtx.RangePush("xray_whole_cohort")
            try:
                start = perf_counter()
                result = build(args.roi, "artifacts")
                cp.cuda.runtime.deviceSynchronize()
                elapsed = perf_counter() - start
            finally:
                cp.cuda.nvtx.RangePop()
        published = args.output / "artifacts"
        manifest = json.loads((published / "manifest.json").read_text())
        stats = {
            key: manifest.get(key)
            for key in (
                "raw_fits",
                "failures",
                "skipped_fits",
                "filtered_fits",
                "processed_tiles",
                "batched_tiles",
                "fit_threads",
                "zero_offset_index",
                "roots_backend",
            )
        }
        stats["p2_solver"] = manifest.get("p2_solver", "serial-lstsq")
        receipt.update(
            elapsed_s=elapsed,
            internal_s=result.elapsed_s,
            stats=stats,
            traces_per_s=result.raw_fits / elapsed,
            amortized_ms_per_trace=elapsed * 1000 / result.raw_fits
            if result.raw_fits
            else None,
            prepared_tile_delivery=deliveries,
            published_sha256={
                p.name: digest(p) for p in sorted(published.glob("*.npy"))
            },
        )
        if args.phase == "science":
            detector._finish_benchmark_science()
    receipt["normalization_sha256"] = {
        p.name: digest(p)
        for p in sorted(args.normalization.iterdir())
        if p.is_file()
    }
    receipt["complete"] = True
    save()
    print(
        json.dumps(
            {
                k: receipt[k]
                for k in ("complete", "elapsed_s", "traces_per_s")
                if k in receipt
            }
        )
    )


if __name__ == "__main__":
    main()

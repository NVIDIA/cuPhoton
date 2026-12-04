# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0
"""Capture numerical intermediates in a separate detector science run."""

import json
from dataclasses import fields
from threading import local

import numpy as np


def record_science(detector, prediction, cp, output):
    """Observe tile workers while preserving their independent row order."""
    folder = output / "science"
    folder.mkdir()
    state = local()
    tile_fit = detector._fit_detector_tile
    p1_fit = detector._linear_prediction_p1_impl
    select = detector.linear_prediction_mode_batch_from_roots_cupy
    p2_fit = detector.linear_prediction_variable_artifacts_cupy_batched
    fit_row = detector._fit_detector_row
    grouped = prediction._variable_p2_coefficients_cupy_batched_pinv
    lstsq = prediction._p2_lstsq
    tiles = []

    def observe_tile(*args, **kwargs):
        tile = kwargs["tile"]
        state.data = {
            "bounds": np.asarray(tile.bounds),
            "skip_rows": np.asarray(tile.skip_rows, dtype=bool),
            "time": cp.asnumpy(tile.time_gpu),
            "traces": cp.asnumpy(tile.traces_gpu.T),
        }
        state.p1_count = 0
        state.serial_p2_count = 0
        state.row_retries = 0
        state.root_backends = []
        state.grouped_shapes = []
        result = tile_fit(*args, **kwargs)
        # A one-thread detector can return a lazy row generator. Materialize
        # it only in this independent capture to include scalar retries.
        from dataclasses import replace

        result = replace(result, rows=tuple(result.rows))
        stem = "tile-" + "-".join(str(value) for value in tile.bounds)
        np.savez_compressed(folder / f"{stem}.npz", **state.data)
        tiles.append(
            dict(
                file=f"{stem}.npz",
                bounds=list(tile.bounds),
                active=int(np.count_nonzero(~state.data["skip_rows"])),
                p1_rows=state.p1_count,
                root_backends=state.root_backends,
                grouped_shapes=state.grouped_shapes,
                serial_p2_calls=state.serial_p2_count,
                scalar_row_retries=state.row_retries,
            )
        )
        return result

    def observe_p1(*args, **kwargs):
        index = state.p1_count
        state.p1_count += 1
        result = p1_fit(*args, **kwargs)
        prefix = f"p1_{index:04d}_"
        for name in (
            "eigenvalues",
            "singular_values",
            "coefficients",
            "selected_model_order",
        ):
            state.data[prefix + name] = cp.asnumpy(getattr(result, name))
        stats = result.roots_stats
        state.root_backends.append(stats.backend if stats else None)
        return result

    def observe_modes(*args, **kwargs):
        result = select(*args, **kwargs)
        for field in fields(result):
            state.data["modes_" + field.name] = cp.asnumpy(
                getattr(result, field.name)
            )
        return result

    def observe_p2(*args, **kwargs):
        filtered, result = p2_fit(*args, **kwargs)
        state.data["p2_input"] = cp.asnumpy(filtered)
        for field in fields(result):
            state.data["p2_" + field.name] = cp.asnumpy(
                getattr(result, field.name)
            )
        return filtered, result

    def observe_group(time, traces, decay, *args, **kwargs):
        state.grouped_shapes.append(
            [
                int(traces.shape[0]),
                int(time.size),
                2 * int(decay.shape[1]) + 1,
            ]
        )
        return grouped(time, traces, decay, *args, **kwargs)

    def observe_lstsq(*args, **kwargs):
        state.serial_p2_count += 1
        return lstsq(*args, **kwargs)

    def observe_row(*args, **kwargs):
        state.row_retries += 1
        return fit_row(*args, **kwargs)

    detector._fit_detector_tile = observe_tile
    detector._linear_prediction_p1_impl = observe_p1
    detector.linear_prediction_mode_batch_from_roots_cupy = observe_modes
    detector.linear_prediction_variable_artifacts_cupy_batched = observe_p2
    detector._fit_detector_row = observe_row
    prediction._variable_p2_coefficients_cupy_batched_pinv = observe_group
    prediction._p2_lstsq = observe_lstsq

    def finish():
        (folder / "tiles.json").write_text(
            json.dumps(sorted(tiles, key=lambda t: t["bounds"]), indent=2)
            + "\n"
        )
        detector._fit_detector_tile = tile_fit
        detector._linear_prediction_p1_impl = p1_fit
        detector.linear_prediction_mode_batch_from_roots_cupy = select
        detector.linear_prediction_variable_artifacts_cupy_batched = p2_fit
        detector._fit_detector_row = fit_row
        prediction._variable_p2_coefficients_cupy_batched_pinv = grouped
        prediction._p2_lstsq = lstsq

    detector._finish_benchmark_science = finish

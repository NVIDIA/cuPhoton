# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Exercise the dithered example's template reuse and epoch ordering."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples/dithered-lightcurve/lightcurve.py"
)


def test_reuse_requires_exact_detector_position_and_stamp_origin():
    example = runpy.run_path(str(EXAMPLE))
    near = np.nextafter(20.25, np.inf)
    centers = np.array(
        [
            [20.25, 10.5],
            [21.25, 10.5],
            [20.25, 10.5],
            [near, 10.5],
            [20.25, 10.5],
        ]
    )
    origins = np.array([[17, 8], [18, 8], [16, 8], [17, 8], [17, 8]])
    calls = []

    def profile(x, y, cx, cy):
        # Equal subpixel phases can have different field-dependent widths.
        return np.exp(-((x - cx) ** 2 / (cx / 20) + (y - cy) ** 2) / 2)

    def evaluate(x, y, flux, cx, cy):
        calls.append((cx, cy, x[0, 0], y[0, 0]))
        return flux * profile(x, y, cx, cy)

    grid = SimpleNamespace(evaluate=evaluate)
    shape = (6, 8)
    sample = example["detector_psfs"](grid, centers, origins, shape)
    stamps = sample([0, 0])
    geometries = set(map(tuple, np.column_stack([centers, origins])))
    assert len(calls) == len(geometries) == 4
    assert set(calls) == geometries

    y, x = np.indices(shape)
    independent = np.stack(
        [
            profile(x + ox, y + oy, cx, cy)
            for (cx, cy), (ox, oy) in zip(centers, origins, strict=True)
        ]
    )
    np.testing.assert_array_equal(stamps, independent)
    truth = np.array([12.0, -4.0, 3.0, 17.0, -6.0])
    images = truth[:, None, None] * independent
    variance = np.broadcast_to(1.0 + y, images.shape)
    mask = np.ones_like(images, dtype=bool)
    mask[3, 2, 4] = False
    images[~mask] = np.nan
    offset, flux, error, valid = example["measure_light_curve"](
        images, variance, mask, centers, origins, grid, device="cpu"
    )
    assert valid.all()
    np.testing.assert_allclose(offset, [0, 0], atol=1e-10)
    np.testing.assert_allclose(flux, truth, rtol=1e-12)
    information = np.where(mask, independent**2 / variance, 0).sum(
        axis=(1, 2)
    )
    np.testing.assert_allclose(error, 1 / np.sqrt(information), rtol=1e-12)

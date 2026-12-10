# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Recover a known variable source from synthetic dithered images."""

import argparse
from pathlib import Path

import numpy as np
from astropy.nddata import NDData
from lightcurve import measure_light_curve
from photutils.psf import GriddedPSFModel
from scipy.special import ndtr

# PSF widths in detector pixels at the four field-grid corners, in (x, y).
NODES = np.array([[0.0, 0.0], [64.0, 0.0], [0.0, 64.0], [64.0, 64.0]])
WIDTHS = [(0.8, 0.9), (0.9, 0.9), (0.9, 1.1), (1.0, 1.15)]


def pixel_psf(x, y, sx, sy):
    """Unit-flux elliptical Gaussian integrated over a detector pixel."""
    return (ndtr((x + 0.5) / sx) - ndtr((x - 0.5) / sx)) * (
        ndtr((y + 0.5) / sy) - ndtr((y - 0.5) / sy)
    )


def make_grid():
    oversampling = 8
    axis = np.arange(-64, 65) / oversampling
    x, y = np.meshgrid(axis, axis)
    samples = [pixel_psf(x, y, sx, sy) for sx, sy in WIDTHS]
    return GriddedPSFModel(
        NDData(
            np.array(samples),
            meta={
                "grid_xypos": NODES,
                "oversampling": oversampling,
            },
        )
    )


def render(x, y, center):
    """Render the field-dependent PSF directly from its analytic profile."""
    cx, cy = center
    fx, fy = center / 64.0
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    return sum(
        weight * pixel_psf(x - cx, y - cy, *width)
        for weight, width in zip(weights, WIDTHS, strict=True)
    )


def make_sequence():
    rng = np.random.default_rng(1209)
    n, size = 64, 13
    exposure_s = 145.92
    minute = np.arange(n) * 15.0
    u = np.hypot(0.14, (minute - minute[n // 2]) / 300.0)
    truth = 48.0 * ((u * u + 2) / (u * np.sqrt(u * u + 4)) - 1)
    dither = np.tile(rng.uniform(-1.4, 1.4, (16, 2)), (n // 16, 1))
    approximate = np.array([32.0, 32.0]) + dither
    true_centers = np.array([32.24, 31.68]) + dither
    origins = np.rint(approximate).astype(int) - size // 2
    difference, variance = np.empty((2, n, size, size))
    y, x = np.indices((size, size))

    for i, ((ox, oy), center) in enumerate(
        zip(origins, true_centers, strict=True)
    ):
        target = render(x + ox, y + oy, center)
        neighbor = render(x + ox, y + oy, center + [2.6, -1.4])
        reference = 100.0 + 48.0 * target + 160.0 * neighbor
        science = reference + truth[i] * target
        difference[i] = (
            rng.poisson(science * exposure_s)
            - rng.poisson(reference * exposure_s)
        ) / exposure_s
        variance[i] = (science + reference) / exposure_s
    # Exclude one detector column wherever it appears in the dithered stamps.
    good = np.broadcast_to(
        x + origins[:, 0, None, None] != 35, difference.shape
    )
    return minute, truth, difference, variance, good, approximate, origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--output", type=Path, default=Path("light-curve.csv")
    )
    args = parser.parse_args()
    time, truth, images, variance, mask, centers, origins = make_sequence()
    offset, flux, error, valid = measure_light_curve(
        images,
        variance,
        mask,
        centers,
        origins,
        make_grid(),
        device=args.device,
    )
    np.savetxt(
        args.output,
        np.column_stack(
            [
                time,
                truth,
                flux,
                error,
                valid.astype(int),
            ]
        ),
        fmt=["%.0f", "%.8f", "%.8f", "%.8f", "%d"],
        delimiter=",",
        comments="",
        header=(
            "minutes,injected_excess_e_s,measured_excess_e_s,"
            "conditional_error_e_s,valid"
        ),
    )
    peak = np.argmax(truth)
    print(
        f"Peak at {time[peak]:g} min: {flux[peak]:.3f} electron/s "
        f"(injected {truth[peak]:.3f})."
    )
    print(f"Fitted detector offset {offset} pixels (injected [0.24, -0.32]).")
    if not np.all(valid):
        raise RuntimeError("A generated epoch had no valid fit")
    if np.linalg.norm(offset - [0.24, -0.32]) > 0.15:
        raise RuntimeError("Fitted centroid missed the generated source")
    if abs(flux[peak] - truth[peak]) > 5 * error[peak]:
        raise RuntimeError(
            "Peak flux missed truth by more than five conditional errors"
        )
    print(f"Saved {len(time)} epochs to {args.output}")


if __name__ == "__main__":
    main()

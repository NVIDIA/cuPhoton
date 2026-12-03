# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Build a 63 × 63 empirical PSF bank for the XPOIS uncertainty benchmark.

The registered FITS file holds REFERENCE, TARGET, VARIANCE and FIT_MASK
image HDUs on the same grid. VARIANCE supplies the target's diagonal variance
for both the fit and the diagnostic. FIT_MASK uses 1 for a selected pixel
and 0 for an excluded pixel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage

from cuphoton.xpois import GaussianBasisComponent, solve_constant_kernel


def read_registered(
    path: Path, crop: list[int] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with fits.open(path) as hdus:
        arrays = [
            hdus[key].data
            for key in ("REFERENCE", "TARGET", "VARIANCE", "FIT_MASK")
        ]
        shape = arrays[0].shape
        if len(shape) != 2 or any(a.shape != shape for a in arrays):
            raise ValueError(
                "all four registered HDUs must have the same 2D shape"
            )
        y0, y1, x0, x1 = crop or (0, shape[0], 0, shape[1])
        if not (0 <= y0 < y1 <= shape[0] and 0 <= x0 < x1 <= shape[1]):
            raise ValueError("crop must lie entirely inside the input images")
        ref, target, variance, mask = (
            np.ascontiguousarray(a[y0:y1, x0:x1]) for a in arrays
        )
    return ref, target, variance, mask


def select_inputs(target, variance, residual, profiles: int, positions: int):
    side = 63
    radius = side // 2
    good = np.isfinite(target) & np.isfinite(variance) & (variance > 0)
    sigma = np.sqrt(
        variance, where=good, out=np.zeros_like(variance, dtype=float)
    )
    snr = np.divide(
        target, sigma, where=good, out=np.full(target.shape, -np.inf)
    )

    def full_window(mask):
        return ndimage.minimum_filter(
            mask, size=side, mode="constant", cval=False
        )

    peaks = (
        (snr == ndimage.maximum_filter(snr, size=side))
        & (snr > 20)
        & (snr < 200)
    )
    ys, xs = np.nonzero(peaks & full_window(good))
    if len(ys) < profiles:
        raise ValueError(
            f"requested {profiles} profiles, found {len(ys)} eligible peaks"
        )
    brightest = np.argsort(-snr[ys, xs], kind="stable")[:profiles]
    coords = np.arange(-radius, radius + 1)
    distance = np.hypot(coords[:, None], coords)
    taper = np.exp(-0.5 * (distance / 7) ** 2)
    annulus = distance >= radius * 0.8
    weights = []
    for i in brightest:
        y, x = ys[i], xs[i]
        stamp = target[
            y - radius : y + radius + 1, x - radius : x + radius + 1
        ]
        profile = (stamp - np.median(stamp[annulus])) * taper
        total = profile.sum()
        if not np.isfinite(total) or total <= 0:
            raise ValueError(
                f"peak at ({x}, {y}) has invalid background-subtracted flux"
            )
        profile /= total
        for dx, dy in [(0, 0), (0.5, 0), (0, 0.5), (0.5, 0.5)]:
            w = ndimage.shift(
                profile, (dy, dx), order=1, mode="constant", prefilter=False
            )
            w /= w.sum()
            weights.extend([w, -np.gradient(w, axis=1)])

    quiet = good & np.isfinite(residual) & (np.abs(residual) <= 6 * sigma)
    ys, xs = np.nonzero(full_window(quiet))
    if len(ys) < positions:
        raise ValueError(
            f"requested {positions} positions, found {len(ys)} quiet windows"
        )
    indices = np.random.default_rng(27041).choice(
        len(ys), positions, replace=False
    )
    return np.stack(weights), np.stack([xs[indices], ys[indices]], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "registered", type=Path, help="registered multi-HDU FITS"
    )
    parser.add_argument("output", type=Path, help="new benchmark NPZ file")
    parser.add_argument(
        "--crop",
        type=int,
        nargs=4,
        metavar=("Y0", "Y1", "X0", "X1"),
        help="optional zero-based crop, exclusive upper bounds",
    )
    parser.add_argument(
        "--profiles",
        type=int,
        default=64,
        help="observed peaks, eight weights per peak",
    )
    parser.add_argument(
        "--positions",
        type=int,
        default=4096,
        help="distinct quiet window centers",
    )
    args = parser.parse_args()
    if min(args.profiles, args.positions) < 1:
        parser.error("profiles and positions must be positive")
    reference, target, variance, mask = read_registered(
        args.registered, args.crop
    )
    result = solve_constant_kernel(
        reference,
        target,
        [GaussianBasisComponent(1.5, 2), GaussianBasisComponent(3, 1)],
        kernel_shape=(15, 15),
        variance=variance,
        fit_mask=mask,
        backend="native",
        projection="separable",
    )
    weights, xy = select_inputs(
        target, variance, result.residual, args.profiles, args.positions
    )
    with args.output.open("xb") as stream:
        np.savez(
            stream,
            residual=result.residual,
            variance=variance,
            weights=weights,
            xy=xy,
        )
    with args.output.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    print(
        json.dumps(
            dict(
                sha256=digest,
                fit_pixels=result.fit_pixel_count,
                weights=len(weights),
                positions=len(xy),
            )
        )
    )


if __name__ == "__main__":
    main()

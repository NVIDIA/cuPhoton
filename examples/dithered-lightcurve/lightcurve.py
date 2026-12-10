# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Measure a dithered light curve on native detector pixels."""

import numpy as np
from scipy.optimize import minimize

from cuphoton.xfit import forced_psf_photometry


def detector_psfs(grid, centers, origins, shape):
    """Prepare to sample one unit-flux PSF per distinct detector stamp."""
    geometry, epoch = np.unique(
        np.column_stack([centers, origins]), axis=0, return_inverse=True
    )
    y, x = np.indices(shape)

    def at_offset(offset):
        dx, dy = offset
        templates = [
            grid.evaluate(x + ox, y + oy, 1.0, cx + dx, cy + dy)
            for cx, cy, ox, oy in geometry
        ]
        return np.stack(templates)[epoch.reshape(-1)]

    return at_offset


def measure_light_curve(
    images, variance, mask, centers, origins, grid, *, device
):
    """Fit a shared position correction and independent signed fluxes.

    Images, variances and masks have shape (epoch, y, x). The catalog
    centers and stamp origins are in full-detector (x, y) coordinates.
    """
    if device == "cuda":
        import cupy as xp

        host = xp.asnumpy
    elif device == "cpu":
        xp, host = np, np.asarray
    else:
        raise ValueError("device must be 'cpu' or 'cuda'")

    height, width = images.shape[1:]
    sample_psfs = detector_psfs(grid, centers, origins, (height, width))
    # xFit uses coordinates relative to the center of each stamp.
    local_xy = centers - origins - [(width - 1) / 2, (height - 1) / 2]
    good = mask & np.isfinite(images) & np.isfinite(variance) & (variance > 0)
    data = xp.asarray(np.where(good, images, 0.0))
    var, keep = xp.asarray(np.where(good, variance, 1.0)), xp.asarray(good)

    def fit(offset):
        psf = xp.asarray(sample_psfs(offset))
        result = forced_psf_photometry(
            data,
            var,
            xp.asarray(local_xy + offset),
            psf_sigma=1.0,
            psf=psf,
            mask=keep,
        )
        return result, psf

    def chi_square(offset):
        result, psf = fit(offset)
        flux = xp.where(result.valid, result.flux, 0.0)
        residual = data - flux[:, None, None] * psf
        return float(host(xp.sum(xp.where(keep, residual**2 / var, 0.0))))

    search = minimize(
        chi_square,
        [0.0, 0.0],
        method="Nelder-Mead",
        bounds=[(-1, 1), (-1, 1)],
        options={
            "initial_simplex": [[0.0, 0.0], [0.15, 0.0], [0.0, 0.15]],
            "xatol": 1e-5,
            "fatol": 1e-5,
        },
    )
    if not search.success:
        raise RuntimeError(search.message)
    result, _ = fit(search.x)
    return (
        search.x,
        host(result.flux),
        host(result.flux_error),
        host(result.valid),
    )

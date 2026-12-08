# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Hold-out reference, xPois subtraction and aperture photometry."""

import numpy as np
from scipy import ndimage

from cuphoton.xpois import GaussianBasisComponent, solve_constant_kernel

KERNEL = 5
APERTURE = 5.0
ANNULUS = (7.0, 10.0)


def mad_sigma(values):
    values = np.asarray(values)
    return float(1.4826022185 * np.median(np.abs(values - np.median(values))))


def build_reference(exposures):
    """Average the sky-leveled images with equal weights."""
    masks = np.stack([e.usable for e in exposures])
    levels = np.array([np.median(e.image[e.usable]) for e in exposures])
    images = np.stack([e.image for e in exposures]) - levels[:, None, None]
    variances = np.stack([e.variance for e in exposures])
    n = masks.sum(axis=0)
    keep = n > len(exposures) // 2
    denom = np.maximum(n, 1)
    image = np.where(masks, images, 0).sum(axis=0) / denom + np.median(levels)
    variance = np.where(masks, variances, 0).sum(axis=0) / denom**2
    return (
        np.where(keep, image, np.nan),
        np.where(keep, variance, np.nan),
        n,
        levels,
    )


def blank_sky(reference, target):
    """Exclude sources detected in the reference and unusable pixels."""
    finite = np.isfinite(reference)
    level = np.median(reference[finite])
    science = np.where(finite, reference, level)
    # Smooth a second copy to detect extended PSF wings.
    sources = np.zeros(science.shape, dtype=bool)
    for plane in (science, ndimage.gaussian_filter(science, 1.3)):
        sky = plane[finite]
        sources |= plane > np.median(sky) + 4 * mad_sigma(sky)
    usable = target.usable & ndimage.binary_erosion(
        finite, structure=np.ones((KERNEL, KERNEL))
    )
    usable[: KERNEL // 2] = usable[-(KERNEL // 2) :] = False
    usable[:, : KERNEL // 2] = usable[:, -(KERNEL // 2) :] = False
    return usable & (ndimage.distance_transform_edt(~sources) > 3)


def aperture_centers(blank):
    # Select using reference sources and DQ only. The aperture is complete;
    # the annulus may contain masked stars or invalid pixels.
    padded = np.pad(blank, 1)
    clearance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    candidates = clearance > APERTURE + 0.5
    margin = int(ANNULUS[1] + 1)
    candidates[:margin] = candidates[-margin:] = False
    candidates[:, :margin] = candidates[:, -margin:] = False
    yy, xx = np.indices(blank.shape)
    positions = []
    # Start in the clearest patch. Measure at subpixel positions.
    while np.any(candidates):
        y, x = np.unravel_index(
            np.argmax(np.where(candidates, clearance, -1)), blank.shape
        )
        xy = (float(x) + 0.25, float(y) - 0.35)
        r = np.hypot(xx - xy[0], yy - xy[1])
        if (
            np.count_nonzero((r >= ANNULUS[0]) & (r <= ANNULUS[1]) & blank)
            < 24
        ):
            candidates[y, x] = False
            continue
        positions.append(xy)
        candidates &= np.hypot(xx - x, yy - y) > 2 * ANNULUS[1] + 1
    if len(positions) < 9:
        raise ValueError(
            f"Only {len(positions)} blank sites. Increase the crop."
        )
    return positions[0], positions[1:]


def subtract(reference, target, xy):
    y, x = np.indices(reference.shape)
    fit_mask = target.usable & (np.hypot(x - xy[0], y - xy[1]) > 16)
    return solve_constant_kernel(
        reference,
        np.where(target.usable, target.image, np.nan),
        [GaussianBasisComponent(0.32, 0), GaussianBasisComponent(1.1, 1)],
        kernel_shape=(KERNEL, KERNEL),
        variance=np.where(target.usable, target.variance, np.nan),
        fit_mask=fit_mask,
        background_degree=0,
        flux_conserve=True,
        backend="cpu",
    )


def aperture(image, area_sr, xy, sky_mask):
    """Measure signed flux and centroid above the local annular sky."""
    x0, y0 = xy
    y, x = np.indices(image.shape)
    radius = np.hypot(x - x0, y - y0)
    disk = radius <= APERTURE
    sky = (radius >= ANNULUS[0]) & (radius <= ANNULUS[1]) & sky_mask
    if np.sum(sky) < 24 or not np.isfinite(image[disk | sky]).all():
        raise ValueError(
            "Unusable pixel in measurement aperture or sky annulus"
        )
    level = np.median(image[sky])
    signal = (image[disk] - level) * area_sr[disk] * 1e12  # MJy/sr to microJy
    flux = np.sum(signal)
    center = (
        [float(np.sum(signal * axis[disk]) / flux) for axis in (x, y)]
        if flux != 0
        else None
    )
    return float(flux), center


def measure(fit, control, grid, xy, blanks, sky_mask, injected_ujy):
    flux, centroid = aperture(fit.residual, grid.area_sr, xy, sky_mask)
    baseline, _ = aperture(control.residual, grid.area_sr, xy, sky_mask)
    y, x = np.indices(sky_mask.shape)
    blank_pixels = (
        sky_mask
        & np.isfinite(fit.residual)
        & (np.hypot(x - xy[0], y - xy[1]) > 16)
    )
    pixel_values = fit.residual[blank_pixels]
    blank_fluxes = [
        aperture(fit.residual, grid.area_sr, pos, sky_mask)[0]
        for pos in blanks
    ]
    if centroid is None or not np.all(np.isfinite(centroid)) or flux <= 0:
        raise ValueError("Invalid flux or centroid at the injection site")
    return {
        "input_flux_uJy": injected_ujy,
        "recovered_flux_uJy": flux,
        "fractional_flux_bias": flux / injected_ujy - 1,
        "clean_control_aperture_uJy": baseline,
        "control_subtracted_recovered_flux_uJy": flux - baseline,
        "centroid_xy": centroid,
        "expected_xy": list(xy),
        "centroid_error_px": float(np.linalg.norm(np.array(centroid) - xy)),
        "blank_pixel_count": int(blank_pixels.sum()),
        "blank_pixel_median_MJy_sr": float(np.median(pixel_values)),
        "blank_pixel_sigmaMAD_MJy_sr": mad_sigma(pixel_values),
        "blank_pixel_std_MJy_sr": float(np.std(pixel_values, ddof=1)),
        "blank_aperture_count": len(blanks),
        "blank_aperture_sigmaMAD_uJy": mad_sigma(blank_fluxes),
        "blank_aperture_std_uJy": float(np.std(blank_fluxes, ddof=1)),
        "blank_apertures_xy": blanks,
        "blank_aperture_fluxes_uJy": blank_fluxes,
        "aperture_radius_px": APERTURE,
        "sky_annulus_px": ANNULUS,
        "kernel_sum": float(fit.kernel.sum()),
        "fit_pixel_count": fit.fit_pixel_count,
    }

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Measure three difference fluxes and their shared-reference covariance.

Each epoch subtracts the same reference and samples the difference on
its own shifted grid. A fourth fit measures the native reference. Small
stamps let us write the bilinear operator R explicitly and use R.T to map each
fit's coefficients back to the independent detector pixels. Supplied pixel
variances and masks stay fixed. The independent discovery fit contributes
first-order position uncertainty.

Run with --cuda to perform the xFit measurements on the GPU.
"""

import argparse

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import ndtr

from cuphoton.xfit import forced_psf_photometry

SIZE = 7
# (x, y) shifts in detector pixels. The reference stays on the native grid.
SHIFTS = ((0.2, 0.3), (0.6, 0.1), (0.35, 0.7), None)
BAD_PIXELS = ((1, 1), (2, 2), (1, 3), (2, 4))


def detector_psf(xy):
    """Unit-flux pixel-integrated Gaussian and its position derivatives."""
    centers = np.arange(SIZE) - SIZE // 2

    def integrate_axis(offset):
        lower = centers - 0.5 - offset
        upper = centers + 0.5 - offset
        integral = ndtr(upper) - ndtr(lower)
        derivative = (
            np.exp(-0.5 * lower**2) - np.exp(-0.5 * upper**2)
        ) / np.sqrt(2 * np.pi)
        return integral, derivative

    x, dx = integrate_axis(xy[0])
    y, dy = integrate_axis(xy[1])
    return np.outer(y, x), np.outer(y, dx), np.outer(dy, x)


def synthetic_inputs():
    """Draw the science, reference and independent discovery exposures."""
    rng = np.random.default_rng(881)
    psf, _, _ = detector_psf((0.27, -0.31))
    discovery_noise = 5.0
    discovery = 800 * psf + rng.normal(0, discovery_noise, psf.shape)
    iy, ix = np.unravel_index(discovery.argmax(), discovery.shape)

    def discovery_model(_, flux, x, y):
        return flux * detector_psf((x, y))[0].ravel()

    params, covariance = curve_fit(
        discovery_model,
        np.arange(psf.size),
        discovery.ravel(),
        p0=(discovery.sum(), ix - SIZE // 2, iy - SIZE // 2),
        sigma=np.full(psf.size, discovery_noise),
        absolute_sigma=True,
    )

    # Draw sky-subtracted Poisson exposures in electrons. Averaging four
    # independent exposures gives the reference one quarter of the variance.
    sky = 30 + 0.2 * np.arange(SIZE)
    means = sky + np.array([180.0, 25.0, 0.0, 60.0])[:, None, None] * psf
    exposures = np.array([1, 1, 1, 4])[:, None, None]
    frames = rng.poisson(exposures * means) / exposures - sky
    return frames, means / exposures, params[1:], covariance[1:, 1:]


def bilinear_matrix(shift):
    """Sample the fully covered interior at (column + dx, row + dy)."""
    dx, dy = shift
    native = np.arange(SIZE**2).reshape(SIZE, SIZE)
    side = SIZE - 1
    rows = np.arange(side**2)
    operator = np.zeros((rows.size, native.size))
    for j, wy in enumerate((1 - dy, dy)):
        for i, wx in enumerate((1 - dx, dx)):
            columns = native[j : j + side, i : i + side].ravel()
            operator[rows, columns] = wy * wx
    return operator


def measure(frames, variances, xy, position_covariance, xp=np):
    """Return fluxes and the science, reference and position covariances."""
    native_psf, dx, dy = detector_psf(xy)
    fluxes, native_weights, gradients = [], [], []
    for epoch, (shift, bad_pixel) in enumerate(
        zip(SHIFTS, BAD_PIXELS, strict=True)
    ):
        if shift is None:
            operator = np.eye(SIZE**2)
            native_image, native_var = frames[-1], variances[-1]
            position, side = xy, SIZE
        else:
            operator = bilinear_matrix(shift)
            native_image = frames[epoch] - frames[-1]
            native_var = variances[epoch] + variances[-1]
            # The cropped output's center changes by half a pixel in x and y.
            position, side = xy + 0.5 - np.asarray(shift), SIZE - 1

        image = operator @ native_image.ravel()
        variance = operator**2 @ native_var.ravel()
        psf = operator @ native_psf.ravel()
        mask = np.ones((side, side), dtype=bool)
        mask[bad_pixel] = False
        shape = (1, side, side)
        fit = forced_psf_photometry(
            xp.asarray(image.reshape(shape)),
            xp.asarray(variance.reshape(shape)),
            xp.asarray(position[None]),
            1.0,
            psf=xp.asarray(psf.reshape(shape)),
            mask=xp.asarray(mask[None]),
        )
        flux = fit.flux[0].item()
        fluxes.append(flux)

        # xFit's inverse-variance flux estimator is linear in the input pixels
        # at a fixed position. Pull its normalized weights back through R.
        precision = mask.ravel() / variance
        info = np.sum(precision * psf**2)
        native_weights.append(operator.T @ (precision * psf / info))

        # Differentiate sum(P D / V) / sum(P² / V) with respect to position.
        # Keep the data, variance and mask fixed.
        derivatives = operator @ np.column_stack((dx.ravel(), dy.ravel()))
        gradients.append(
            derivatives.T @ (precision * (image - 2 * flux * psf)) / info
        )

    weights = np.stack(native_weights)
    science_var = np.sum(
        weights[:-1] ** 2 * variances[:-1].reshape(len(frames) - 1, -1),
        axis=1,
    )
    science_cov = np.diag(np.append(science_var, 0.0))

    # A native reference pixel enters every difference with a minus sign and
    # its own flux measurement with a plus sign. Keep those cross terms.
    reference_weights = weights.copy()
    reference_weights[:-1] *= -1
    reference_cov = (
        reference_weights * variances[-1].ravel()
    ) @ reference_weights.T

    jacobian = np.stack(gradients)
    position_cov = jacobian @ position_covariance @ jacobian.T
    return np.array(fluxes), science_cov, reference_cov, position_cov


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cuda",
        action="store_true",
        help="Use CuPy for the forced photometry",
    )
    args = parser.parse_args()
    xp = np
    if args.cuda:
        import cupy as xp

    fluxes, science, reference, position = measure(*synthetic_inputs(), xp=xp)
    covariance = science + reference + position
    print("Fluxes [D1, D2, D3, reference] (electrons):", fluxes)
    print("Joint covariance in the same order (electrons squared):")
    print(covariance)
    # An absolute flux estimate adds the measured reference to a difference.
    variance = (
        covariance.diagonal()[:-1]
        + covariance[-1, -1]
        + 2 * covariance[:-1, -1]
    )
    print(
        "Standard errors of the reconstructed absolute fluxes (electrons):",
        np.sqrt(variance),
    )


if __name__ == "__main__":
    main()

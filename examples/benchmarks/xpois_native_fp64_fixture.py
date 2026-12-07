# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic subtraction fixtures and independent weighted QR checks."""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from scipy.signal import fftconvolve

from cuphoton.xpois import (
    GaussianBasisComponent,
    build_gaussian_polynomial_basis,
)

KERNEL_SHAPE = (15, 15)


@dataclass
class Exposure:
    target: np.ndarray
    variance: np.ndarray
    mask: np.ndarray
    background: float


@dataclass
class Scene:
    reference: np.ndarray
    components: tuple
    basis: np.ndarray
    coefficients: np.ndarray
    kernel: np.ndarray
    signal: np.ndarray
    interior: np.ndarray
    sources: list
    exposures: list[Exposure]


def aperture(y, x):
    return np.s_[y - 3 : y + 4, x - 3 : x + 4]


def make_scene(kind, size, count):
    """Both source apertures are excluded from every fit, including stamps."""
    rng = np.random.default_rng(48573)
    stress = kind == "stress"
    components = (
        GaussianBasisComponent(1.5, 2),
        GaussianBasisComponent(1.8 if stress else 3.0, 1),
    )
    basis, _ = build_gaussian_polynomial_basis(KERNEL_SHAPE, components)
    coefficients = rng.normal(size=len(basis))
    kernel = np.tensordot(coefficients, basis, axes=(0, 0))
    reference = rng.normal(size=(size, size))
    if stress:
        reference += 10
        reference[50, 120] += 1e4
        variance = 10.0 ** np.random.default_rng(19).uniform(
            -3, 3, reference.shape
        )
        background = 1e4
    else:
        variance = rng.uniform(1.0, 2.0, reference.shape)
        background = 0.3
    mask = np.ones(reference.shape, dtype=bool)
    mask[::11, ::13] = False
    interior = np.zeros_like(mask)
    interior[7:-7, 7:-7] = True
    yy, xx = np.mgrid[-3:4, -3:4]
    stamp = np.exp(-(xx**2 + yy**2) / (2 * 1.2**2))
    stamp /= stamp.sum()
    sources = [
        (size // 3, 2 * size // 3, 1.0),
        (2 * size // 3, size // 3, -1e-4),
    ]
    signal = np.zeros_like(reference)
    for y, x, flux in sources:
        signal[aperture(y, x)] = flux * stamp
        mask[aperture(y, x)] = False
    if stress:
        y, x, old = sources[-1]
        sources[-1] = (y, x, -1e-5)
        signal[aperture(y, x)] *= -1e-5 / old
    target = fftconvolve(reference, kernel, mode="same") + background + signal
    y, x = np.indices(reference.shape, sparse=True)
    if kind == "stamps":
        mask &= (y % 64 < 16) & (x % 64 < 16)
    frames = [Exposure(target, variance, mask, background)]
    for i in range(1, count):
        frames.append(
            Exposure(
                target + i / 8,
                variance * (1 + (x % (3 + i)) / (8 + i)),
                mask & ((y + i * x) % (29 + i) != 0),
                background + i / 8,
            )
        )
    return Scene(
        reference,
        components,
        basis,
        coefficients,
        kernel,
        signal,
        interior,
        sources,
        frames,
    )


def array_digest(array):
    return sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def input_digests(scene):
    return {
        "reference": array_digest(scene.reference),
        "basis": array_digest(scene.basis),
        "kernel": array_digest(scene.kernel),
        "coefficients": array_digest(scene.coefficients),
        "signal": array_digest(scene.signal),
        "exposures": [
            {
                k: array_digest(getattr(e, k))
                for k in ("target", "variance", "mask")
            }
            for e in scene.exposures
        ],
    }


def qr_controls(scene):
    """Convolve FP64 reference columns on CPU and solve the tall design."""
    planes = [
        fftconvolve(scene.reference, term, mode="same").ravel()
        for term in scene.basis
    ]
    controls = []
    for frame in scene.exposures:
        rows = np.flatnonzero(scene.interior & frame.mask)
        r = np.empty((0, len(planes) + 2))
        for start in range(0, len(rows), 65536):
            group = rows[start : start + 65536]
            w = 1 / np.sqrt(frame.variance.ravel()[group])
            block = np.column_stack(
                [p[group] * w for p in planes]
                + [w, frame.target.ravel()[group] * w]
            )
            r = np.linalg.qr(np.vstack((r, block)), mode="r")
        reduced = r[:-1, :-1]
        controls.append(
            (
                np.linalg.solve(reduced, r[:-1, -1]),
                float(np.linalg.cond(reduced)) ** 2,
            )
        )
    return controls


def result_digest(fit):
    """Hash complete outputs for exact same-projection scheduling parity."""
    dig = sha256()
    for name in (
        "kernel",
        "matched",
        "residual",
        "fit_mask",
        "background",
        "kernel_coefficients",
        "background_coefficients",
        "basis_kernels",
    ):
        arr = np.ascontiguousarray(getattr(fit, name))
        dig.update(repr((name, arr.dtype.str, arr.shape)).encode())
        dig.update(arr.view(np.uint8))
    dig.update(
        repr(
            (
                fit.basis_terms,
                float(fit.chi2),
                int(fit.dof),
                int(fit.fit_pixel_count),
                fit.flux_conserve,
                fit.backend,
            )
        ).encode()
    )
    return dig.hexdigest()


def validate(scene, index, fit, qr, backend):
    frame = scene.exposures[index]
    valid = scene.interior & frame.mask
    residual = fit.residual
    clean = residual[scene.interior & (scene.signal == 0)]
    coeff = np.r_[fit.kernel_coefficients, fit.background_coefficients]
    expected = np.r_[scene.coefficients, frame.background]
    qr_coeff, gram_condition = qr
    chi2 = float(np.sum(residual[valid] ** 2 / frame.variance[valid]))
    transients = []
    for y, x, injected in scene.sources:
        measured = float(residual[aperture(y, x)].sum())
        error = measured - injected
        transients.append(
            dict(
                y=y,
                x=x,
                injected=injected,
                measured=measured,
                signed_error=error,
                relative_error=abs(error / injected),
            )
        )
    n = int(valid.sum())
    checks = {
        "backend": fit.backend == backend,
        "mask": np.array_equal(fit.fit_mask, valid),
        "rows_and_dof": fit.fit_pixel_count == n
        and fit.dof == n - len(coeff),
        "finite_interior": np.isfinite(residual[scene.interior]).all(),
        "nan_border": np.isnan(residual[~scene.interior]).all(),
        "kernel": np.allclose(
            fit.kernel, scene.kernel, rtol=1e-9, atol=1e-11
        ),
        "coefficients": np.allclose(
            coeff[:-1], expected[:-1], rtol=1e-9, atol=1e-11
        ),
        "background": abs(coeff[-1] - frame.background) < 1e-10,
        "qr_coefficients": np.allclose(
            coeff, qr_coeff, rtol=1e-9, atol=1e-11
        ),
        "condition": np.isfinite(gram_condition) and gram_condition < 1e12,
        "basis_parity": np.allclose(
            fit.basis_kernels, scene.basis, rtol=1e-13, atol=1e-15
        ),
        "chi2": np.isfinite(fit.chi2)
        and fit.chi2 >= 0
        and abs(fit.chi2 - chi2) < max(1e-20, chi2 * 1e-9),
        "matched_residual_identity": np.allclose(
            (fit.matched + residual)[scene.interior],
            frame.target[scene.interior],
            rtol=1e-14,
            atol=1e-14,
        ),
        "clean_residual": np.max(np.abs(clean)) < 1e-9,
        "aperture_flux": all(
            abs(s["signed_error"]) < 1e-9 and s["relative_error"] < 5e-6
            for s in transients
        ),
    }
    return dict(
        exposure=index,
        passed=all(checks.values()),
        checks={k: bool(v) for k, v in checks.items()},
        transients=transients,
        clean_residual_rms=float(np.sqrt(np.mean(clean**2))),
        clean_residual_max_abs=float(np.max(np.abs(clean))),
        fit_rows=int(fit.fit_pixel_count),
        dof=int(fit.dof),
        chi2=float(fit.chi2),
        chi2_recomputed=chi2,
        weighted_gram_condition=gram_condition,
        coefficients=coeff.tolist(),
        true_coefficients=expected.tolist(),
        qr_coefficients=qr_coeff.tolist(),
    )

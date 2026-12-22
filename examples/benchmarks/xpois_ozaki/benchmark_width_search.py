# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Select a synthetic PSF width using eight complete native XPOIS fits."""

import argparse
import json
import sys
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from benchmark_calibration import check_control_environment, contraction
from scipy.signal import fftconvolve

from cuphoton import xpois

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import xpois_native_fp64_fixture as fixture  # noqa: E402

SCALES = (0.75, 0.825, 0.9, 0.95, 1.0, 1.06, 1.14, 1.25)
MODES = ("dense", "separable", "native", "dynamic", "fixed55", "fp8", "fp4")


def project_bank(cp, scene, families, bases, mode, multiply):
    shape = fixture.KERNEL_SHAPE
    components = tuple(c for family in families for c in family)
    if mode in ("dense", "separable"):
        bank = xpois.prepare_constant_kernel_reference(
            scene.reference,
            components,
            kernel_shape=shape,
            projection=mode,
        )
        reference, basis, planes = bank._reference, bank._basis, bank._planes
    else:
        reference = cp.asarray(scene.reference)
        host_basis, _ = xpois.build_gaussian_polynomial_basis(
            shape, components
        )
        basis = cp.asarray(host_basis)
        flipped = cp.ascontiguousarray(basis[:, ::-1, ::-1])
        planes = cp.empty((len(basis), *reference.shape), dtype=cp.float64)
        windows = cp.lib.stride_tricks.sliding_window_view(reference, shape)
        rows, cols = windows.shape[:2]
        step = max(1, 65536 // cols)
        by, bx = shape[0] // 2, shape[1] // 2
        for start in range(0, rows, step):
            stop = min(start + step, rows)
            patches = cp.ascontiguousarray(windows[start:stop]).reshape(
                -1, *shape
            )
            projected = multiply("qyx,nyx->nq", flipped, patches)
            planes[:, start + by : stop + by, bx : cols + bx] = (
                projected.reshape(stop - start, cols, len(basis)).transpose(
                    2, 0, 1
                )
            )

    # Give each solver its own nine columns of the shared projection.
    prepared = []
    start = 0
    for family, (_, terms) in zip(families, bases, strict=True):
        columns = slice(start, start + len(terms))
        prepared.append(
            xpois.PreparedConstantKernelReference(
                family,
                shape,
                False,
                0,
                reference.device.id,
                reference,
                basis[columns],
                planes[columns],
                terms,
            )
        )
        start += len(terms)
    return prepared


def check_fits(scene, fits, controls, output_dir):
    frame = scene.exposures[0]
    valid = frame.mask & scene.interior
    rows, expected_scores = [], []
    for scale, fit, (qr, basis) in zip(SCALES, fits, controls, strict=True):
        coefficients = np.r_[
            fit.kernel_coefficients, fit.background_coefficients
        ]
        expected = qr[0]
        model = (
            fftconvolve(
                scene.reference,
                np.tensordot(expected[:-1], basis, axes=1),
                mode="same",
            )
            + expected[-1]
        )
        residual = frame.target - model
        score = float(np.sum(residual[valid] ** 2 / frame.variance[valid]))
        expected_scores.append(score)
        np.testing.assert_array_equal(fit.fit_mask, valid)
        np.testing.assert_equal(fit.fit_pixel_count, int(valid.sum()))
        np.testing.assert_equal(fit.dof, fit.fit_pixel_count - len(expected))
        np.testing.assert_array_equal(np.isnan(fit.residual), ~scene.interior)
        np.testing.assert_allclose(
            coefficients, expected, rtol=1e-9, atol=1e-10
        )
        np.testing.assert_allclose(fit.chi2, score, rtol=1e-9, atol=1e-18)
        np.testing.assert_allclose(
            fit.residual[scene.interior],
            residual[scene.interior],
            rtol=1e-9,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            fit.matched[scene.interior],
            model[scene.interior],
            rtol=1e-9,
            atol=1e-9,
        )
        if output_dir:
            output_dir.mkdir(exist_ok=True, parents=True)
            np.savez(
                output_dir / f"{scale}.npz",
                **{
                    key: getattr(fit, key)
                    for key in (
                        "kernel",
                        "matched",
                        "residual",
                        "fit_mask",
                        "background",
                        "kernel_coefficients",
                        "background_coefficients",
                        "basis_kernels",
                    )
                },
            )
        rows.append(
            dict(
                scale=scale,
                chi2=float(fit.chi2),
                qr_chi2=score,
                coefficients=coefficients.tolist(),
                basis_terms=[vars(term) for term in fit.basis_terms],
                flux_conserve=fit.flux_conserve,
                backend=fit.backend,
                dof=int(fit.dof),
                fit_pixels=int(fit.fit_pixel_count),
                digest=fixture.result_digest(fit),
            )
        )
    ranking = np.argsort([row["chi2"] for row in rows])
    np.testing.assert_array_equal(ranking, np.argsort(expected_scores))
    winner = ranking[0]
    science = fixture.validate(
        scene, 0, fits[winner], controls[winner][0], "native"
    )
    if SCALES[winner] != 1 or not science["passed"]:
        raise ValueError(f"Selected width {SCALES[winner]}: {science}")
    return dict(
        ranking=[SCALES[i] for i in ranking], fits=rows, selected=science
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--modes", nargs="+", choices=MODES, default=list(MODES)
    )
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--save-fits",
        type=Path,
        help="store full output arrays by mode and scale",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 32 <= args.size <= 46340 or args.warmups < 0 or args.repeats < 1:
        parser.error(
            "use size 32..46340, nonnegative warmups and positive repeats"
        )

    import cupy as cp

    check_control_environment()
    scene = fixture.make_scene("nominal", args.size, 1)
    frame = scene.exposures[0]
    families = [
        tuple(replace(c, sigma=c.sigma * scale) for c in scene.components)
        for scale in SCALES
    ]
    bases = [
        xpois.build_gaussian_polynomial_basis(fixture.KERNEL_SHAPE, f)
        for f in families
    ]
    controls = [
        (fixture.qr_controls(replace(scene, basis=basis))[0], basis)
        for basis, _ in bases
    ]
    results = {}
    for mode in args.modes:
        samples = []
        with ExitStack() as stack:
            multiply, sha = (
                (None, None)
                if mode in ("dense", "separable")
                else contraction(
                    cp,
                    stack,
                    args.build_dir,
                    sum(len(b) for b, _ in bases),
                    int(np.prod(fixture.KERNEL_SHAPE)),
                    mode,
                )
            )
            for i in range(args.warmups + args.repeats):
                cp.cuda.runtime.deviceSynchronize()
                begin = perf_counter()
                refs = project_bank(
                    cp, scene, families, bases, mode, multiply
                )
                cp.cuda.runtime.deviceSynchronize()
                projected = perf_counter()
                fits = [
                    xpois.solve_constant_kernel(
                        ref,
                        frame.target,
                        family,
                        kernel_shape=fixture.KERNEL_SHAPE,
                        variance=frame.variance,
                        fit_mask=frame.mask,
                        backend="native",
                    )
                    for ref, family in zip(refs, families, strict=True)
                ]
                winner = int(np.argmin([fit.chi2 for fit in fits]))
                cp.cuda.runtime.deviceSynchronize()
                end = perf_counter()
                if i >= args.warmups:
                    samples.append(
                        dict(
                            total_ms=1e3 * (end - begin),
                            preparation_ms=1e3 * (projected - begin),
                            eight_fits_ms=1e3 * (end - projected),
                            selected_scale=SCALES[winner],
                        )
                    )
                if i + 1 == args.warmups + args.repeats:
                    science = check_fits(
                        scene,
                        fits,
                        controls,
                        args.save_fits / mode if args.save_fits else None,
                    )
                del refs, fits
        results[mode] = dict(
            samples=samples, science=science, library_sha256=sha
        )
    report = dict(
        gpu=cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)[
            "name"
        ].decode(),
        size=args.size,
        scales=SCALES,
        inputs=fixture.input_digests(scene),
        modes=results,
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()

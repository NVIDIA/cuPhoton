# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "roman-datamodels==1.2.0", "gwcs==1.0.3", "astropy==8.0.3", "asdf==6.0.0",
#   "requests==2.34.2", "matplotlib==3.11.2", "numpy==2.5.5", "scipy==1.18.1",
#   "pyyaml==6.0.4", "h5py==3.16.0", "pyarrow==26.0.1",
# ]
# ///
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Retrieve and difference eight Roman WFI flight exposures."""

import argparse
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import asdf
import numpy as np
import requests
from astropy.modeling.models import Shift
from astropy.time import Time
from scipy.ndimage import convolve

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from align import align, check_stars, make_grid  # noqa: E402
from photometry import (  # noqa: E402
    aperture_centers,
    blank_sky,
    build_reference,
    measure,
    subtract,
)
from plot import triptych  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def acquire(record, directory):
    path = directory / record["id"]
    if not path.exists():
        print(f"Downloading {path.name}", flush=True)
        with tempfile.NamedTemporaryFile(
            dir=directory, suffix=".part", delete=False
        ) as temp:
            partial = Path(temp.name)
        try:
            with (
                requests.get(
                    record["url"], stream=True, timeout=240
                ) as response,
                partial.open("wb") as out,
            ):
                response.raise_for_status()
                for chunk in response.iter_content(2**20):
                    out.write(chunk)
            if digest(partial) != record["sha256"]:
                raise ValueError(f"SHA-256 mismatch downloading {path.name}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    elif digest(path) != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch in cache: {path}")
    return path


def cropped_wcs(grid):
    wcs = copy.deepcopy(grid.wcs)
    x0, y0 = grid.origin_xy
    wcs.insert_transform(wcs.input_frame, Shift(x0) & Shift(y0), after=True)
    wcs.bounding_box = ((-0.5, grid.size - 0.5), (-0.5, grid.size - 0.5))
    wcs.pixel_shape = (grid.size, grid.size)
    return wcs


def dq_planes(e):
    planes = dict(
        native=e.native_dq,
        native_usable=e.native_usable,
        native_origin_xy=list(e.origin_xy),
        aligned=e.dq,
        aligned_usable=e.usable,
    )
    if e.native_dq2 is not None:
        planes.update(native_dq2=e.native_dq2, aligned_dq2=e.dq2)
    return planes


def run(manifest_path, data_dir, output, size, center_xy=None):
    manifest = json.loads(manifest_path.read_text())
    records = manifest["products"]
    if not 8 <= len(records) <= 32 or len(
        {r["sha256"] for r in records}
    ) != len(records):
        raise ValueError("Expected 8–32 distinct exposure hashes")
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = [acquire(r, data_dir) for r in records]
    grid = make_grid(paths[0], size=size, center_xy=center_xy)
    aligned = []
    for record, path in zip(records, paths, strict=True):
        print(f"Aligning {path.name}", flush=True)
        e = align(path, grid)
        observation = e.report
        expected = (
            "l2",
            str(manifest["program"]),
            record["visit_id"],
            manifest["detector"],
            manifest["filter"],
        )
        fields = (
            "product_type",
            "program",
            "visit_id",
            "detector",
            "optical_element",
        )
        start = Time(
            record["start_utc"].removesuffix("+00:00"), format="isot"
        )
        if (
            tuple(observation[k] for k in fields) != expected
            or abs((Time(observation["start_time"]) - start).sec) > 0.001
        ):
            raise ValueError(
                f"Native ASDF identity differs from manifest for {path.name}"
            )
        aligned.append(e)

    references, clean = aligned[:-1], aligned[-1]
    stars = {
        e.report["product"]: check_stars(references[0], e)
        for e in aligned[1:]
    }
    reference, refvar, coverage, levels = build_reference(references)
    sky = blank_sky(reference, clean)
    xy, blanks = aperture_centers(sky)
    control = subtract(reference, clean, xy)
    # Bright, deterministic signal for this single-placement transfer test.
    # Set its scale from the first reference exposure.
    sigma_ref = np.sqrt(
        np.median(references[0].variance[references[0].usable])
    )
    flux_ujy = float(450 * sigma_ref * np.median(grid.area_sr) * 1e12)
    injected = align(paths[-1], grid, injection=(*xy, flux_ujy))
    fit = subtract(reference, injected, xy)
    if not np.allclose(control.kernel, fit.kernel, rtol=0, atol=1e-11):
        raise ValueError("The injection affected the fitted matching kernel")
    metric = measure(fit, control, grid, xy, blanks, sky, flux_ujy)
    delta = injected.image - clean.image
    metric["aligned_increment_uJy"] = float(
        np.sum(delta[injected.usable] * grid.area_sr[injected.usable]) * 1e12
    )
    y, x = np.indices(sky.shape)
    disk = np.hypot(x - xy[0], y - xy[1]) <= metric["aperture_radius_px"]
    metric["injected_increment_in_aperture_uJy"] = float(
        np.sum(delta[disk] * grid.area_sr[disk]) * 1e12
    )
    metric["finite_difference_fraction"] = float(
        np.isfinite(fit.residual).mean()
    )
    metric["min_aperture_reference_count"] = int(coverage[disk].min())
    metric["max_aperture_reference_count"] = int(coverage[disk].max())
    sky_pos = grid.wcs.pixel_to_world(
        xy[0] + grid.origin_xy[0], xy[1] + grid.origin_xy[1]
    ).icrs
    metric["injection_icrs_deg"] = [
        float(sky_pos.ra.deg),
        float(sky_pos.dec.deg),
    ]
    metric["kernel_max_abs_change"] = float(
        np.max(np.abs(fit.kernel - control.kernel))
    )
    # Approximation: resampling and fitted-kernel covariances are omitted.
    diagvar = clean.variance + convolve(
        refvar, fit.kernel**2, mode="constant", cval=np.nan
    )
    diagvar[~np.isfinite(fit.residual)] = np.nan
    independent_ap_sigma = [
        float(
            np.sqrt(
                np.sum(
                    (diagvar * (grid.area_sr * 1e12) ** 2)[
                        np.hypot(x - bx, y - by)
                        <= metric["aperture_radius_px"]
                    ]
                )
            )
        )
        for bx, by in blanks
    ]
    metric["blank_aperture_median_diagonal_sigma_uJy"] = float(
        np.median(independent_ap_sigma)
    )
    metric["empirical_to_diagonal_sigma_ratio"] = (
        metric["blank_aperture_std_uJy"]
        / metric["blank_aperture_median_diagonal_sigma_uJy"]
    )
    output.mkdir(parents=True, exist_ok=True)
    title = "Roman commissioning  ·  Dataset M  ·  WFI01 / F146"
    triptych(
        output / "difference.png",
        control,
        clean,
        title,
        metric["blank_pixel_sigmaMAD_MJy_sr"],
    )
    triptych(
        output / "injection.png",
        fit,
        injected,
        title,
        metric["blank_pixel_sigmaMAD_MJy_sr"],
        xy,
    )
    report = {
        "dataset": manifest["source"],
        "inputs": records,
        "input_manifest_sha256": digest(manifest_path),
        "reference_ids": [p.name for p in paths[:-1]],
        "target_id": paths[-1].name,
        "reference_sky_levels_MJy_sr": levels.tolist(),
        "crop_origin_xy": list(grid.origin_xy),
        "shape_yx": [size, size],
        "exposures": [e.report for e in aligned],
        "star_checks": stars,
        "injection": injected.report["injection"],
        "photometry": metric,
        "output_pixel_area_range_sr": [
            float(grid.area_sr.min()),
            float(grid.area_sr.max()),
        ],
        "revision": subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True
        ).strip(),
        "python_version": sys.version.split()[0],
        "dependency_lock_sha256": digest(HERE / "run.py.lock"),
        "source_sha256": {
            p.name: digest(p)
            for p in (
                HERE / n
                for n in ["run.py", "align.py", "photometry.py", "plot.py"]
            )
        },
        "versions": {
            k: version(k)
            for k in [
                "roman-datamodels",
                "rad",
                "gwcs",
                "asdf",
                "astropy",
                "numpy",
                "scipy",
                "matplotlib",
            ]
        },
    }
    product = {
        "wcs": cropped_wcs(grid),
        "reference_origin_xy": list(grid.origin_xy),
        "unit": "MJy/sr",
        "variance_unit": "(MJy/sr)^2",
        "pixel_area_sr": grid.area_sr,
        "reference": reference,
        "reference_variance": refvar,
        "reference_coverage": coverage,
        "target": np.where(clean.usable, clean.image, np.nan),
        "matched_reference": control.matched,
        "difference": control.residual,
        "injected_target": np.where(injected.usable, injected.image, np.nan),
        "injected_difference": fit.residual,
        "diagonal_difference_variance": diagvar,
        "kernel": fit.kernel,
        "fit_mask": fit.fit_mask,
        "blank_sky_mask": sky,
        "dq_by_product": {
            p.name: dq_planes(e) for p, e in zip(paths, aligned, strict=True)
        },
        "reference_ids": report["reference_ids"],
        "target_id": report["target_id"],
    }
    science_path = output / "difference.asdf"
    # ASDF discovers extension history via a set. Give the same science
    # product a stable file checksum across fresh Python processes.
    with tempfile.TemporaryFile(dir=output) as stream:
        with asdf.AsdfFile(product) as af:
            af.write_to(stream)
        stream.seek(0)
        with asdf.open(stream) as af:
            af["history"]["extensions"].sort(
                key=lambda ext: ext["extension_uri"]
            )
            af.write_to(science_path)
    with asdf.open(science_path) as af:
        xx = np.array([0, size // 2, size - 1])
        yy = np.array([size - 1, size // 2, 0])
        sky_full = grid.wcs.pixel_to_world(
            xx + grid.origin_xy[0], yy + grid.origin_xy[1]
        )
        sky_cutout = af["wcs"].pixel_to_world(xx, yy)
        offset = float(sky_full.separation(sky_cutout).arcsec.max())
        if not np.isfinite(offset) or offset > 1e-5:
            raise ValueError(
                f"Serialized cutout WCS differs by {offset} arcsec"
            )
        report["serialized_wcs_max_offset_arcsec"] = offset
        cut_x, cut_y = af["wcs"].world_to_pixel(sky_full)
        inverse_error = float(np.max(np.hypot(cut_x - xx, cut_y - yy)))
        if not np.isfinite(inverse_error) or inverse_error > 0.01:
            raise ValueError(
                f"Serialized cutout WCS inverse error {inverse_error} px"
            )
        report["serialized_wcs_inverse_max_error_px"] = inverse_error
    (output / "measurements.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: metric[k]
                for k in [
                    "input_flux_uJy",
                    "recovered_flux_uJy",
                    "centroid_error_px",
                    "blank_pixel_sigmaMAD_MJy_sr",
                ]
            },
            indent=2,
        )
    )
    print(output.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".cache" / "cuphoton" / "roman-m-1018",
    )
    p.add_argument(
        "--output", type=Path, default=Path("roman-difference-output")
    )
    p.add_argument("--size", type=int, default=384)
    p.add_argument(
        "--center-xy",
        type=int,
        nargs=2,
        help="Center pixel on the first reference detector",
    )
    args = p.parse_args()
    run(
        HERE / "flight-manifest.json",
        args.data_dir,
        args.output,
        args.size,
        args.center_xy,
    )

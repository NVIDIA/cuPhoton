# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Align native Roman L2 cutouts in surface-brightness units with xRep."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from gwcs import WCS
from roman_datamodels import datamodels
from scipy.ndimage import maximum_filter, shift
from scipy.spatial import cKDTree

from cuphoton.xrep import (
    BBox,
    ReprojectionSpec,
    make_wcs_pair_transform_with_offset,
    prepare_reprojection,
    reproject_array,
    reproject_masked_array,
)


def solid_angle(wcs, x, y):
    """Pixel solid angle in sr from the GWCS sky-vector Jacobian."""

    def direction(x, y):
        sky = wcs.pixel_to_world(x, y)
        if not isinstance(sky, SkyCoord):
            raise ValueError("expected a two-dimensional celestial GWCS")
        v = sky.cartesian.xyz.value
        return np.moveaxis(v / np.linalg.norm(v, axis=0), 0, -1)

    dx = direction(x + 0.5, y) - direction(x - 0.5, y)
    dy = direction(x, y + 0.5) - direction(x, y - 0.5)
    area = np.linalg.norm(np.cross(dx, dy), axis=-1)
    if not np.all(np.isfinite(area) & (area > 0)):
        raise ValueError("invalid GWCS pixel solid angle")
    return area


@dataclass
class Grid:
    origin_xy: tuple[int, int]
    size: int
    wcs: WCS
    area_sr: np.ndarray
    reference: Path


def make_grid(reference_path, size=192, *, center_xy=None):
    """Use a zero-based cutout of the first reference as the sky grid."""

    with datamodels.open(reference_path, memmap=True) as model:
        height, width = model.data.shape
        if center_xy is None:
            center_xy = (width // 2, height // 2)
        x0, y0 = (int(c) - size // 2 for c in center_xy)
        if min(x0, y0) < 0 or x0 + size > width or y0 + size > height:
            raise ValueError("output grid extends outside the reference")
        wcs = model.meta.wcs
        y, x = np.indices((size, size))
        return Grid(
            (x0, y0),
            size,
            wcs,
            solid_angle(wcs, x + x0, y + y0),
            Path(reference_path),
        )


@dataclass
class Aligned:
    image: np.ndarray
    variance: np.ndarray
    usable: np.ndarray
    dq: np.ndarray
    dq2: np.ndarray | None
    native_dq: np.ndarray
    native_dq2: np.ndarray | None
    native_usable: np.ndarray
    native_image: np.ndarray
    origin_xy: tuple[int, int]
    mapping: Callable
    report: dict


def _native_planes(model, section):
    # The Roman ImageModel schema permits two units. The flux-step status
    # distinguishes them, just as in romancal.flux.apply_flux_correction.
    photom = model.meta.photometry
    flux_step = str(model.meta.cal_step.flux)
    if flux_step == "COMPLETE":
        native_unit = "MJy/sr"
        scale = 1.0
    elif flux_step in ("INCOMPLETE", "SKIPPED"):
        native_unit = "DN/s"
        scale = float(photom.conversion_megajanskys)
    else:
        raise ValueError(
            f"cannot determine L2 units for flux status {flux_step}"
        )
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"invalid surface brightness conversion {scale}")

    def crop(field):
        return np.array(getattr(model, field)[section], copy=True)

    data = crop("data").astype(float) * scale
    dq = crop("dq")
    dq2 = crop("dq2") if getattr(model, "dq2", None) is not None else None
    if any(
        a.dtype.kind != "u" or a.dtype.itemsize != 4
        for a in (dq, dq2)
        if a is not None
    ):
        raise ValueError("expected uint32 Roman DQ planes")
    err = crop("err").astype(float)
    var = np.zeros_like(data)
    usable = (dq == 0) & np.isfinite(data) & np.isfinite(err) & (err > 0)
    if dq2 is not None:
        usable &= dq2 == 0
    names = ("var_poisson", "var_rnoise", "var_flat")
    present = [
        name for name in names if getattr(model, name, None) is not None
    ]
    for name in present:
        component = crop(name).astype(float)
        usable &= np.isfinite(component) & (component >= 0)
        var += component
    err2 = np.square(err)
    full = len(present) == len(names)
    if full:
        usable &= var > 0
    if not usable.any():
        raise ValueError("empty native science mask")

    # ERR includes ALL components. With an incomplete set, use ERR² and
    # only test that the partial variance sum is a lower bound. Float16
    # storage permits roundoff in ERR and in each variance component.
    delta = var[usable] - err2[usable]
    residual = np.abs(delta) if full else np.maximum(delta, 0)
    if np.any(residual > 0.005 * err2[usable] + 2e-7):
        raise ValueError("native uncertainty planes disagree")
    if not full:
        var = err2
    report = {
        "flux_step": flux_step,
        "native_unit": native_unit,
        "native_variance_unit": f"({native_unit})^2",
        "photometry_conversion_megajanskys": photom.conversion_megajanskys,
        "scale_to_MJy_sr": scale,
        "variance_scale": scale**2,
        "nominal_pixel_area_sr": float(photom.pixel_area),
        "variance_source": "sum of components" if full else "err squared",
        "variance_components_present": present,
        "variance_check": "equality"
        if full
        else "partial sum <= err squared",
        "variance_check_max_relative_violation": float(
            np.max(residual / err2[usable])
        ),
        "native_dq_nonzero": int(np.count_nonzero(dq)),
        "native_dq2_nonzero": None
        if dq2 is None
        else int(np.count_nonzero(dq2)),
        "native_usable_fraction": float(usable.mean()),
    }
    return data, var * scale**2, dq, dq2, usable, report


def _empirical_psf(data, usable, wcs, origin):
    """Extract a finite, nonnegative pixelized PSF from an isolated star."""

    stars = _star_catalog(data, usable)
    for star in stars:
        # All candidates are independent detections on this native detector.
        distances = np.linalg.norm(stars - star, axis=1)
        if np.any((distances > 0) & (distances < 12)):
            continue
        cx, cy = np.rint(star).astype(int)
        if (
            min(cx, cy) < 10
            or cx + 10 >= data.shape[1]
            or cy + 10 >= data.shape[0]
        ):
            continue
        y, x = np.mgrid[cy - 10 : cy + 11, cx - 10 : cx + 11]
        r = np.hypot(x - star[0], y - star[1])
        aperture, annulus = r <= 6, (r >= 8) & (r <= 10)
        ok = usable[y, x]
        if not np.all(ok[aperture]) or np.count_nonzero(ok & annulus) < 50:
            continue
        sky = np.median(data[y, x][annulus & ok])
        sb = np.where(aperture, np.maximum(data[y, x] - sky, 0.0), 0)
        area = solid_angle(wcs, x + origin[0], y + origin[1])
        profile = sb * area
        profile /= profile.sum()
        dy, dx = y - cy, x - cx
        centroid = np.array([(profile * dx).sum(), (profile * dy).sum()])
        if np.hypot(*centroid) < 1.5:
            donor = (np.array([cx, cy]) + centroid + origin).tolist()
            return profile, centroid, donor
    raise ValueError("no isolated unflagged star for empirical PSF")


def _inject(data, usable, wcs, origin, center, flux_ujy):
    """Shift and scale a finite empirical F146 PSF on the native detector."""

    if not np.isfinite(flux_ujy) or flux_ujy <= 0:
        raise ValueError("expected positive finite source flux")
    profile, centroid, donor = _empirical_psf(data, usable, wcs, origin)
    xx, yy = center - origin
    r = profile.shape[0] // 2
    x = np.arange(round(xx) - r, round(xx) + r + 1)
    y = np.arange(round(yy) - r, round(yy) + r + 1)
    if (
        min(x[0], y[0]) < 0
        or x[-1] >= data.shape[1]
        or y[-1] >= data.shape[0]
    ):
        raise ValueError("injection stamp extends outside native cutout")
    shift_xy = np.array([xx - round(xx), yy - round(yy)]) - centroid
    profile = shift(profile, shift_xy[::-1], order=1, prefilter=False)
    profile /= profile.sum()
    if np.any((profile > 0) & ~usable[np.ix_(y, x)]):
        raise ValueError("nonzero injection footprint overlaps bad pixels")
    fx, fy = np.meshgrid(x + origin[0], y + origin[1])
    area = solid_angle(wcs, fx, fy)
    increment = flux_ujy * profile / (1e12 * area)
    data[np.ix_(y, x)] += increment
    measured = [(profile * fx).sum(), (profile * fy).sum()]
    return {
        "full_native_xy": center.tolist(),
        "native_crop_xy": [float(xx), float(yy)],
        "flux_uJy": float(np.sum(increment * area) * 1e12),
        "template": "native empirical PSF, positive sky-subtracted core",
        "template_native_xy": donor,
        "template_radius_px": 6,
        "template_shift_interp": "bilinear",
        "native_stamp_centroid_xy": [float(c) for c in measured],
        "native_stamp_radius_px": float(
            np.hypot(fx - center[0], fy - center[1])[profile > 0].max()
        ),
        "source_shot_noise_added": False,
    }


def align(path, grid, *, injection=None):
    """Align a detector crop. Optional injection is (x, y, µJy)."""

    with datamodels.open(path, memmap=True) as model:
        if not isinstance(model, datamodels.ImageModel):
            raise ValueError(f"expected a Roman L2 ImageModel in {path}")
        source_wcs = model.meta.wcs
        mapping = make_wcs_pair_transform_with_offset(
            grid.wcs, source_wcs, offset=grid.origin_xy
        )
        if grid.reference.samefile(path):
            # Identity is exact on its own detector. Floating-point GWCS
            # inversion otherwise gives spurious support in adjacent DQ taps.
            def mapping(coords):
                return np.asarray(coords) + grid.origin_xy

        n = grid.size
        q = np.unique(np.linspace(0, n - 1, 11, dtype=int))
        qx, qy = np.meshgrid(q, q)
        samples = np.column_stack((qx.ravel(), qy.ravel()))
        mx, my = mapping(samples).T
        # Pad the native bounding box beyond the interpolation support and
        # require complete coverage rather than renormalizing at a crop edge.
        height, width = model.data.shape
        x0, y0 = np.floor([mx.min(), my.min()]).astype(int) - 3
        x1, y1 = np.ceil([mx.max(), my.max()]).astype(int) + 4
        origin = (int(x0), int(y0))
        if min(origin) < 0 or x1 > width or y1 > height:
            raise ValueError(
                f"sky cutout does not fit within {Path(path).name}"
            )

        data, var, dq, dq2, usable, report = _native_planes(
            model, np.s_[y0:y1, x0:x1]
        )
        spec = ReprojectionSpec(
            mapping=mapping,
            output_bbox=BBox(0, 0, n, n),
            source_origin=origin,
            interpolation="bilinear",
            mapping_grid_step=8,
            area_scaling=False,
            invalid_mask_value=0,
        )
        prepared = prepare_reprojection(spec, source_shape=data.shape)
        if not np.all(prepared.valid):
            raise ValueError("incomplete source coverage")
        # Independent low-level direct transforms evaluate check points, most
        # between xRep's grid nodes. Compare against the actual prepared map.
        world = grid.wcs(*(samples + grid.origin_xy).T)
        direct = np.column_stack(source_wcs.invert(*world))
        sx, sy = samples.T
        actual = (
            np.column_stack(
                (prepared.x_local[sy, sx], prepared.y_local[sy, sx])
            )
            + origin
        )
        mapping_error = np.linalg.norm(actual - direct, axis=1)
        if (
            not np.all(np.isfinite(mapping_error))
            or mapping_error.max() > 0.01
        ):
            raise ValueError(
                f"direct GWCS mismatch {mapping_error.max():g} pixels"
            )
        local_area = solid_angle(source_wcs, *direct.T)
        nominal = report["nominal_pixel_area_sr"]
        if not np.all(
            (local_area / nominal > 0.5) & (local_area / nominal < 2)
        ):
            raise ValueError(
                f"nominal pixel area {nominal} inconsistent with GWCS"
            )
        ratio = grid.area_sr[sy, sx] / local_area
        area_error = np.abs(prepared.relative_area[sy, sx] / ratio - 1)
        if not np.all(np.isfinite(area_error)) or area_error.max() > 0.01:
            raise ValueError(
                "xRep area inconsistent with direct GWCS solid angles"
            )

        if injection is not None:
            out_x, out_y, flux_ujy = injection
            center = mapping(np.array([[out_x, out_y]]))[0]
            report["injection"] = _inject(
                data, usable, source_wcs, origin, center, flux_ujy
            )

        # Pack the two independent uint32 planes for one exact kernel-support
        # OR in xRep. Numeric invalidity travels through NaNs in active taps.
        packed = dq.astype(np.uint64)
        if dq2 is not None:
            packed |= dq2.astype(np.uint64) << 32
        result = reproject_masked_array(
            np.where(usable, data, np.nan),
            np.where(usable, var, np.nan),
            packed,
            spec,
            backend="cpu",
            prepared=prepared,
        )
        good = (
            (result.mask == 0)
            & np.isfinite(result.image)
            & np.isfinite(result.variance)
            & (result.variance > 0)
        )
        # Test the actual science resampling on a spatially constant sky and
        # the propagated variance against an independent four-pixel sum.
        flat = reproject_array(np.ones_like(data), spec, backend="cpu").image
        flat_error = float(np.max(np.abs(flat - 1.0)))
        if not np.isfinite(flat_error) or flat_error > 1e-12:
            raise ValueError("constant surface brightness changed under xRep")
        measured_y, measured_x = np.where(good)
        if not len(measured_y):
            raise ValueError("empty aligned image")
        samples_idx = np.linspace(0, len(measured_y) - 1, 32, dtype=int)
        j, i = measured_y[samples_idx], measured_x[samples_idx]
        ax, ay = prepared.x_local[j, i], prepared.y_local[j, i]
        ix, iy = np.floor(ax).astype(int), np.floor(ay).astype(int)
        dx, dy = ax - ix, ay - iy
        vmanual = np.zeros_like(ax)
        for ky, wy in enumerate((1 - dy, dy)):
            for kx, wx in enumerate((1 - dx, dx)):
                weight = wx * wy
                vmanual += np.where(
                    weight > 0, weight**2 * var[iy + ky, ix + kx], 0
                )
        var_error = float(np.max(np.abs(vmanual / result.variance[j, i] - 1)))
        if not np.isfinite(var_error) or var_error > 1e-12:
            raise ValueError("xRep variance fails squared-weight check")
        back = np.column_stack(grid.wcs.invert(*source_wcs(*actual.T)))
        roundtrip = np.linalg.norm(back - grid.origin_xy - samples, axis=1)
        if not np.all(np.isfinite(roundtrip)) or np.max(roundtrip) > 0.01:
            raise ValueError("inverse GWCS round trip exceeded 0.01 pixel")
        report.update(
            product=Path(path).name,
            product_type=str(model.meta.product_type),
            program=str(model.meta.observation.program),
            visit_id=str(model.meta.observation.visit_id),
            start_time=str(model.meta.exposure.start_time.isot),
            detector=str(model.meta.instrument.detector),
            optical_element=str(model.meta.instrument.optical_element),
            output_origin_xy=list(grid.origin_xy),
            native_origin_xy=list(origin),
            native_shape_yx=list(data.shape),
            aligned_usable_fraction=float(good.mean()),
            gwcs_samples=len(samples),
            gwcs_roundtrip_max_error_px=float(np.max(roundtrip)),
            constant_sky_max_abs_error=flat_error,
            variance_squared_weights_max_relative=var_error,
            gwcs_max_error_px=float(mapping_error.max()),
            sample_source_solid_angle_sr=[
                float(local_area.min()),
                float(local_area.max()),
            ],
            gwcs_area_ratio_vs_xrep_max_relative=float(area_error.max()),
            interpolation="bilinear",
            area_scaling=False,
            variance_propagation="squared normalized weights; diagonal only",
        )
        return Aligned(
            result.image,
            result.variance,
            good,
            result.mask.astype(np.uint32),
            None if dq2 is None else (result.mask >> 32).astype(np.uint32),
            dq,
            dq2,
            usable,
            data,
            origin,
            mapping,
            report,
        )


def _star_catalog(image, usable):
    """Detect isolated peaks and measure local sky-subtracted centroids."""

    signal = np.where(usable, image, -np.inf)
    sky = np.median(image[usable])
    noise = 1.4826 * np.median(np.abs(image[usable] - sky))
    peaks = np.argwhere(
        (signal == maximum_filter(signal, size=11))
        & (signal > sky + 8 * noise)
    )
    peaks = sorted(peaks, key=lambda p: -signal[tuple(p)])
    stars = []
    for y, x in peaks:
        if (
            min(x, y) < 5
            or x + 5 >= image.shape[1]
            or y + 5 >= image.shape[0]
        ):
            continue
        stamp = image[y - 5 : y + 6, x - 5 : x + 6]
        ok = usable[y - 5 : y + 6, x - 5 : x + 6]
        dy, dx = np.mgrid[-5:6, -5:6]
        rr = np.hypot(dx, dy)
        aperture, annulus = rr <= 3.5, (rr >= 4.5) & (rr <= 5.5)
        if not np.all(ok[aperture]) or np.count_nonzero(ok & annulus) < 15:
            continue
        flux = np.where(aperture, stamp - np.median(stamp[ok & annulus]), 0.0)
        total = flux.sum()
        if total < 1.3 * flux[5, 5] or total < 15 * noise * np.sqrt(
            aperture.sum()
        ):
            continue
        stars.append(
            (x + (dx * flux).sum() / total, y + (dy * flux).sum() / total)
        )
    return np.array(stars).reshape(-1, 2)


def check_stars(reference, source):
    """Compare reference centroids with independent native detections."""

    refs = _star_catalog(reference.image, reference.usable)
    native = (
        _star_catalog(source.native_image, source.native_usable)
        + source.origin_xy
    )
    if not (len(refs) and len(native)):
        raise ValueError(
            f"no stars for GWCS check in {source.report['product']}"
        )
    predicted = source.mapping(refs)
    distances, indexes = cKDTree(native).query(predicted)
    _, reverse = cKDTree(predicted).query(native)
    within = (distances < 3.0) & (reverse[indexes] == np.arange(len(refs)))
    nmatched = int(np.sum(within))
    if nmatched < 3 or nmatched < 0.5 * min(len(refs), len(native)):
        raise ValueError(
            f"{nmatched} matches for {len(refs)} reference stars "
            f"and {len(native)} native stars"
        )
    separation = distances[within]
    if np.median(separation) > 0.5:
        raise ValueError(
            f"median native star error {np.median(separation):g} pixels"
        )
    return {
        "reference_stars": len(refs),
        "native_stars": len(native),
        "matched": nmatched,
        "search_radius_px": 3.0,
        "median_native_error_px": float(np.median(separation)),
        "p90_native_error_px": float(np.percentile(separation, 90)),
        "max_native_error_px": float(np.max(separation)),
        "reference_output_xy": refs[within].tolist(),
        "predicted_full_native_xy": predicted[within].tolist(),
        "measured_full_native_xy": native[indexes[within]].tolist(),
    }

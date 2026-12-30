# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""CuPy backend implementation.

Wraps the validated CuPy Lanczos kernel in ``_cupy_kernels`` behind xRep's
backend interface, consuming the same ``PreparedReprojection`` coordinate and
area arrays as the CPU and Torch backends.
"""

from __future__ import annotations

import functools
import os

import numpy as np

from ..geometry import (
    DeviceReprojectionResult,
    ReprojectionResult,
    ReprojectionSpec,
)
from ..mapping import PreparedReprojection


class CupyBackend:
    """CuPy-backed interpolation backend."""

    name = "cupy"

    def is_available(self) -> bool:
        try:
            import cupy as cp

            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False

    def reproject(
        self,
        source: np.ndarray,
        prepared: PreparedReprojection,
        spec: ReprojectionSpec,
        *,
        source_mask: np.ndarray | None = None,
    ) -> ReprojectionResult:
        import cupy as cp

        device_result = self.reproject_device(
            source,
            prepared,
            spec,
            source_mask=source_mask,
        )

        return ReprojectionResult(
            image=cp.asnumpy(device_result.image),
            mask=(
                cp.asnumpy(device_result.mask)
                if device_result.mask is not None
                else None
            ),
            bbox=device_result.bbox,
            backend=device_result.backend,
            interpolation=device_result.interpolation,
            metadata=device_result.metadata,
        )

    def reproject_device(
        self,
        source,
        prepared: PreparedReprojection,
        spec: ReprojectionSpec,
        *,
        source_mask=None,
        source_variance=None,
        variance_fill_value: float = float("nan"),
    ) -> DeviceReprojectionResult:
        import cupy as cp

        from ._cupy_kernels import (
            _validate_2d_nonempty_array,
            propagate_mask_or_cupy_raw,
            reproject_lanczos3_cupy_raw,
            reproject_with_variance_cupy,
            sample_bilinear_cupy,
            sample_lanczos_cupy,
        )

        source_shape, lanczos_a, two_a = _validate_reproject_inputs(
            source,
            "source",
            prepared,
            spec,
            require_valid_area=True,
        )
        if source_mask is not None:
            mask_shape = _validate_2d_nonempty_array(
                source_mask, "source_mask"
            )
            if mask_shape != source_shape:
                raise ValueError("source_mask shape must match source shape")
        if source_variance is not None:
            if (
                getattr(source_variance, "ndim", None) != 2
                or tuple(int(dim) for dim in source_variance.shape)
                != source_shape
            ):
                raise ValueError(
                    "source_variance shape must match source shape"
                )

        src = cp.asarray(source, dtype=cp.float64)
        x = cp.asarray(prepared.x_local, dtype=cp.float64)
        y = cp.asarray(prepared.y_local, dtype=cp.float64)
        valid = cp.asarray(prepared.valid, dtype=cp.bool_)
        area = cp.asarray(prepared.relative_area, dtype=cp.float64)

        lanczos_kernel = _resolve_lanczos_kernel(spec)

        variance = None
        if source_variance is not None:
            sampled, variance = reproject_with_variance_cupy(
                src,
                cp.asarray(source_variance, dtype=cp.float64),
                x,
                y,
                valid,
                area,
                interpolation=spec.interpolation,
                lanczos_a=lanczos_a,
                two_a_footprint=two_a,
                lanczos3_specialized=lanczos_kernel == "raw",
                area_scaling=spec.area_scaling,
                fill_value=spec.fill_value,
                variance_fill_value=variance_fill_value,
            )
        elif spec.interpolation == "bilinear":
            sampled = sample_bilinear_cupy(
                src, x, y, fill_value=spec.fill_value
            )
        elif lanczos_kernel == "raw":
            sampled = reproject_lanczos3_cupy_raw(
                src,
                x,
                y,
                valid,
                area,
                area_scaling=spec.area_scaling,
                fill_value=spec.fill_value,
            )
        else:
            sampled = sample_lanczos_cupy(
                src,
                x,
                y,
                a=lanczos_a,
                two_a_footprint=two_a,
            )

        if source_variance is None and lanczos_kernel != "raw":
            if spec.area_scaling:
                sampled = sampled * area
            sampled = cp.where(valid, sampled, spec.fill_value)

        if source_mask is not None:
            mask = propagate_mask_or_cupy_raw(
                cp.asarray(source_mask),
                x,
                y,
                invalid_mask_value=spec.invalid_mask_value,
            )
        else:
            mask = ~valid

        metadata = {
            "area_scaling": spec.area_scaling,
            "mapping_grid_step": spec.mapping_grid_step,
            "device": _device_name(cp.cuda.runtime.getDevice()),
            "lanczos_kernel": lanczos_kernel,
            "result_location": "device",
        }
        if variance is not None:
            metadata.update(
                {
                    "variance_propagation": "diagonal",
                    "variance_covariance_propagated": False,
                    "variance_area_scaling_power": (
                        2 if spec.area_scaling else 0
                    ),
                }
            )

        return DeviceReprojectionResult(
            image=sampled,
            mask=mask,
            bbox=spec.output_bbox,
            backend=self.name,
            interpolation=spec.interpolation,
            metadata=metadata,
            variance=variance,
        )

    def reproject_mask(
        self,
        source_mask: np.ndarray,
        prepared: PreparedReprojection,
        spec: ReprojectionSpec,
    ) -> np.ndarray:
        """Propagate every mask bit contributing to the selected kernel."""

        import cupy as cp

        from ._cupy_kernels import propagate_mask_or_cupy

        _, lanczos_a, two_a = _validate_reproject_inputs(
            source_mask,
            "source_mask",
            prepared,
            spec,
            require_valid_area=False,
        )
        x = cp.asarray(prepared.x_local, dtype=cp.float64)
        y = cp.asarray(prepared.y_local, dtype=cp.float64)

        mask = propagate_mask_or_cupy(
            cp.asarray(source_mask),
            x,
            y,
            interpolation=spec.interpolation,
            lanczos_a=lanczos_a,
            two_a_footprint=two_a,
            invalid_mask_value=spec.invalid_mask_value,
        )
        return cp.asnumpy(mask)

    def reproject_variance(
        self,
        source_variance: np.ndarray,
        prepared: PreparedReprojection,
        spec: ReprojectionSpec,
        *,
        variance_fill_value: float = float("nan"),
    ) -> np.ndarray:
        """Propagate a diagonal source variance plane."""

        import cupy as cp

        from ._cupy_kernels import reproject_with_variance_cupy

        _, lanczos_a, two_a = _validate_reproject_inputs(
            source_variance,
            "variance",
            prepared,
            spec,
            require_valid_area=True,
        )

        # The image half of the fused kernel is discarded; it takes the
        # image fill so a swapped return would not pass as a variance.
        variance = cp.asarray(source_variance, dtype=cp.float64)
        x = cp.asarray(prepared.x_local, dtype=cp.float64)
        y = cp.asarray(prepared.y_local, dtype=cp.float64)
        valid = cp.asarray(prepared.valid, dtype=cp.bool_)
        area = cp.asarray(prepared.relative_area, dtype=cp.float64)
        _, sampled = reproject_with_variance_cupy(
            variance,
            variance,
            x,
            y,
            valid,
            area,
            interpolation=spec.interpolation,
            lanczos_a=lanczos_a,
            two_a_footprint=two_a,
            lanczos3_specialized=_resolve_lanczos_kernel(spec) == "raw",
            area_scaling=spec.area_scaling,
            fill_value=spec.fill_value,
            variance_fill_value=variance_fill_value,
        )
        return cp.asnumpy(sampled)


def _validate_reproject_inputs(
    primary,
    primary_name: str,
    prepared: PreparedReprojection,
    spec: ReprojectionSpec,
    *,
    require_valid_area: bool,
) -> tuple[tuple[int, int], int, bool]:
    """Validate primary plane, spec, and prepared planes before GPU upload."""

    from ._cupy_kernels import (
        _validate_2d_nonempty_array,
        _validate_lanczos_window,
        _validate_mapping_planes,
    )

    primary_shape = _validate_2d_nonempty_array(primary, primary_name)
    if spec.interpolation not in {"bilinear", "lanczos3"}:
        raise ValueError("interpolation must be 'bilinear' or 'lanczos3'")
    if spec.interpolation == "lanczos3":
        lanczos_a, two_a = _validate_lanczos_window(
            spec.lanczos_a, spec.two_a_footprint
        )
    else:
        lanczos_a = spec.lanczos_a
        two_a = bool(spec.two_a_footprint)
    _validate_mapping_planes(
        prepared.x_local,
        prepared.y_local,
        prepared.valid if require_valid_area else None,
        prepared.relative_area if require_valid_area else None,
    )
    return primary_shape, lanczos_a, two_a


@functools.cache
def _device_name(device_id: int) -> str:
    import cupy as cp

    properties = cp.cuda.runtime.getDeviceProperties(device_id)
    return properties["name"].decode()


def _resolve_lanczos_kernel(spec: ReprojectionSpec) -> str | None:
    """Return the Lanczos kernel variant for ``spec``, ``None`` for bilinear.

    The compile-time ``raw`` variant covers only ``lanczos_a=3`` with the
    two-radius footprint; other kernels fall back to ``elementwise``.
    """

    if spec.interpolation != "lanczos3":
        return None
    variant = _lanczos_kernel_variant()
    specialized = spec.lanczos_a == 3 and spec.two_a_footprint
    if variant == "raw" and not specialized:
        return "elementwise"
    return variant


def _lanczos_kernel_variant() -> str:
    value = os.environ.get(
        "CUPHOTON_XREP_CUPY_LANCZOS_KERNEL",
        "elementwise",
    ).strip()
    if value not in {"elementwise", "raw"}:
        raise ValueError(
            "CUPHOTON_XREP_CUPY_LANCZOS_KERNEL must be 'elementwise' or 'raw'"
        )
    return value

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Owned reference images and their separable FP64 design planes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from cuphoton.core._native_imaging import asarray, extension

if TYPE_CHECKING:
    from .ois import BasisTerm, GaussianBasisComponent


@dataclass(frozen=True, eq=False)
class PreparedConstantKernelReference:
    """Device snapshot of a reference and its Gaussian-polynomial projections.

    Preparation completes on the calling stream. The object can subsequently
    serve simultaneous solves on different streams on the same device. Its
    lifetime owns the image, basis, and projection buffers. Construct it with
    :func:`prepare_constant_kernel_reference`.
    """

    components: tuple[GaussianBasisComponent, ...]
    kernel_shape: tuple[int, int]
    flux_conserve: bool
    flux_reference_index: int
    device_id: int
    _reference: Any = field(repr=False)
    _basis: Any = field(repr=False)
    _planes: Any = field(repr=False)
    _terms: tuple[BasisTerm, ...] = field(repr=False)

    @property
    def nbytes(self) -> int:
        """Return the live device bytes owned by this reference."""
        return (
            self._reference.nbytes + self._basis.nbytes + self._planes.nbytes
        )


def _copy_native_array(value: Any) -> Any:
    """Copy device storage on the active stream without compiling a kernel."""
    import cupy as cp

    copied = cp.empty(value.shape, dtype=value.dtype)
    extension().copy_array(value, copied, cp.cuda.get_current_stream().ptr)
    return copied


def _projection_filters(
    kernel_shape: tuple[int, int],
    terms: Sequence[BasisTerm],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Factor each raw kernel while sharing identical horizontal filters."""
    height, width = kernel_shape
    x = np.arange(width, dtype=np.float64) - width // 2
    y = np.arange(height, dtype=np.float64) - height // 2
    indices: dict[tuple[float, int], int] = {}
    x_filters: list[np.ndarray] = []
    y_filters = []
    mapping = []
    for term in terms:
        sigma = term.sigma
        key = (sigma, term.poly_u_degree)
        if key not in indices:
            indices[key] = len(x_filters)
            x_filters.append(
                np.exp(-(x**2) / (2 * sigma**2)) * x**term.poly_u_degree
            )
        mapping.append(indices[key])
        y_filters.append(
            np.exp(-(y**2) / (2 * sigma**2)) * y**term.poly_v_degree
        )
    return (
        np.stack(x_filters),
        np.stack(y_filters),
        np.array(mapping, dtype=np.int32),
    )


def prepare_constant_kernel_reference(
    reference: Any,
    components: Sequence[GaussianBasisComponent],
    *,
    kernel_shape: tuple[int, int] = (15, 15),
    flux_conserve: bool = False,
    flux_reference_index: int = 0,
    tile_width: int = 128,
    projection: Literal["separable", "dense"] = "separable",
) -> PreparedConstantKernelReference:
    """Snapshot a 2D reference and project all basis terms on the active GPU.

    Supply the returned object as the reference to either constant-kernel
    solver with the same basis arguments and ``backend="native"``. Each
    exposure supplies its own target, variance, fit mask and background.
    Mutations of the original reference after this call do not affect fits.
    Select ``projection="dense"`` to prepare planes with the native patch
    gather and FP64 GEMM. The default uses separable FP64 line filters.
    """
    import cupy as cp

    from .ois import _build_raw_basis_kernels, build_gaussian_polynomial_basis

    if projection not in ("dense", "separable"):
        raise ValueError("projection must be dense or separable")
    if tile_width not in (32, 64, 128, 256):
        raise ValueError("tile_width must be 32, 64, 128 or 256")
    families = tuple(components)
    basis, terms = build_gaussian_polynomial_basis(
        kernel_shape,
        families,
        flux_conserve=flux_conserve,
        flux_reference_index=flux_reference_index,
    )
    if isinstance(reference, cp.ndarray):
        reference_array = asarray(reference, np.float64)
        if reference_array is reference:
            reference_array = _copy_native_array(reference_array)
    else:
        # CuPy can alias NumPy storage when unified memory is enabled. A
        # prepared fit must keep its image consistent with the cached planes.
        host = np.asarray(reference, dtype=np.float64, order="C")
        reference_array = cp.empty(host.shape, dtype=np.float64)
        reference_array.set(host)
    if reference_array.ndim != 2:
        raise ValueError("reference must be a 2D array")
    if 1 in kernel_shape:
        raise ValueError(
            "native xPois requires both kernel dimensions greater than one"
        )
    if any(
        k > n
        for k, n in zip(kernel_shape, reference_array.shape, strict=True)
    ):
        raise ValueError(
            "kernel_shape leaves no valid interior pixels to fit"
        )
    shape = reference_array.shape
    planes = cp.empty((len(terms), *shape), dtype=cp.float64)
    device_basis = asarray(basis)
    if projection == "dense":
        extension().project_dense_reference(
            reference_array,
            device_basis,
            planes,
            cp.cuda.get_current_stream().ptr,
        )
    else:
        x, y, mapping = _projection_filters(kernel_shape, terms)
        sums = None
        if flux_conserve:
            raw, _ = _build_raw_basis_kernels(kernel_shape, families)
            order = [
                flux_reference_index,
                *(i for i in range(len(raw)) if i != flux_reference_index),
            ]
            sums = asarray(raw.sum(axis=(1, 2))[order])
        scratch = cp.empty((len(x), *shape), dtype=cp.float64)
        extension().project_constant_reference(
            reference_array,
            asarray(x),
            asarray(y),
            asarray(mapping),
            sums,
            scratch,
            planes,
            tile_width,
            cp.cuda.get_current_stream().ptr,
        )
    return PreparedConstantKernelReference(
        families,
        (kernel_shape[0], kernel_shape[1]),
        bool(flux_conserve),
        flux_reference_index,
        reference_array.device.id,
        reference_array,
        device_basis,
        planes,
        terms,
    )

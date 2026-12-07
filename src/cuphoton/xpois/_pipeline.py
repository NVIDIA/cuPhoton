# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Bounded host-to-host execution of native constant-kernel fits."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass
from threading import Lock
from time import perf_counter

import numpy as np

from ._reference import PreparedConstantKernelReference
from .ois import ConstantKernelFitResult, solve_constant_kernel_device


@dataclass(frozen=True, slots=True)
class ExposureResult:
    """Complete host result with service and ordered delivery latencies.

    Both times start before staging the input. Service ends when all host
    outputs are ready. Delivery includes waiting for earlier exposures and
    any time the caller spends between requests for the next result.
    """

    index: int
    result: ConstantKernelFitResult
    latency_ms: float
    delivery_latency_ms: float


class ExposureFitError(RuntimeError):
    """An exposure failed during staging, fitting or delivery."""

    def __init__(self, index):
        self.index = index
        super().__init__(f"constant-kernel fit failed for exposure {index}")


class _Slot:
    def __init__(self, cp, device):
        self.cp = cp
        self.device = device
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.buffers = {}

    def buffer(self, name, array):
        buf = self.buffers.get(name)
        if (
            buf is None
            or buf.dtype != array.dtype
            or buf.shape != array.shape
        ):
            ptr = self.cp.cuda.alloc_pinned_memory(max(array.nbytes, 1))
            buf = np.ndarray(array.shape, array.dtype, buffer=ptr)
            self.buffers[name] = buf
        return buf

    def submit(self, index, exposure, reference, components, options):
        start = perf_counter()
        try:
            target, variance, mask = exposure
            inputs = []
            for name, value in (
                ("target", target),
                ("variance", variance),
                ("mask", mask),
            ):
                if value is None:
                    inputs.append(None)
                else:
                    arr = np.asarray(value)
                    if arr.dtype.kind not in "buif":
                        raise ValueError(
                            f"{name} must be a real numeric array"
                        )
                    buf = self.buffer(name, arr)
                    np.copyto(buf, arr)
                    inputs.append(buf)
        except Exception as exc:
            raise ExposureFitError(index) from exc
        return self.worker.submit(
            self.fit, index, start, inputs, reference, components, options
        )

    def fit(self, index, start, inputs, reference, components, options):
        cp = self.cp
        with cp.cuda.Device(self.device), self.stream:
            try:
                target, variance, mask = inputs
                device_fit = solve_constant_kernel_device(
                    reference,
                    target,
                    components,
                    variance=variance,
                    fit_mask=mask,
                    backend="native",
                    **options,
                )
                staged = {}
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
                    src = getattr(device_fit, name)
                    out = self.buffer(name, src)
                    src.get(out=out, stream=self.stream, blocking=False)
                    staged[name] = out
                self.stream.synchronize()
                result = ConstantKernelFitResult(
                    **{name: arr.copy() for name, arr in staged.items()},
                    basis_terms=device_fit.basis_terms,
                    chi2=device_fit.chi2,
                    dof=device_fit.dof,
                    fit_pixel_count=device_fit.fit_pixel_count,
                    flux_conserve=device_fit.flux_conserve,
                    backend=device_fit.backend,
                )
                return index, result, start, perf_counter()
            except Exception as exc:
                # A failed launch can leave earlier transfers in flight.
                try:
                    self.stream.synchronize()
                except Exception as drain_error:
                    exc.add_note(f"stream cleanup also failed: {drain_error}")
                raise ExposureFitError(index) from exc


class ConstantKernelPipeline:
    """Fit host exposures on private streams and yield results in input order.

    Pass triples of (target, variance, fit_mask) to solve(). Each triple is
    snapshotted before requesting the next one, so an input iterator may reuse
    its buffers. Slot-local pinned staging is bounded by depth. Each returned
    image owns NumPy storage and survives slot reuse and context exit.

    The host reference is snapshotted at construction. A prepared reference
    can be passed in its place. The context retains its device buffers.
    Call from the device on which the reference was prepared. One iterator
    per context can run at a time. Closing a partial iterator drains its work.
    """

    def __init__(
        self,
        reference,
        components,
        *,
        depth=1,
        prepared=None,
        projection="dense",
        tile_width=128,
        kernel_shape=(15, 15),
        background_degree=0,
        flux_conserve=False,
        flux_reference_index=0,
    ):
        if type(depth) is not int or depth < 1:
            raise ValueError("depth must be a positive integer")
        if projection not in ("dense", "separable"):
            raise ValueError("projection must be dense or separable")
        self.depth = depth
        if prepared is None and isinstance(
            reference, PreparedConstantKernelReference
        ):
            prepared = reference
        self.reference = (
            np.array(reference, dtype=np.float64, order="C", copy=True)
            if prepared is None
            else prepared
        )
        self.components = tuple(components)
        self.options = dict(
            kernel_shape=kernel_shape,
            background_degree=background_degree,
            flux_conserve=flux_conserve,
            flux_reference_index=flux_reference_index,
        )
        if projection == "separable":
            self.options.update(projection=projection, tile_width=tile_width)
        self.slots = []
        self._active = Lock()

    def __enter__(self):
        import cupy as cp

        if self.slots:
            raise RuntimeError("pipeline is already open")
        device = cp.cuda.runtime.getDevice()
        try:
            for _ in range(self.depth):
                self.slots.append(_Slot(cp, device))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *exc):
        for slot in self.slots:
            slot.worker.shutdown(wait=True)
        self.slots.clear()

    def solve(self, exposures):
        """Yield ordered results with at most depth exposures in flight."""
        if not self.slots or not self._active.acquire(blocking=False):
            raise RuntimeError(
                "solve requires an open pipeline with no active iterator"
            )
        pending = deque()
        try:
            source = enumerate(exposures)

            def admit(slot):
                item = next(source, None)
                if item is not None:
                    pending.append(
                        (
                            slot,
                            slot.submit(
                                *item,
                                self.reference,
                                self.components,
                                self.options,
                            ),
                        )
                    )

            for slot in self.slots:
                admit(slot)
            while pending:
                slot, future = pending[0]
                index, result, start, ready = future.result()
                pending.popleft()
                yield ExposureResult(
                    index,
                    result,
                    (ready - start) * 1000,
                    (perf_counter() - start) * 1000,
                )
                if not self.slots:
                    raise RuntimeError("pipeline closed during iteration")
                admit(slot)
        finally:
            wait([future for _, future in pending])
            self._active.release()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Batched QR and a small SVD for the detector P2 benchmark."""

import ctypes
from collections import Counter
from pathlib import Path


class BatchedQR:
    """Solve narrow groups in FP64 with cuBLAS and cuSOLVER on Linux."""

    def __init__(self, cp, reference, rank_guard):
        self.reference = reference
        self.rank_guard = rank_guard
        self.groups = []
        # Use the CUDA 13 cuBLAS already selected by CuPy. Environments can
        # contain different toolkit and Python-package copies of the library.
        cp.cuda.device.get_cublas_handle()
        libraries = {
            line.split()[-1]
            for line in Path("/proc/self/maps").read_text().splitlines()
            if "/libcublas.so.13" in line
        }
        if len(libraries) != 1:
            raise RuntimeError("cannot identify CuPy's loaded cuBLAS 13")
        self.library = ctypes.CDLL(libraries.pop())
        integer = ctypes.c_int
        pointer = ctypes.c_void_p
        self.library.cublasSetStream_v2.argtypes = [pointer, pointer]
        self.library.cublasSetStream_v2.restype = integer
        self.library.cublasDgeqrfBatched.argtypes = [
            pointer,
            integer,
            integer,
            pointer,
            integer,
            pointer,
            ctypes.POINTER(integer),
            integer,
        ]
        self.library.cublasDgeqrfBatched.restype = integer

    def __call__(self, cp, designs, signals, rcond):
        from cupyx import errstate

        batch, samples, columns = designs.shape
        if columns >= samples or columns > 32 or designs.dtype != cp.float64:
            raise RuntimeError(
                f"batched QR requires tall FP64 designs with at most 32 "
                f"columns, got {designs.shape} and {designs.dtype}"
            )
        # In column-major layout each matrix is [A | b]. After QR the
        # leading n rows hold R and (Q.T @ b)[:n]. The last reflector acts
        # only below this block, so explicit Q construction is unnecessary.
        packed = cp.empty((batch, columns + 1, samples), dtype=cp.float64)
        packed[:, :-1] = designs.swapaxes(1, 2)
        packed[:, -1] = signals
        tau = cp.empty((batch, columns + 1), dtype=cp.float64)
        offsets = cp.arange(batch, dtype=cp.uintp)
        matrix_ptrs = packed.data.ptr + offsets * packed.strides[0]
        tau_ptrs = tau.data.ptr + offsets * tau.strides[0]
        handle = cp.cuda.device.get_cublas_handle()
        stream = cp.cuda.get_current_stream()
        status = self.library.cublasSetStream_v2(handle, stream.ptr)
        if status:
            raise RuntimeError(f"cublasSetStream_v2 failed with {status}")
        info = ctypes.c_int(-1)
        cp.cuda.nvtx.RangePush("P2 batched Householder QR of A and RHS")
        try:
            status = self.library.cublasDgeqrfBatched(
                handle,
                samples,
                columns + 1,
                matrix_ptrs.data.ptr,
                samples,
                tau_ptrs.data.ptr,
                ctypes.byref(info),
                batch,
            )
        finally:
            cp.cuda.nvtx.RangePop()
        if status or info.value:
            raise RuntimeError(
                f"batched QR failed: {status=}, info={info.value}"
            )
        r = cp.triu(packed[:, :columns, :columns].swapaxes(1, 2))
        rhs = packed[:, -1, :columns]
        cp.cuda.nvtx.RangePush("P2 small batched Jacobi SVD of R")
        try:
            with errstate(linalg="raise"):
                u, s, vh = cp.linalg.svd(r, full_matrices=False)
        finally:
            cp.cuda.nvtx.RangePop()
        keep = s > rcond[:, None] * s[:, :1]
        inverse = cp.where(keep, 1.0 / s, 0.0)
        z = (rhs[:, None, :] @ u)[:, 0] * inverse
        coefficients = (vh.swapaxes(1, 2) @ z[:, :, None])[:, :, 0]
        refits = 0
        if self.rank_guard:
            # Coefficient sensitivity grows as eps / (s_i / s_max).
            # Protect retained sensitive modes and rank-boundary decisions.
            ratio = s / s[:, :1]
            marginal = (ratio >= rcond[:, None] / 2) & (
                ratio <= cp.finfo(cp.float64).eps / 1e-9
            )
            rows = cp.where(cp.any(marginal, axis=1))[0]
            refits = len(rows)
            if refits:
                coefficients[rows] = self.reference(
                    cp, designs[rows], signals[rows], rcond[rows]
                )
        self.groups.append((batch, samples, columns, refits))
        return coefficients

    def receipt(self):
        shapes = Counter((b, m, n) for b, m, n, _ in self.groups)
        return {
            "algorithm": "cublasDgeqrfBatched([A|b]) + gesvdjBatched(R)",
            "native_qr_calls": [
                {"shape": list(shape), "calls": count}
                for shape, count in sorted(shapes.items())
            ],
            "factored_rows": sum(b for b, _, _, _ in self.groups),
            "rank_guard_refits": sum(f for _, _, _, f in self.groups),
        }

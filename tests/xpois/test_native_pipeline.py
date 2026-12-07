# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Ownership, ordering and failure recovery for bounded native fits."""

from importlib.util import find_spec

import numpy as np
import pytest

from cuphoton.xpois import (
    ConstantKernelPipeline,
    ExposureFitError,
    prepare_constant_kernel_reference,
)
from cuphoton.xpois.ois import GaussianBasisComponent, solve_constant_kernel


def test_pipeline_snapshots_reused_inputs_and_drains_failure():
    cp = pytest.importorskip("cupy")
    if find_spec("cuphoton.core._imaging_ext") is None:
        pytest.skip("native imaging extension is not built")
    try:
        if not cp.cuda.runtime.getDeviceCount():
            pytest.skip("no CUDA GPU")
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(str(exc))
    rng = np.random.default_rng(123)
    reference = rng.normal(size=(51, 67))
    components = [GaussianBasisComponent(1.5, 1)]
    options = dict(kernel_shape=(5, 7))
    images = [rng.normal(size=reference.shape) for _ in range(5)]
    mask = rng.random(size=reference.shape) > 0.15
    variance = rng.uniform(1.0, 2.0, size=reference.shape)
    expected = [
        solve_constant_kernel(
            reference,
            target,
            components,
            variance=variance,
            fit_mask=mask,
            backend="native",
            **options,
        )
        for target in images
    ]

    def reuse_input():
        shared = np.empty_like(reference)
        for image in images:
            np.copyto(shared, image)
            yield shared, variance, mask

    prepared = prepare_constant_kernel_reference(
        reference, components, **options
    )
    with ConstantKernelPipeline(
        reference, components, depth=2, **options
    ) as pipe:
        reference.fill(np.nan)
        actual = list(pipe.solve(reuse_input()))
        partial = pipe.solve(reuse_input())
        next(partial)
        partial.close()
        with pytest.raises(ExposureFitError) as failure:
            list(
                pipe.solve(
                    [(images[0], None, None), (images[1][:-1], None, None)]
                )
            )
        assert failure.value.index == 1
        assert isinstance(failure.value.__cause__, ValueError)
        assert len(list(pipe.solve(reuse_input()))) == len(images)
    serial = solve_constant_kernel(
        prepared,
        images[0],
        components,
        backend="native",
        variance=variance,
        fit_mask=mask,
        **options,
    )
    with ConstantKernelPipeline(prepared, components, **options) as pipe:
        (reused,) = pipe.solve([(images[0], variance, mask)])
    np.testing.assert_array_equal(reused.result.residual, serial.residual)
    for i, (row, serial) in enumerate(zip(actual, expected, strict=True)):
        assert (row.index, row.result.dof, row.result.chi2) == (
            i,
            serial.dof,
            serial.chi2,
        )
        assert row.delivery_latency_ms >= row.latency_ms > 0
        for field in (
            "matched",
            "residual",
            "kernel",
            "fit_mask",
            "background",
            "kernel_coefficients",
            "background_coefficients",
            "basis_kernels",
        ):
            np.testing.assert_array_equal(
                getattr(row.result, field), getattr(serial, field)
            )

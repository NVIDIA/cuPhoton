# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from examples.xfit.shared_reference_covariance import (
    measure,
    synthetic_inputs,
)


def test_shared_reference_covariance_matches_flux_perturbations():
    frames, variances, xy, position_covariance = synthetic_inputs()
    flux, science_cov, reference_cov, position_cov = measure(
        frames, variances, xy, position_covariance
    )
    assert np.all(flux[[0, 3]] > 0)
    assert np.all(flux[[1, 2]] < 0)

    # Perturb the images and position while holding the variance maps fixed.
    inputs = np.concatenate([frames.ravel(), xy])

    def refit(values):
        images = values[:-2].reshape(frames.shape)
        return measure(images, variances, values[-2:], position_covariance)[0]

    columns = []
    steps = np.concatenate([np.full(frames.size, 1e-3), [1e-5, 1e-5]])
    for i, step in enumerate(steps):
        delta = np.zeros_like(inputs)
        delta[i] = step
        columns.append(
            (refit(inputs + delta) - refit(inputs - delta)) / (2 * step)
        )

    # Each native reference pixel is one input shared by all four outputs.
    science, reference, position = np.split(
        np.column_stack(columns), [frames[:-1].size, frames.size], axis=1
    )
    np.testing.assert_allclose(
        science_cov,
        (science * variances[:-1].ravel()) @ science.T,
        atol=1e-7,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        reference_cov,
        (reference * variances[-1].ravel()) @ reference.T,
        atol=1e-7,
        rtol=1e-8,
    )
    np.testing.assert_allclose(
        position_cov, position @ position_covariance @ position.T, atol=1e-7
    )

    # The reference enters each difference and the anchor with opposite signs.
    assert np.all(reference_cov[np.triu_indices(3, k=1)] > 0)
    assert np.all(reference_cov[:-1, -1] < 0)
    assert np.linalg.matrix_rank(reference_cov[:-1, :-1]) > 1
    np.testing.assert_array_equal(science_cov, np.diag(np.diag(science_cov)))
    assert science_cov[-1, -1] == 0

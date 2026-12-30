# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import numpy as np
import pytest

from cuphoton.xrep import (
    BBox,
    Grid,
    ReprojectionSpec,
    StackReprojectionSpec,
    prepare_reprojection,
    reproject_array,
    reproject_masked_array,
    reproject_stack,
)
from cuphoton.xrep.backends import get_backend
from cuphoton.xrep.interpolation import sample_lanczos_variance_array

cp = pytest.importorskip("cupy")

cupy_kernels = pytest.importorskip("cuphoton.xrep.backends._cupy_kernels")
cupy_backend = pytest.importorskip("cuphoton.xrep.backends.cupy_backend")
xrep_reproject = pytest.importorskip("cuphoton.xrep.reproject")

sample_lanczos3_cupy_raw = cupy_kernels.sample_lanczos3_cupy_raw
sample_lanczos_cupy = cupy_kernels.sample_lanczos_cupy
reproject_lanczos3_cupy_raw = cupy_kernels.reproject_lanczos3_cupy_raw
propagate_mask_or_cupy = cupy_kernels.propagate_mask_or_cupy
propagate_mask_or_cupy_raw = cupy_kernels.propagate_mask_or_cupy_raw
CupyBackend = cupy_backend.CupyBackend
reproject_array_device = xrep_reproject.reproject_array_device

if not get_backend("cupy").is_available():  # pragma: no cover - no GPU
    pytest.skip("no CUDA device available", allow_module_level=True)


def test_cupy_backend_registered() -> None:
    assert isinstance(get_backend("cupy"), CupyBackend)


@pytest.mark.parametrize("interpolation", ["bilinear", "lanczos3"])
def test_cupy_backend_matches_cpu_for_identity(interpolation: str) -> None:
    source = np.arange(36, dtype=np.float64).reshape(6, 6)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(min_x=0, min_y=0, width=6, height=6),
        interpolation=interpolation,
        mapping_grid_step=1,
    )

    cpu = reproject_array(source, spec, backend="cpu")
    cupy_result = reproject_array(source, spec, backend="cupy")

    assert np.allclose(cupy_result.image, cpu.image, equal_nan=True)
    assert np.array_equal(cupy_result.mask, cpu.mask)
    assert cupy_result.backend == "cupy"


@pytest.mark.parametrize("backend", ["cupy", "auto"])
def test_cupy_stack_accepts_device_images_and_masks(backend: str) -> None:
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    mask = np.zeros(source.shape, dtype=np.uint32)
    mask[3, 3] = 4
    member = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(0, 0, 8, 8),
        interpolation="bilinear",
        mapping_grid_step=1,
    )
    spec = StackReprojectionSpec(
        grid=Grid((150.0, 2.0), 0.2),
        output_bbox=member.output_bbox,
        members=(member, member),
    )
    sources = [source, source + 10]
    expected = reproject_stack(
        sources, spec, source_masks=[mask, None], backend="cpu"
    )
    actual = reproject_stack(
        [cp.asarray(image) for image in sources],
        spec,
        source_masks=[cp.asarray(mask), None],
        backend=backend,
    )
    assert actual.backend == "cupy"
    np.testing.assert_allclose(actual.images, expected.images)
    np.testing.assert_array_equal(actual.masks, expected.masks)


def test_cupy_lanczos_matches_cpu_for_subpixel_mapping() -> None:
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    offset = np.array([0.25, 0.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) + offset,
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )

    cpu = reproject_array(source, spec, backend="cpu")
    cupy_result = reproject_array(source, spec, backend="cupy")

    assert np.allclose(
        cupy_result.image,
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.array_equal(cupy_result.mask, cpu.mask)


def test_cupy_raw_lanczos_matches_elementwise() -> None:
    source = cp.asarray(np.arange(64, dtype=np.float64).reshape(8, 8))
    yy, xx = cp.meshgrid(
        cp.arange(5, dtype=cp.float64),
        cp.arange(5, dtype=cp.float64),
        indexing="ij",
    )
    x = xx + 0.25
    y = yy + 0.375

    elementwise = sample_lanczos_cupy(source, x, y)
    raw = sample_lanczos3_cupy_raw(source, x, y)

    assert np.allclose(
        cp.asnumpy(raw),
        cp.asnumpy(elementwise),
        atol=1e-12,
        rtol=1e-12,
        equal_nan=True,
    )


def test_cupy_fused_raw_lanczos_matches_postprocessed_elementwise() -> None:
    source = cp.asarray(np.arange(64, dtype=np.float64).reshape(8, 8))
    yy, xx = cp.meshgrid(
        cp.arange(5, dtype=cp.float64),
        cp.arange(5, dtype=cp.float64),
        indexing="ij",
    )
    x = xx + 0.25
    y = yy + 0.375
    valid = cp.ones(x.shape, dtype=cp.bool_)
    valid[0, 0] = False
    area = cp.linspace(0.5, 1.5, x.size, dtype=cp.float64).reshape(x.shape)
    fill_value = -999.0

    elementwise = sample_lanczos_cupy(source, x, y) * area
    expected = cp.where(valid, elementwise, fill_value)
    fused = reproject_lanczos3_cupy_raw(
        source,
        x,
        y,
        valid,
        area,
        area_scaling=True,
        fill_value=fill_value,
    )

    assert np.allclose(
        cp.asnumpy(fused),
        cp.asnumpy(expected),
        atol=1e-12,
        rtol=1e-12,
        equal_nan=True,
    )


def test_cupy_raw_mask_matches_vectorized_mask() -> None:
    source_mask = cp.zeros((8, 8), dtype=cp.uint16)
    source_mask[1, 1] = 2
    source_mask[3, 4] = 4
    yy, xx = cp.meshgrid(
        cp.arange(6, dtype=cp.float64),
        cp.arange(6, dtype=cp.float64),
        indexing="ij",
    )
    x = xx + 0.25
    y = yy + 0.375
    x = x.copy()
    y = y.copy()
    x[0, 0] = -1.0

    vectorized = propagate_mask_or_cupy(
        source_mask,
        x,
        y,
        invalid_mask_value=1,
    )
    raw = propagate_mask_or_cupy_raw(
        source_mask,
        x,
        y,
        invalid_mask_value=1,
    )

    assert np.array_equal(cp.asnumpy(raw), cp.asnumpy(vectorized))


def test_cupy_backend_can_use_raw_lanczos(monkeypatch) -> None:
    monkeypatch.setenv("CUPHOTON_XREP_CUPY_LANCZOS_KERNEL", "raw")
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    offset = np.array([0.25, 0.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) + offset,
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )

    cpu = reproject_array(source, spec, backend="cpu")
    cupy_result = reproject_array(source, spec, backend="cupy")

    assert cupy_result.metadata["lanczos_kernel"] == "raw"
    assert np.allclose(
        cupy_result.image,
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.array_equal(cupy_result.mask, cpu.mask)


def test_cupy_backend_raw_lanczos_propagates_source_mask(
    monkeypatch,
) -> None:
    monkeypatch.setenv("CUPHOTON_XREP_CUPY_LANCZOS_KERNEL", "raw")
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    source_mask = np.zeros(source.shape, dtype=np.uint16)
    source_mask[1, 1] = 2
    source_mask[3, 4] = 4
    offset = np.array([0.25, 0.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) + offset,
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )

    cpu = reproject_array(
        source, spec, source_mask=source_mask, backend="cpu"
    )
    cupy_result = reproject_array(
        source,
        spec,
        source_mask=source_mask,
        backend="cupy",
    )

    assert np.array_equal(cupy_result.mask, cpu.mask)


def test_cupy_reproject_array_device_returns_cupy_arrays(monkeypatch) -> None:
    monkeypatch.setenv("CUPHOTON_XREP_CUPY_LANCZOS_KERNEL", "raw")
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    offset = np.array([0.25, 0.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) + offset,
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )

    cpu = reproject_array(source, spec, backend="cpu")
    device = reproject_array_device(source, spec)

    assert isinstance(device.image, cp.ndarray)
    assert isinstance(device.mask, cp.ndarray)
    assert device.metadata["result_location"] == "device"
    assert device.metadata["lanczos_kernel"] == "raw"
    assert np.allclose(
        cp.asnumpy(device.image),
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.array_equal(cp.asnumpy(device.mask), cpu.mask)


def test_cupy_reproject_array_device_reuses_prepared_geometry() -> None:
    source = np.arange(64, dtype=np.float64).reshape(8, 8)
    source_dev = cp.asarray(source)
    offset = np.array([0.25, 0.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) + offset,
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )
    prepared = prepare_reprojection(spec, source_shape=source.shape, xp=cp)

    cpu = reproject_array(source, spec, backend="cpu")
    device = reproject_array_device(source_dev, spec, prepared=prepared)

    assert isinstance(device.image, cp.ndarray)
    assert np.allclose(
        cp.asnumpy(device.image),
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )


def test_cupy_legacy_and_plane_aware_mask_policies_are_distinct() -> None:
    image = np.ones((9, 9), dtype=np.float64)
    variance = np.ones_like(image)
    mask = np.zeros(image.shape, dtype=np.uint64)
    mask[2, 2] = np.uint64(1) << np.uint64(40)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.broadcast_to(
            np.array([4.25, 4.375]),
            np.asarray(coords).shape,
        ),
        output_bbox=BBox(min_x=0, min_y=0, width=1, height=1),
        interpolation="lanczos3",
        mapping_grid_step=1,
        area_scaling=False,
    )

    legacy = reproject_array(
        image,
        spec,
        source_mask=mask,
        backend="cupy",
    )
    legacy_device = reproject_array_device(
        cp.asarray(image),
        spec,
        source_mask=cp.asarray(mask),
    )
    plane_aware = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cupy",
    )

    assert legacy.mask[0, 0] == 0
    assert cp.asnumpy(legacy_device.mask)[0, 0] == 0
    assert plane_aware.mask[0, 0] == np.uint64(1) << np.uint64(40)


@pytest.mark.parametrize("interpolation", ["bilinear", "lanczos3"])
def test_cupy_masked_reproject_matches_cpu(interpolation: str) -> None:
    rng = np.random.default_rng(42)
    image = rng.normal(size=(9, 9))
    variance = rng.uniform(0.5, 3.0, size=(9, 9))
    mask = np.arange(81, dtype=np.uint64).reshape(9, 9)
    mask[0, 0] = np.uint64(1) << np.uint64(63)
    spec = ReprojectionSpec(
        mapping=lambda coords: (
            np.asarray(coords, dtype=np.float64) + np.array([0.25, 0.375])
        ),
        output_bbox=BBox(min_x=0, min_y=0, width=7, height=7),
        interpolation=interpolation,
        mapping_grid_step=1,
    )

    cpu = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cpu",
    )
    result = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cupy",
    )

    assert np.allclose(
        result.image,
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.allclose(
        result.variance,
        cpu.variance,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.array_equal(result.mask, cpu.mask)


@pytest.mark.parametrize("area_scaling", [True, False])
@pytest.mark.parametrize("case", ["plain", "source_mask", "prepared"])
@pytest.mark.parametrize(
    ("interpolation", "kernel", "kernel_options"),
    [
        ("bilinear", "elementwise", {}),
        ("lanczos3", "elementwise", {}),
        ("lanczos3", "raw", {}),
        ("lanczos3", "raw", {"lanczos_a": 2, "two_a_footprint": False}),
    ],
)
def test_cupy_device_variance_matches_cpu_masked_variance(
    interpolation: str,
    kernel: str,
    kernel_options: dict,
    case: str,
    area_scaling: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUPHOTON_XREP_CUPY_LANCZOS_KERNEL", kernel)
    rng = np.random.default_rng(11)
    image = rng.normal(size=(12, 12))
    variance = rng.uniform(0.5, 3.0, size=image.shape)
    variance[5, 6] = np.nan
    variance[2, 3] = np.inf
    mask = np.zeros(image.shape, dtype=np.uint16)
    mask[4, 4] = 8
    scale = np.array([1.2, 0.8], dtype=np.float64)
    offset = np.array([-1.75, 2.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: (
            np.asarray(coords, dtype=np.float64) * scale + offset
        ),
        output_bbox=BBox(min_x=0, min_y=0, width=12, height=9),
        interpolation=interpolation,
        mapping_grid_step=1,
        area_scaling=area_scaling,
        **kernel_options,
    )

    cpu = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cpu",
        variance_fill_value=-1.0,
    )
    kwargs = {}
    if case == "source_mask":
        kwargs["source_mask"] = cp.asarray(mask)
    elif case == "prepared":
        kwargs["prepared"] = prepare_reprojection(
            spec,
            source_shape=image.shape,
            xp=cp,
        )
        reproject_array_device(
            cp.asarray(rng.normal(size=image.shape)),
            spec,
            source_variance=cp.ones(image.shape),
            **kwargs,
        )
    device = reproject_array_device(
        cp.asarray(image),
        spec,
        source_variance=cp.asarray(variance),
        variance_fill_value=-1.0,
        **kwargs,
    )
    image_only = reproject_array_device(cp.asarray(image), spec, **kwargs)

    assert isinstance(device.variance, cp.ndarray)
    assert device.variance.dtype == cp.float64
    result = cp.asnumpy(device.variance)
    assert np.any(result == -1.0)
    assert np.any(~np.isfinite(result))
    assert np.allclose(
        result, cpu.variance, atol=0.0, rtol=1e-12, equal_nan=True
    )
    assert np.allclose(
        cp.asnumpy(device.image),
        cpu.image,
        atol=1e-10,
        rtol=1e-12,
        equal_nan=True,
    )
    assert np.allclose(
        cp.asnumpy(device.image),
        cp.asnumpy(image_only.image),
        atol=1e-12,
        rtol=0.0,
        equal_nan=True,
    )
    assert np.array_equal(
        cp.asnumpy(device.mask), cp.asnumpy(image_only.mask)
    )
    if case == "source_mask":
        expected_mask = reproject_array(
            image, spec, source_mask=mask, backend="cpu"
        ).mask
        assert np.array_equal(cp.asnumpy(device.mask), expected_mask)
    for key in (
        "variance_propagation",
        "variance_covariance_propagated",
        "variance_area_scaling_power",
    ):
        assert device.metadata[key] == cpu.metadata[key]
    expected_kernel = "elementwise" if kernel_options else kernel
    if interpolation == "lanczos3":
        assert device.metadata["lanczos_kernel"] == expected_kernel


def test_cupy_device_variance_is_none_when_not_requested() -> None:
    source = cp.arange(64, dtype=cp.float64).reshape(8, 8)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(min_x=0, min_y=0, width=8, height=8),
        interpolation="lanczos3",
        mapping_grid_step=1,
    )

    result = reproject_array_device(source, spec)

    assert result.variance is None
    assert "variance_propagation" not in result.metadata


def test_cupy_device_variance_passes_negative_input_through() -> None:
    source = cp.ones((4, 4), dtype=cp.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(min_x=0, min_y=0, width=4, height=4),
        interpolation="bilinear",
        mapping_grid_step=1,
    )

    result = reproject_array_device(
        source,
        spec,
        source_variance=-2.0 * cp.ones((4, 4)),
    )

    assert np.array_equal(cp.asnumpy(result.variance), np.full((4, 4), -2.0))


@pytest.mark.parametrize("specialized", [False, True])
def test_cupy_lanczos_variance_weight_sum_fallback_matches_host(
    specialized: bool,
) -> None:
    # The fallback is defensive: the backends mark positions outside the
    # source invalid before the kernel runs, so this calls the kernel
    # directly with a valid flag the backends would never set.
    rng = np.random.default_rng(5)
    image = rng.normal(size=(6, 6))
    variance = rng.uniform(0.5, 3.0, size=image.shape)
    x = np.array([[-10.0, 2.5]])
    y = np.array([[-10.0, 3.25]])

    out, out_var = cupy_kernels.reproject_with_variance_cupy(
        cp.asarray(image),
        cp.asarray(variance),
        cp.asarray(x),
        cp.asarray(y),
        cp.ones(x.shape, dtype=cp.bool_),
        cp.full(x.shape, 2.0),
        interpolation="lanczos3",
        lanczos3_specialized=specialized,
        area_scaling=True,
        fill_value=-99.0,
        variance_fill_value=-7.0,
    )
    host_var = sample_lanczos_variance_array(variance, x, y, fill_value=-7.0)
    device_image = sample_lanczos_cupy(
        cp.asarray(image), cp.asarray(x), cp.asarray(y)
    )

    assert host_var[0, 0] == -7.0
    assert np.allclose(
        cp.asnumpy(out_var), 4.0 * host_var, atol=0.0, rtol=1e-12
    )
    assert np.allclose(
        cp.asnumpy(out), 2.0 * cp.asnumpy(device_image), rtol=1e-12
    )
    assert cp.asnumpy(out)[0, 0] == 2.0 * image[0, 0]


@pytest.mark.parametrize(
    ("interpolation", "kernel"),
    [
        ("bilinear", "elementwise"),
        ("lanczos3", "elementwise"),
        ("lanczos3", "raw"),
    ],
)
def test_cupy_ignores_zero_weight_nonfinite_neighbors(
    interpolation: str,
    kernel: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUPHOTON_XREP_CUPY_LANCZOS_KERNEL", kernel)
    image = np.array([[5.0, np.nan], [np.inf, -np.inf]])
    variance = np.array([[2.0, np.inf], [np.inf, np.inf]])
    mask = np.zeros((2, 2), dtype=np.uint16)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(min_x=0, min_y=0, width=1, height=1),
        interpolation=interpolation,
        mapping_grid_step=1,
    )

    result = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cupy",
    )

    assert result.image[0, 0] == pytest.approx(5.0)
    assert result.variance[0, 0] == pytest.approx(2.0)


@pytest.mark.parametrize(
    ("lanczos_a", "two_a_footprint"),
    [(9, True), (8, False), (0, True), (-1, True), (True, True), (3.5, True)],
)
def test_cupy_lanczos_rejects_window_over_register_limit(
    lanczos_a: int, two_a_footprint: bool
) -> None:
    source = cp.ones((4, 4), dtype=cp.float64)
    x = cp.full((1, 1), 1.5)
    with pytest.raises(ValueError, match="lanczos_a"):
        sample_lanczos_cupy(
            source,
            x,
            x,
            a=lanczos_a,
            two_a_footprint=two_a_footprint,
        )
    with pytest.raises(ValueError, match="lanczos_a"):
        cupy_kernels.reproject_with_variance_cupy(
            source,
            source,
            x,
            x,
            cp.ones(x.shape, dtype=cp.bool_),
            cp.ones(x.shape),
            interpolation="lanczos3",
            lanczos_a=lanczos_a,
            two_a_footprint=two_a_footprint,
            area_scaling=False,
            fill_value=0.0,
            variance_fill_value=0.0,
        )


def test_cupy_fused_variance_accepts_largest_lanczos_window() -> None:
    rng = np.random.default_rng(9)
    image = rng.normal(size=(24, 24))
    variance = rng.uniform(0.5, 3.0, size=image.shape)
    x = cp.asarray([[11.3, 12.5]])
    y = cp.asarray([[10.7, 9.25]])
    kwargs = dict(area_scaling=False, fill_value=0.0, variance_fill_value=0.0)

    for lanczos_a, two_a_footprint in ((8, True), (7, False)):
        _, out_var = cupy_kernels.reproject_with_variance_cupy(
            cp.asarray(image),
            cp.asarray(variance),
            x,
            y,
            cp.ones(x.shape, dtype=cp.bool_),
            cp.ones(x.shape),
            interpolation="lanczos3",
            lanczos_a=lanczos_a,
            two_a_footprint=two_a_footprint,
            **kwargs,
        )
        host = sample_lanczos_variance_array(
            variance,
            cp.asnumpy(x),
            cp.asnumpy(y),
            a=lanczos_a,
            two_a_footprint=two_a_footprint,
        )
        assert np.allclose(cp.asnumpy(out_var), host, atol=0.0, rtol=1e-12)


def test_cupy_uses_variance_fill_independent_from_image_fill() -> None:
    image = np.ones((2, 2), dtype=np.float64)
    variance = np.ones_like(image)
    mask = np.zeros(image.shape, dtype=np.uint16)
    spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64) - 10.0,
        output_bbox=BBox(min_x=0, min_y=0, width=1, height=1),
        interpolation="bilinear",
        mapping_grid_step=1,
        fill_value=-99.0,
    )

    result = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cupy",
        variance_fill_value=123.0,
    )

    assert result.image[0, 0] == -99.0
    assert result.variance[0, 0] == 123.0


@pytest.mark.parametrize("interpolation", ["bilinear", "lanczos3"])
def test_cupy_masked_reproject_matches_cpu_with_nonunit_area(
    interpolation: str,
) -> None:
    rng = np.random.default_rng(7)
    image = rng.normal(size=(12, 12))
    variance = rng.uniform(0.5, 3.0, size=image.shape)
    mask = np.arange(image.size, dtype=np.uint64).reshape(image.shape)
    scale = np.array([1.2, 0.8], dtype=np.float64)
    offset = np.array([2.25, 2.375], dtype=np.float64)
    spec = ReprojectionSpec(
        mapping=lambda coords: (
            np.asarray(coords, dtype=np.float64) * scale + offset
        ),
        output_bbox=BBox(min_x=0, min_y=0, width=5, height=5),
        interpolation=interpolation,
        mapping_grid_step=1,
        area_scaling=True,
    )

    prepared = prepare_reprojection(spec, source_shape=image.shape)
    cpu = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cpu",
        prepared=prepared,
    )
    result = reproject_masked_array(
        image,
        variance,
        mask,
        spec,
        backend="cupy",
    )

    assert np.allclose(prepared.relative_area, 0.96)
    assert np.allclose(result.image, cpu.image, atol=1e-10, rtol=1e-12)
    assert np.allclose(
        result.variance,
        cpu.variance,
        atol=1e-10,
        rtol=1e-12,
    )
    assert np.array_equal(result.mask, cpu.mask)


@pytest.mark.parametrize(
    ("interpolation", "specialized"),
    [
        ("bilinear", False),
        ("lanczos3", False),
        ("lanczos3", True),
    ],
)
def test_cupy_nonfinite_coordinates_keep_unscaled_fills(
    interpolation: str,
    specialized: bool,
) -> None:
    image = cp.arange(16, dtype=cp.float64).reshape(4, 4)
    variance = cp.full((4, 4), 2.0, dtype=cp.float64)
    x = cp.asarray([[1.0, np.nan, np.inf, -np.inf]], dtype=cp.float64)
    y = cp.asarray([[1.0, 1.0, 1.0, np.nan]], dtype=cp.float64)
    valid = cp.ones(x.shape, dtype=cp.bool_)
    area = cp.full(x.shape, 3.0, dtype=cp.float64)

    out_img, out_var = cupy_kernels.reproject_with_variance_cupy(
        image,
        variance,
        x,
        y,
        valid,
        area,
        interpolation=interpolation,
        lanczos3_specialized=specialized,
        area_scaling=True,
        fill_value=-11.0,
        variance_fill_value=-23.0,
    )
    img_np = cp.asnumpy(out_img)
    var_np = cp.asnumpy(out_var)
    assert img_np[0, 0] == pytest.approx(3.0 * 5.0)
    assert var_np[0, 0] == pytest.approx(9.0 * 2.0)
    assert np.array_equal(img_np[0, 1:], np.array([-11.0, -11.0, -11.0]))
    assert np.array_equal(var_np[0, 1:], np.array([-23.0, -23.0, -23.0]))


def test_cupy_nonfinite_coordinates_in_samplers_and_masks() -> None:
    image = cp.arange(16, dtype=cp.float64).reshape(4, 4)
    mask = cp.zeros((4, 4), dtype=cp.uint16)
    mask[1, 1] = 4
    x = cp.asarray([[1.0, np.nan, np.inf, -np.inf]], dtype=cp.float64)
    y = cp.asarray([[1.0, 1.0, 1.0, np.nan]], dtype=cp.float64)

    bilin = cp.asnumpy(
        cupy_kernels.sample_bilinear_cupy(image, x, y, fill_value=-7.0)
    )
    assert bilin[0, 0] == pytest.approx(5.0)
    assert np.array_equal(bilin[0, 1:], np.array([-7.0, -7.0, -7.0]))

    for sampler in (sample_lanczos_cupy, sample_lanczos3_cupy_raw):
        lanczos = cp.asnumpy(sampler(image, x, y))
        assert lanczos[0, 0] == pytest.approx(5.0)
        assert np.all(np.isnan(lanczos[0, 1:]))

    expected_mask = np.array([[4, 1, 1, 1]], dtype=np.uint16)
    for propagator in (propagate_mask_or_cupy, propagate_mask_or_cupy_raw):
        got = cp.asnumpy(propagator(mask, x, y, invalid_mask_value=1))
        assert np.array_equal(got, expected_mask)

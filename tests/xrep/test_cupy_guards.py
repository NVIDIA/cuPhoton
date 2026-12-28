# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys
import types
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import pytest

import cuphoton.xrep.backends as xrep_backends
from cuphoton.xrep import BBox, ReprojectionSpec
from cuphoton.xrep.backends import cupy_backend
from cuphoton.xrep.backends.cupy_backend import CupyBackend
from cuphoton.xrep.mapping import PreparedReprojection


@dataclass
class _FakeCupyHarness:
    module: types.ModuleType
    kernels: types.ModuleType
    launches: list[tuple]


def _make_fake_cupy(launches: list[tuple]) -> types.ModuleType:
    cp = types.ModuleType("cupy")
    cp.ndarray = np.ndarray
    cp.float64 = np.float64
    cp.int64 = np.int64
    cp.bool_ = np.bool_
    cp.uint16 = np.uint16
    cp.asarray = np.asarray
    cp.ascontiguousarray = np.ascontiguousarray
    cp.asnumpy = np.asarray
    cp.empty = np.empty
    cp.zeros = np.zeros
    cp.zeros_like = np.zeros_like
    cp.full_like = np.full_like
    cp.where = np.where
    cp.floor = np.floor
    cp.clip = np.clip
    cp.isfinite = np.isfinite
    cp.abs = np.abs
    cp.trunc = np.trunc

    cuda = types.ModuleType("cupy.cuda")
    runtime = types.ModuleType("cupy.cuda.runtime")
    runtime.getDevice = lambda: 0
    runtime.getDeviceCount = lambda: 1
    runtime.getDeviceProperties = lambda _dev: {"name": b"FakeGPU"}
    cuda.runtime = runtime
    cp.cuda = cuda

    class _SpyElementwiseKernel:
        def __init__(
            self,
            in_params,
            out_params,
            operation,
            name,
            preamble="",
        ):
            self.name = name

        def __call__(self, *args):
            launches.append(("elementwise", self.name, args))
            if "pair" in self.name:
                shape = args[4].shape
                return (
                    np.zeros(shape, dtype=np.float64),
                    np.zeros(shape, dtype=np.float64),
                )
            return np.zeros(args[3].shape, dtype=np.float64)

    class _SpyRawKernel:
        def __init__(self, source, name):
            self.name = name

        def __call__(self, grid, block, args):
            launches.append(("raw", self.name, grid, block, args))

    cp.ElementwiseKernel = _SpyElementwiseKernel
    cp.RawKernel = _SpyRawKernel
    return cp


@pytest.fixture
def cupy_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_FakeCupyHarness]:
    launches: list[tuple] = []
    fake_cp = _make_fake_cupy(launches)
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "cupy.cuda", fake_cp.cuda)
    monkeypatch.setitem(
        sys.modules,
        "cupy.cuda.runtime",
        fake_cp.cuda.runtime,
    )
    kernel_mod_name = "cuphoton.xrep.backends._cupy_kernels"
    had_mod = kernel_mod_name in sys.modules
    prev_mod = sys.modules.pop(kernel_mod_name, None)
    had_attr = hasattr(xrep_backends, "_cupy_kernels")
    prev_attr = getattr(xrep_backends, "_cupy_kernels", None)
    if had_attr:
        delattr(xrep_backends, "_cupy_kernels")
    cupy_backend._device_name.cache_clear()
    try:
        kernels = importlib.import_module(kernel_mod_name)
        yield _FakeCupyHarness(
            module=fake_cp,
            kernels=kernels,
            launches=launches,
        )
    finally:
        if had_mod and prev_mod is not None:
            sys.modules[kernel_mod_name] = prev_mod
        else:
            sys.modules.pop(kernel_mod_name, None)
        if had_attr:
            xrep_backends._cupy_kernels = prev_attr
        elif hasattr(xrep_backends, "_cupy_kernels"):
            delattr(xrep_backends, "_cupy_kernels")
        cupy_backend._device_name.cache_clear()


def _valid_planes(
    shape: tuple[int, int] = (2, 3),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = np.full(shape, 1.5, dtype=np.float64)
    y = np.full(shape, 1.5, dtype=np.float64)
    valid = np.ones(shape, dtype=np.bool_)
    area = np.ones(shape, dtype=np.float64)
    return x, y, valid, area


@pytest.mark.parametrize(
    ("lanczos_a", "two_a_footprint"),
    [
        (0, True),
        (-1, True),
        (True, True),
        (False, True),
        (np.bool_(True), True),
        (np.bool_(False), True),
        (3.5, True),
        (8, False),
        (9, True),
    ],
)
def test_lanczos_window_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
    lanczos_a,
    two_a_footprint: bool,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    mask = np.ones((4, 4), dtype=np.uint16)
    x, y, valid, area = _valid_planes()

    with pytest.raises(ValueError, match="lanczos_a"):
        ck.sample_lanczos_cupy(
            src,
            x,
            y,
            a=lanczos_a,
            two_a_footprint=two_a_footprint,
        )
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="lanczos_a"):
        ck.reproject_with_variance_cupy(
            src,
            src,
            x,
            y,
            valid,
            area,
            interpolation="lanczos3",
            lanczos_a=lanczos_a,
            two_a_footprint=two_a_footprint,
            area_scaling=False,
            fill_value=0.0,
            variance_fill_value=0.0,
        )
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="lanczos_a"):
        ck.propagate_mask_or_cupy(
            mask,
            x,
            y,
            interpolation="lanczos3",
            lanczos_a=lanczos_a,
            two_a_footprint=two_a_footprint,
        )
    assert cupy_spy.launches == []


@pytest.mark.parametrize(
    ("lanczos_a", "two_a_footprint"),
    [
        (8, True),
        (7, False),
        (np.int64(8), True),
        (3, np.bool_(True)),
        (7, np.bool_(False)),
    ],
)
def test_lanczos_window_accepts_legal_register_boundary(
    cupy_spy: _FakeCupyHarness,
    lanczos_a,
    two_a_footprint: bool,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes()

    out = ck.sample_lanczos_cupy(
        src,
        x,
        y,
        a=lanczos_a,
        two_a_footprint=two_a_footprint,
    )
    assert out.shape == x.shape
    assert len(cupy_spy.launches) == 1
    assert cupy_spy.launches[-1][1] == "lanczos_sample_elem_fp64"
    assert cupy_spy.launches[-1][2][5] == int(lanczos_a)

    cupy_spy.launches.clear()
    out_img, out_var = ck.reproject_with_variance_cupy(
        src,
        src,
        x,
        y,
        valid,
        area,
        interpolation="lanczos3",
        lanczos_a=lanczos_a,
        two_a_footprint=two_a_footprint,
        area_scaling=False,
        fill_value=0.0,
        variance_fill_value=0.0,
    )
    assert out_img.shape == x.shape
    assert out_var.shape == x.shape
    assert len(cupy_spy.launches) == 1
    assert cupy_spy.launches[-1][1] == "xrep_lanczos_pair_fp64"


@pytest.mark.parametrize("bad_shape", [(1, 2), (3, 2), (6,), (1, 2, 3)])
@pytest.mark.parametrize("bad_plane", ["y", "valid", "area"])
def test_mismatched_mapping_planes_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
    bad_shape: tuple[int, ...],
    bad_plane: str,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    mask = np.ones((4, 4), dtype=np.uint16)
    x, y, valid, area = _valid_planes((2, 3))
    planes = {"y": y, "valid": valid, "area": area}
    planes[bad_plane] = np.ones(
        bad_shape,
        dtype=np.bool_ if bad_plane == "valid" else np.float64,
    )

    with pytest.raises(ValueError, match=bad_plane):
        ck.reproject_lanczos3_cupy_raw(
            src,
            x,
            planes["y"],
            planes["valid"],
            planes["area"],
            area_scaling=True,
            fill_value=0.0,
        )
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match=bad_plane):
        ck.reproject_with_variance_cupy(
            src,
            src,
            x,
            planes["y"],
            planes["valid"],
            planes["area"],
            interpolation="lanczos3",
            area_scaling=True,
            fill_value=0.0,
            variance_fill_value=0.0,
        )
    assert cupy_spy.launches == []

    if bad_plane == "y":
        for fn in (
            lambda: ck.sample_lanczos_cupy(src, x, planes["y"]),
            lambda: ck.sample_lanczos3_cupy_raw(src, x, planes["y"]),
            lambda: ck.sample_bilinear_cupy(src, x, planes["y"]),
            lambda: ck.propagate_mask_or_cupy(mask, x, planes["y"]),
            lambda: ck.propagate_mask_or_cupy_raw(mask, x, planes["y"]),
        ):
            with pytest.raises(ValueError, match="y"):
                fn()
            assert cupy_spy.launches == []


def test_non_2d_x_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    mask = np.ones((4, 4), dtype=np.uint16)
    x_1d = np.ones((6,), dtype=np.float64)
    y_1d = np.ones((6,), dtype=np.float64)
    valid_1d = np.ones((6,), dtype=np.bool_)
    area_1d = np.ones((6,), dtype=np.float64)

    for fn in (
        lambda: ck.sample_lanczos_cupy(src, x_1d, y_1d),
        lambda: ck.sample_lanczos3_cupy_raw(src, x_1d, y_1d),
        lambda: ck.reproject_lanczos3_cupy_raw(
            src,
            x_1d,
            y_1d,
            valid_1d,
            area_1d,
            area_scaling=False,
            fill_value=0.0,
        ),
        lambda: ck.reproject_with_variance_cupy(
            src,
            src,
            x_1d,
            y_1d,
            valid_1d,
            area_1d,
            interpolation="bilinear",
            area_scaling=False,
            fill_value=0.0,
            variance_fill_value=0.0,
        ),
        lambda: ck.propagate_mask_or_cupy_raw(mask, x_1d, y_1d),
    ):
        with pytest.raises(ValueError, match="x must be 2D"):
            fn()
        assert cupy_spy.launches == []


@pytest.mark.parametrize("empty_shape", [(0, 4), (4, 0), (0, 0)])
def test_empty_source_and_mask_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
    empty_shape: tuple[int, int],
) -> None:
    ck = cupy_spy.kernels
    empty_src = np.empty(empty_shape, dtype=np.float64)
    empty_mask = np.empty(empty_shape, dtype=np.uint16)
    x, y, valid, area = _valid_planes()

    for fn in (
        lambda: ck.sample_lanczos_cupy(empty_src, x, y),
        lambda: ck.sample_lanczos3_cupy_raw(empty_src, x, y),
        lambda: ck.sample_bilinear_cupy(empty_src, x, y),
        lambda: ck.reproject_lanczos3_cupy_raw(
            empty_src,
            x,
            y,
            valid,
            area,
            area_scaling=False,
            fill_value=0.0,
        ),
        lambda: ck.reproject_with_variance_cupy(
            empty_src,
            empty_src,
            x,
            y,
            valid,
            area,
            interpolation="lanczos3",
            area_scaling=False,
            fill_value=0.0,
            variance_fill_value=0.0,
        ),
    ):
        with pytest.raises(ValueError, match="non-empty"):
            fn()
        assert cupy_spy.launches == []

    for fn in (
        lambda: ck.propagate_mask_or_cupy(empty_mask, x, y),
        lambda: ck.propagate_mask_or_cupy_raw(empty_mask, x, y),
    ):
        with pytest.raises(ValueError, match="non-empty"):
            fn()
        assert cupy_spy.launches == []


def test_3d_mask_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
) -> None:
    ck = cupy_spy.kernels
    mask_3d = np.ones((2, 2, 2), dtype=np.uint16)
    x, y, _, _ = _valid_planes()

    for fn in (
        lambda: ck.propagate_mask_or_cupy(mask_3d, x, y),
        lambda: ck.propagate_mask_or_cupy_raw(mask_3d, x, y),
    ):
        with pytest.raises(ValueError, match="source_mask must be 2D"):
            fn()
        assert cupy_spy.launches == []


def test_cupy_backend_entrypoints_reject_invalid_inputs_before_launch(
    cupy_spy: _FakeCupyHarness,
) -> None:
    backend = CupyBackend()
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes((2, 3))
    prepared = PreparedReprojection(
        x_local=x,
        y_local=y,
        relative_area=area,
        valid=valid,
    )
    bad_spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(0, 0, 3, 2),
        interpolation="lanczos3",
        lanczos_a=9,
        two_a_footprint=True,
    )

    with pytest.raises(ValueError, match="lanczos_a"):
        backend.reproject_device(src, prepared, bad_spec)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="lanczos_a"):
        backend.reproject(src, prepared, bad_spec)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="lanczos_a"):
        backend.reproject_mask(
            np.ones((4, 4), dtype=np.uint16),
            prepared,
            bad_spec,
        )
    assert cupy_spy.launches == []

    good_spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(0, 0, 3, 2),
        interpolation="lanczos3",
        lanczos_a=3,
        two_a_footprint=True,
    )
    with pytest.raises(ValueError, match="source_mask shape"):
        backend.reproject_device(
            src,
            prepared,
            good_spec,
            source_mask=np.ones((3, 4), dtype=np.uint16),
        )
    assert cupy_spy.launches == []

    bad_prepared = PreparedReprojection(
        x_local=x,
        y_local=np.ones((3, 2), dtype=np.float64),
        relative_area=area,
        valid=valid,
    )
    with pytest.raises(ValueError, match="y"):
        backend.reproject_device(src, bad_prepared, good_spec)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="non-empty"):
        backend.reproject_device(np.empty((0, 4)), prepared, good_spec)
    assert cupy_spy.launches == []


def test_mask_or_raw_source_guards_nonfinite_before_floor(
    cupy_spy: _FakeCupyHarness,
) -> None:
    source = cupy_spy.kernels._MASK_OR_RAW_SOURCE
    finite_pos = source.index("if (!isfinite(x) || !isfinite(y))")
    floor_pos = source.index("floor(x)")
    assert finite_pos < floor_pos


def test_pair_finish_guards_nonfinite_before_area_scaling(
    cupy_spy: _FakeCupyHarness,
) -> None:
    finish = cupy_spy.kernels._PAIR_FINISH
    expected = "if (valid && isfinite(x) && isfinite(y) && area_scaling)"
    assert expected in finish


@pytest.mark.parametrize("bad_two_a", [1, 0, "true", None, 1.0])
def test_invalid_two_a_footprint_rejected_before_kernel_launch(
    cupy_spy: _FakeCupyHarness,
    bad_two_a,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    mask = np.ones((4, 4), dtype=np.uint16)
    x, y, valid, area = _valid_planes()

    with pytest.raises(ValueError, match="two_a_footprint"):
        ck.sample_lanczos_cupy(src, x, y, a=3, two_a_footprint=bad_two_a)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="two_a_footprint"):
        ck.reproject_with_variance_cupy(
            src,
            src,
            x,
            y,
            valid,
            area,
            interpolation="lanczos3",
            lanczos_a=3,
            two_a_footprint=bad_two_a,
            area_scaling=False,
            fill_value=0.0,
            variance_fill_value=0.0,
        )
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="two_a_footprint"):
        ck.propagate_mask_or_cupy(
            mask,
            x,
            y,
            interpolation="lanczos3",
            lanczos_a=3,
            two_a_footprint=bad_two_a,
        )
    assert cupy_spy.launches == []


def test_sample_lanczos_passes_contiguous_source_to_kernel(
    cupy_spy: _FakeCupyHarness,
) -> None:
    ck = cupy_spy.kernels
    base = np.arange(16, dtype=np.float64).reshape(4, 4)
    non_contig = base.T
    assert not non_contig.flags["C_CONTIGUOUS"]
    x, y, _, _ = _valid_planes()

    ck.sample_lanczos_cupy(non_contig, x, y, a=3, two_a_footprint=True)
    assert len(cupy_spy.launches) == 1
    src_arg = cupy_spy.launches[-1][2][0]
    assert src_arg.flags["C_CONTIGUOUS"]
    assert np.array_equal(src_arg, non_contig.ravel(order="C"))


@pytest.mark.parametrize(
    ("lanczos_a", "two_a_footprint", "expected_kernel"),
    [
        (3, True, "xrep_lanczos3_pair_fp64"),
        (5, True, "xrep_lanczos_pair_fp64"),
        (3, False, "xrep_lanczos_pair_fp64"),
    ],
)
def test_reproject_with_variance_gates_lanczos3_specialization(
    cupy_spy: _FakeCupyHarness,
    lanczos_a: int,
    two_a_footprint: bool,
    expected_kernel: str,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes()

    ck.reproject_with_variance_cupy(
        src,
        src,
        x,
        y,
        valid,
        area,
        interpolation="lanczos3",
        lanczos_a=lanczos_a,
        two_a_footprint=two_a_footprint,
        lanczos3_specialized=True,
        area_scaling=False,
        fill_value=0.0,
        variance_fill_value=0.0,
    )
    assert len(cupy_spy.launches) == 1
    assert cupy_spy.launches[-1][1] == expected_kernel


def test_reproject_with_variance_rejects_bad_source_and_variance(
    cupy_spy: _FakeCupyHarness,
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes()
    common = dict(
        interpolation="lanczos3",
        area_scaling=False,
        fill_value=0.0,
        variance_fill_value=0.0,
    )

    for bad_src, bad_var in (
        (src, np.ones((3, 4), dtype=np.float64)),
        (src, [[1.0, 2.0], [3.0, 4.0]]),
        (src, None),
        ([[1.0, 2.0], [3.0, 4.0]], src),
        (None, src),
    ):
        with pytest.raises(ValueError):
            ck.reproject_with_variance_cupy(
                bad_src, bad_var, x, y, valid, area, **common
            )
        assert cupy_spy.launches == []


@pytest.mark.parametrize("empty_out_shape", [(0, 3), (2, 0)])
def test_empty_output_grid_short_circuits_without_launch(
    cupy_spy: _FakeCupyHarness,
    empty_out_shape: tuple[int, int],
) -> None:
    ck = cupy_spy.kernels
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes(empty_out_shape)

    out = ck.sample_lanczos_cupy(src, x, y, a=3, two_a_footprint=True)
    assert out.shape == empty_out_shape
    assert out.dtype == np.float64
    assert cupy_spy.launches == []

    out_img, out_var = ck.reproject_with_variance_cupy(
        src,
        src,
        x,
        y,
        valid,
        area,
        interpolation="lanczos3",
        area_scaling=True,
        fill_value=-1.0,
        variance_fill_value=-2.0,
    )
    assert out_img.shape == empty_out_shape
    assert out_var.shape == empty_out_shape
    assert out_img.dtype == np.float64
    assert out_var.dtype == np.float64
    assert cupy_spy.launches == []


def test_sample_bilinear_cupy_guards_nonfinite_coordinates(
    cupy_spy: _FakeCupyHarness,
) -> None:
    ck = cupy_spy.kernels
    src = np.arange(16, dtype=np.float64).reshape(4, 4)
    x = np.array([[1.0, np.nan, np.inf, -np.inf]], dtype=np.float64)
    y = np.array([[1.0, 1.0, 1.0, np.nan]], dtype=np.float64)

    out = ck.sample_bilinear_cupy(src, x, y, fill_value=-42.0)
    assert out[0, 0] == pytest.approx(src[1, 1])
    assert np.array_equal(out[0, 1:], np.array([-42.0, -42.0, -42.0]))


def test_cupy_backend_reproject_variance_and_integer_valid_mask(
    cupy_spy: _FakeCupyHarness,
) -> None:
    backend = CupyBackend()
    src = np.ones((4, 4), dtype=np.float64)
    x, y, valid, area = _valid_planes((2, 3))
    prepared = PreparedReprojection(
        x_local=x,
        y_local=y,
        relative_area=area,
        valid=valid,
    )
    bad_spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(0, 0, 3, 2),
        interpolation="lanczos3",
        lanczos_a=9,
        two_a_footprint=True,
    )
    good_spec = ReprojectionSpec(
        mapping=lambda coords: np.asarray(coords, dtype=np.float64),
        output_bbox=BBox(0, 0, 3, 2),
        interpolation="lanczos3",
        lanczos_a=3,
        two_a_footprint=True,
    )

    with pytest.raises(ValueError, match="lanczos_a"):
        backend.reproject_variance(src, prepared, bad_spec)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="non-empty"):
        backend.reproject_variance(np.empty((0, 4)), prepared, good_spec)
    assert cupy_spy.launches == []

    bad_prepared = PreparedReprojection(
        x_local=x,
        y_local=np.ones((3, 2), dtype=np.float64),
        relative_area=area,
        valid=valid,
    )
    with pytest.raises(ValueError, match="y"):
        backend.reproject_variance(src, bad_prepared, good_spec)
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="source_variance shape"):
        backend.reproject_device(
            src,
            prepared,
            good_spec,
            source_variance=np.ones((3, 4), dtype=np.float64),
        )
    assert cupy_spy.launches == []

    with pytest.raises(ValueError, match="source_variance shape"):
        backend.reproject_device(
            src,
            prepared,
            good_spec,
            source_variance=[[1.0, 2.0]],
        )
    assert cupy_spy.launches == []

    int_valid = np.array([[1, 0, 2], [0, 1, 0]], dtype=np.int32)
    int_prepared = PreparedReprojection(
        x_local=x,
        y_local=y,
        relative_area=area,
        valid=int_valid,
    )
    result = backend.reproject_device(src, int_prepared, good_spec)
    assert result.mask.dtype == np.bool_
    assert np.array_equal(result.mask, ~(int_valid.astype(np.bool_)))


def test_cupy_spy_fixture_teardown_cleans_sys_modules(
    cupy_spy: _FakeCupyHarness,
) -> None:
    mod_name = "cuphoton.xrep.backends._cupy_kernels"
    assert mod_name in sys.modules
    assert cupy_spy.kernels is sys.modules[mod_name]


def test_cupy_spy_does_not_leak_after_teardown() -> None:
    mod = sys.modules.get("cuphoton.xrep.backends._cupy_kernels")
    if mod is not None:
        assert getattr(mod.cp, "__file__", None) is not None
    else:
        assert not hasattr(xrep_backends, "_cupy_kernels")
    assert cupy_backend._device_name.cache_info().currsize == 0

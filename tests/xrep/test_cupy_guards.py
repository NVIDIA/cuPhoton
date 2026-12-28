# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import importlib
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from cuphoton.xrep import BBox, ReprojectionSpec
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
def cupy_spy(monkeypatch: pytest.MonkeyPatch) -> _FakeCupyHarness:
    launches: list[tuple] = []
    fake_cp = _make_fake_cupy(launches)
    monkeypatch.setitem(sys.modules, "cupy", fake_cp)
    monkeypatch.setitem(sys.modules, "cupy.cuda", fake_cp.cuda)
    monkeypatch.setitem(
        sys.modules,
        "cupy.cuda.runtime",
        fake_cp.cuda.runtime,
    )
    monkeypatch.delitem(
        sys.modules,
        "cuphoton.xrep.backends._cupy_kernels",
        raising=False,
    )
    kernels = importlib.import_module("cuphoton.xrep.backends._cupy_kernels")
    return _FakeCupyHarness(
        module=fake_cp,
        kernels=kernels,
        launches=launches,
    )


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
    [(8, True), (7, False), (np.int64(8), True)],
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

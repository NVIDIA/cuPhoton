# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

import cuphoton
import cuphoton.ximage
import cuphoton.ximage.workflows as workflows
from cuphoton.ximage.workflows import run_psf_solve, run_reconstruction


class _FailingBackend:
    def solve_psf(self, *args, **kwargs):
        raise NotImplementedError


class _FakePsfBackend:
    name = "torch"

    def solve_psf(self, bundle, config):
        return {
            "psfs": np.zeros((3, 3, 1, 1), dtype=np.float64),
            "trace": {},
        }


class _FakeReconstructionBackend:
    def reconstruct(self, bundle, config):
        return {
            "image": np.zeros((1, 4, 4, 1), dtype=np.float64),
            "trace": {},
        }


class _FailingReconstructionBackend:
    def reconstruct(self, bundle, config):
        raise RuntimeError("reconstruction failed")


class _CloseTracker:
    def __init__(self) -> None:
        self.close_calls = 0


class _FakeBundle:
    def __init__(
        self, store_path: Path, tracker: _CloseTracker | None = None
    ):
        self.images = np.zeros((4, 4, 1, 2), dtype=np.float64)
        self.psfs = np.zeros((3, 3, 1, 2), dtype=np.float64)
        self.metadata = {}
        self.store_path = store_path
        self.tracker = tracker or _CloseTracker()

    def __getitem__(self, key: str):
        return getattr(self, key)

    def select_exposures(self, indices):
        selected = _FakeBundle(self.store_path, self.tracker)
        selected.images = self.images[:, :, :, indices]
        selected.psfs = self.psfs[:, :, :, indices]
        selected.metadata = {"selected_exposures": list(indices)}
        return selected

    def close(self) -> None:
        self.tracker.close_calls += 1


class _FailingSelectionBundle(_FakeBundle):
    def select_exposures(self, indices):
        raise ValueError("selection failed")


def test_mm_override_revalidates_l1_config(tmp_path: Path) -> None:
    config_path = tmp_path / "psf.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "method": "adam",
                "loss": "L1",
                "data": {"base": str(tmp_path / "data")},
                "output": {"root_dir": str(tmp_path / "runs")},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="supports only"):
        run_psf_solve(config_path, method_override="mm")


def _patch_psf_failure(
    monkeypatch: pytest.MonkeyPatch, store_path: Path
) -> _CloseTracker:
    bundle = _FakeBundle(store_path)
    monkeypatch.setattr(
        workflows,
        "load_ximage_bundle",
        lambda *args, **kwargs: bundle,
    )
    monkeypatch.setattr(
        workflows,
        "get_backend",
        lambda backend: _FailingBackend(),
    )
    return bundle.tracker


def test_run_psf_solve_cleans_new_run_dir_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _patch_psf_failure(monkeypatch, tmp_path / "data")
    config_path = tmp_path / "psf.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "method": "mm",
                "data": {"base": str(tmp_path / "data")},
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "psf-fail",
                    "overwrite": False,
                },
                "psf_artifact": "psfs",
            },
            sort_keys=False,
        )
    )

    with pytest.raises(NotImplementedError):
        run_psf_solve(config_path)

    assert not (tmp_path / "psf-fail").exists()
    assert tracker.close_calls == 1


def test_run_psf_solve_preserves_existing_run_dir_on_overwrite_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tracker = _patch_psf_failure(monkeypatch, tmp_path / "data")
    existing = tmp_path / "psf-existing"
    existing.mkdir()
    sentinel = existing / "sentinel.txt"
    sentinel.write_text("keep")

    config_path = tmp_path / "psf-existing.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "method": "mm",
                "data": {"base": str(tmp_path / "data")},
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "psf-existing",
                    "overwrite": True,
                },
                "psf_artifact": "psfs",
            },
            sort_keys=False,
        )
    )

    with pytest.raises(NotImplementedError):
        run_psf_solve(config_path)

    assert existing.exists()
    assert sentinel.read_text() == "keep"
    assert tracker.close_calls == 1


def test_run_reconstruction_persists_resolved_psf_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    psf_path = tmp_path / "visit_piffpsfs.npy"
    np.save(
        psf_path,
        np.ones((3, 3, 1, 2), dtype=np.float64),
        allow_pickle=False,
    )
    bundle = _FakeBundle(tmp_path / "data")
    monkeypatch.setattr(
        workflows, "load_ximage_bundle", lambda *args, **kwargs: bundle
    )
    monkeypatch.setattr(
        workflows,
        "get_backend",
        lambda backend: _FakeReconstructionBackend(),
    )
    config_path = tmp_path / "reconstruct.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "data": {"base": str(tmp_path / "data")},
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "reconstruct-l2",
                    "overwrite": True,
                },
                "algorithm": "l2",
                "psf_path": "visit_piffpsfs.npy",
            },
            sort_keys=False,
        )
    )

    monkeypatch.chdir(tmp_path)
    result = run_reconstruction(config_path)

    summary = json.loads((result.run_dir / "summary.json").read_text())
    assert summary["psf_path"] == str(psf_path.resolve())
    assert summary["package_version"] == cuphoton.ximage.__version__
    assert summary["cuphoton_core_version"] == cuphoton.__version__
    assert bundle.tracker.close_calls == 1


def test_run_psf_solve_closes_loaded_bundle_after_selected_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _FakeBundle(tmp_path / "data")
    monkeypatch.setattr(
        workflows, "load_ximage_bundle", lambda *args, **kwargs: bundle
    )
    monkeypatch.setattr(
        workflows, "get_backend", lambda backend: _FakePsfBackend()
    )
    config_path = tmp_path / "psf-success.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "method": "mm",
                "data": {
                    "base": str(tmp_path / "data"),
                    "exposure_indices": [1],
                },
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "psf-success",
                },
                "psf_artifact": "psfs",
            },
            sort_keys=False,
        )
    )

    result = run_psf_solve(config_path)

    assert result.summary["package_version"] == cuphoton.ximage.__version__
    assert result.summary["cuphoton_core_version"] == cuphoton.__version__
    assert result.summary["selected_exposures"] == [1]
    assert bundle.tracker.close_calls == 1


def test_run_reconstruction_closes_loaded_bundle_after_selected_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _FakeBundle(tmp_path / "data")
    monkeypatch.setattr(
        workflows, "load_ximage_bundle", lambda *args, **kwargs: bundle
    )
    monkeypatch.setattr(
        workflows,
        "get_backend",
        lambda backend: _FailingReconstructionBackend(),
    )
    config_path = tmp_path / "reconstruct-failure.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "algorithm": "l2",
                "data": {
                    "base": str(tmp_path / "data"),
                    "exposure_indices": [0],
                },
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "reconstruct-failure",
                },
            },
            sort_keys=False,
        )
    )

    with pytest.raises(RuntimeError, match="reconstruction failed"):
        run_reconstruction(config_path)

    assert bundle.tracker.close_calls == 1
    assert not (tmp_path / "reconstruct-failure").exists()


def test_run_reconstruction_closes_bundle_when_exposure_selection_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle = _FailingSelectionBundle(tmp_path / "data")
    monkeypatch.setattr(
        workflows, "load_ximage_bundle", lambda *args, **kwargs: bundle
    )
    config_path = tmp_path / "selection-failure.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "algorithm": "l2",
                "data": {
                    "base": str(tmp_path / "data"),
                    "exposure_indices": [0],
                },
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "selection-failure",
                },
            },
            sort_keys=False,
        )
    )

    with pytest.raises(ValueError, match="selection failed"):
        run_reconstruction(config_path)

    assert bundle.tracker.close_calls == 1
    assert not (tmp_path / "selection-failure").exists()


def test_run_psf_solve_cleans_staging_dir_on_keyboard_interrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "psf-interrupt"
    existing.mkdir()
    sentinel = existing / "sentinel.txt"
    sentinel.write_text("keep")

    bundle = _FakeBundle(tmp_path / "data")

    class _InterruptedBackend:
        def solve_psf(self, *args, **kwargs):
            raise KeyboardInterrupt

    monkeypatch.setattr(
        workflows, "load_ximage_bundle", lambda *args, **kwargs: bundle
    )
    monkeypatch.setattr(
        workflows, "get_backend", lambda backend: _InterruptedBackend()
    )
    config_path = tmp_path / "psf-interrupt.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "method": "mm",
                "data": {"base": str(tmp_path / "data")},
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "psf-interrupt",
                    "overwrite": True,
                },
                "psf_artifact": "psfs",
            },
            sort_keys=False,
        )
    )

    with pytest.raises(KeyboardInterrupt):
        run_psf_solve(config_path)

    assert existing.is_dir()
    assert sentinel.read_text() == "keep"
    assert list(tmp_path.glob(".psf-interrupt.tmp-*")) == []
    assert bundle.tracker.close_calls == 1


@pytest.mark.parametrize("overlap_target", ["data", "config"])
def test_run_psf_solve_rejects_output_overlapping_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overlap_target: str,
) -> None:
    run_dir = tmp_path / "dataset"
    run_dir.mkdir()
    data_dir = run_dir if overlap_target == "data" else tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    sentinel = data_dir / "psfs.npy"
    np.save(
        sentinel,
        np.ones((3, 3, 1, 1), dtype=np.float64),
        allow_pickle=False,
    )
    monkeypatch.setattr(
        workflows,
        "load_ximage_bundle",
        lambda *args, **kwargs: pytest.fail(
            "load_ximage_bundle must not run on overlap"
        ),
    )
    monkeypatch.setattr(
        workflows,
        "get_backend",
        lambda backend: pytest.fail("get_backend must not run on overlap"),
    )
    config_dir = run_dir if overlap_target == "config" else tmp_path
    config_path = config_dir / "psf-overlap.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "method": "mm",
                "data": {"base": str(data_dir)},
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "dataset",
                    "overwrite": True,
                },
                "psf_artifact": "psfs",
            },
            sort_keys=False,
        )
    )

    with pytest.raises(ValueError, match="overlaps input path"):
        run_psf_solve(config_path)

    assert sentinel.exists()
    assert config_path.exists()
    assert list(tmp_path.glob(".dataset.tmp-*")) == []


@pytest.mark.parametrize("overlap_target", ["data", "psf", "config"])
def test_run_reconstruction_rejects_output_overlapping_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    overlap_target: str,
) -> None:
    run_dir = tmp_path / "target-dir"
    run_dir.mkdir()
    data_dir = run_dir if overlap_target == "data" else tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    data_sentinel = data_dir / "images.npy"
    np.save(
        data_sentinel,
        np.ones((1, 4, 4, 1), dtype=np.float64),
        allow_pickle=False,
    )
    psf_dir = run_dir / "nested" if overlap_target == "psf" else tmp_path
    psf_dir.mkdir(parents=True, exist_ok=True)
    psf_path = psf_dir / "psfs.npy"
    np.save(
        psf_path,
        np.ones((3, 3, 1, 2), dtype=np.float64),
        allow_pickle=False,
    )
    config_dir = run_dir if overlap_target == "config" else tmp_path
    config_path = config_dir / "reconstruct.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "backend": "torch",
                "algorithm": "l2",
                "data": {"base": str(data_dir)},
                "psf_path": str(psf_path),
                "output": {
                    "root_dir": str(tmp_path),
                    "name": "target-dir",
                    "overwrite": True,
                },
            },
            sort_keys=False,
        )
    )
    monkeypatch.setattr(
        workflows,
        "load_ximage_bundle",
        lambda *args, **kwargs: pytest.fail(
            "load_ximage_bundle must not run on overlap"
        ),
    )
    monkeypatch.setattr(
        workflows,
        "get_backend",
        lambda backend: pytest.fail("get_backend must not run on overlap"),
    )

    with pytest.raises(ValueError, match="overlaps input path"):
        run_reconstruction(config_path)

    assert data_sentinel.exists()
    assert psf_path.exists()
    assert config_path.exists()
    assert list(tmp_path.glob(".target-dir.tmp-*")) == []

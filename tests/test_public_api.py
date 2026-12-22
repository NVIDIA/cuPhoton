# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import subprocess
import sys
from dataclasses import fields

import pytest

from cuphoton import xfit, xpois, xrep
from cuphoton.core.cli import ComponentSpec
from cuphoton.xpois.noise import (
    ConstantKernelNoiseResult,
    standardize_constant_kernel_residual,
)
from cuphoton.xpois.ois import ConstantKernelFitResult
from cuphoton.xpois.spatial_gaussian_polynomial import (
    SpatialGaussianPolynomialKernelFitResult,
    solve_spatial_gaussian_polynomial_kernel,
)
from cuphoton.xpois.statistics import (
    StandardizedResidualStatistics,
    StandardizedResidualSummary,
    summarize_standardized_residuals,
)
from cuphoton.xray.linear_prediction import LinearPredictionResult
from cuphoton.xrep.geometry import MaskedReprojectionResult, ReprojectionSpec
from cuphoton.xrep.mapping import PreparedReprojection
from cuphoton.xrep.resampling import ResamplingWeights
from cuphoton.xscan.dataset import StampDataset


def test_curated_root_exports_are_real_objects() -> None:
    assert xrep.PreparedReprojection is PreparedReprojection
    assert xrep.MaskedReprojectionResult is MaskedReprojectionResult
    assert callable(xrep.reproject_masked_array)
    assert callable(xrep.build_stack_spec_from_fits)
    assert xrep.ResamplingWeights is ResamplingWeights
    assert callable(xrep.resampling_weights_at)
    assert callable(xpois.inspect_hsc_data_tree)
    assert callable(xpois.load_image_array)
    assert callable(xpois.solve_spatial_als)
    assert xpois.SpatialALSConfig().spatial_degree == 2
    assert xpois.ConstantKernelNoiseResult is ConstantKernelNoiseResult
    assert (
        xpois.standardize_constant_kernel_residual
        is standardize_constant_kernel_residual
    )
    assert (
        xpois.StandardizedResidualStatistics is StandardizedResidualStatistics
    )
    assert xpois.StandardizedResidualSummary is StandardizedResidualSummary
    assert (
        xpois.summarize_standardized_residuals
        is summarize_standardized_residuals
    )


def test_xpois_noise_signature_is_explicit() -> None:
    assert list(
        inspect.signature(
            xpois.standardize_constant_kernel_residual
        ).parameters
    ) == [
        "residual",
        "kernel",
        "target_variance",
        "reference_variance",
        "valid_mask",
    ]


def test_xpois_kernel_uncertainty_signatures_are_explicit() -> None:
    assert list(
        inspect.signature(xpois.kernel_fit_covariance).parameters
    ) == [
        "fit",
        "reference",
        "target_variance",
        "reference_variance",
        "resampling_weights",
        "chunk_elements",
    ]
    assert list(inspect.signature(xpois.kernel_fit_variance).parameters) == [
        "cov",
        "reference",
        "positions",
        "weights",
        "chunk_elements",
    ]
    assert list(inspect.signature(xpois.window_stamps).parameters) == [
        "plane",
        "positions",
        "size",
        "fill",
    ]


def test_xpois_correlation_signatures_are_explicit() -> None:
    assert list(inspect.signature(xpois.correlation_factor).parameters) == [
        "weights",
        "kernel",
        "target_variance",
        "reference_variance",
        "resampling_weights",
        "positions",
        "residual_variance",
        "is_translation",
        "valid",
    ]
    assert list(
        inspect.signature(xpois.resampling_variance_factor).parameters
    ) == ["kernel", "resampling_weights", "is_translation"]
    assert list(
        inspect.signature(xpois.empirical_correlation_factor).parameters
    ) == ["residual", "residual_variance", "weights", "positions"]
    assert list(inspect.signature(xpois.psf_weights).parameters) == [
        "psf_sigma",
        "size",
        "offset",
        "derivative",
        "xp",
    ]


def test_research_solver_requires_module_qualified_import() -> None:
    assert callable(solve_spatial_gaussian_polynomial_kernel)
    assert "solve_spatial_gaussian_polynomial_kernel" not in xpois.__all__
    assert "SpatialGaussianPolynomialKernelConfig" not in xpois.__all__
    assert "SpatialGaussianPolynomialKernelFitResult" not in xpois.__all__
    assert "SpatialGaussianPolynomialKernelFitSamples" not in xpois.__all__
    assert "SpatialKernelDomain" not in xpois.__all__
    assert not hasattr(xpois, "solve_spatial_gaussian_polynomial_kernel")
    assert not hasattr(xpois, "SpatialGaussianPolynomialKernelConfig")
    assert not hasattr(xpois, "SpatialGaussianPolynomialKernelFitResult")
    assert not hasattr(xpois, "SpatialGaussianPolynomialKernelFitSamples")
    assert not hasattr(xpois, "SpatialKernelDomain")


def test_xpois_measurement_signatures_are_explicit() -> None:
    assert {"empty_positions", "forced_flux_at", "kernel_centroid"} <= set(
        xpois.__all__
    )
    assert list(inspect.signature(xpois.kernel_centroid).parameters) == [
        "kernel"
    ]
    assert list(inspect.signature(xpois.empty_positions).parameters) == [
        "valid",
        "exclude_xy",
        "window",
        "count",
        "loud",
    ]
    assert list(inspect.signature(xpois.forced_flux_at).parameters) == [
        "plane",
        "positions",
        "psf_sigma",
        "window",
        "variance",
        "local_sky",
        "weighting",
    ]
    assert list(inspect.signature(xfit.forced_psf_photometry).parameters) == [
        "images",
        "variance",
        "positions",
        "psf_sigma",
        "mask",
        "psf",
        "weighting",
    ]


def test_xpois_statistics_signature_is_explicit() -> None:
    assert list(
        inspect.signature(xpois.summarize_standardized_residuals).parameters
    ) == [
        "standardized_residual_stamps",
        "valid_mask",
    ]


def test_xfit_curated_exports_and_fit_signature() -> None:
    expected = {
        "BatchedLeastSquaresProblem",
        "DeviceDipoleFitResult",
        "DipoleFitResult",
        "DipoleFitUncertaintyReason",
        "ForcedPhotometryStamps",
        "GaussianDipoleModel",
        "JacobianFunction",
        "LMConfig",
        "LMResult",
        "LMStatus",
        "NormalEquationsFunction",
        "ResidualFunction",
        "SingleSourceFitResult",
        "StampDipoleModel",
        "batched_levenberg_marquardt",
        "fit_dipoles",
        "fit_dipoles_device",
        "fit_single_sources",
        "read_forced_photometry_stamps",
    }

    assert expected <= set(xfit.__all__)
    assert list(inspect.signature(xfit.fit_dipoles).parameters) == [
        "images",
        "model",
        "initial",
        "mask",
        "variance",
        "mode",
        "backend",
        "config",
        "fusion",
    ]
    assert list(inspect.signature(xfit.fit_dipoles_device).parameters) == [
        "images",
        "model",
        "initial",
        "mask",
        "variance",
        "mode",
        "config",
        "backend",
        "fusion",
    ]
    assert list(inspect.signature(xfit.fit_single_sources).parameters) == [
        "images",
        "variance",
        "positions",
        "psf_sigma",
        "mask",
        "sign",
        "solver",
        "compute_dtype",
    ]
    assert [field.name for field in fields(xfit.DipoleFitResult)] == [
        "parameters",
        "parameter_names",
        "status",
        "converged",
        "evaluations",
        "residual_norm",
        "chi_square",
        "valid_pixel_count",
        "valid_pixel_fraction",
        "null_chi_square",
        "delta_chi_square",
        "fractional_null_improvement",
        "degrees_of_freedom",
        "reduced_chi_square",
        "covariance",
        "standard_errors",
        "uncertainty_valid",
        "uncertainty_reason",
        "residuals",
        "backend",
        "device",
        "dtype",
        "model",
        "mode",
        "covariance_factor",
        "solver_version",
    ]


def test_xpois_device_api_is_additive_and_legacy_signature_is_stable() -> (
    None
):
    expected = {
        "ConstantKernelFitResult",
        "DeviceConstantKernelFitResult",
        "solve_constant_kernel",
        "solve_constant_kernel_device",
    }

    assert expected <= set(xpois.__all__)
    for solve, backend in (
        (xpois.solve_constant_kernel, "auto"),
        (xpois.solve_constant_kernel_device, "cupy"),
    ):
        parameters = inspect.signature(solve).parameters
        positional = ["reference", "target", "components"]
        defaults = {
            "kernel_shape": (15, 15),
            "variance": None,
            "fit_mask": None,
            "background_degree": 0,
            "flux_conserve": False,
            "flux_reference_index": 0,
            "backend": backend,
            "projection": "dense",
            "tile_width": 128,
        }
        assert list(parameters) == [*positional, *defaults]
        for name in positional:
            assert (
                parameters[name].kind
                is inspect.Parameter.POSITIONAL_OR_KEYWORD
            )
            assert parameters[name].default is inspect.Parameter.empty
        for name, default in defaults.items():
            assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[name].default == default


def test_xrep_additions_do_not_expand_existing_dataclasses() -> None:
    assert [field.name for field in fields(ReprojectionSpec)] == [
        "mapping",
        "output_bbox",
        "source_origin",
        "interpolation",
        "mapping_grid_step",
        "area_scaling",
        "fill_value",
        "invalid_mask_value",
        "lanczos_a",
        "two_a_footprint",
    ]
    assert [field.name for field in fields(PreparedReprojection)] == [
        "x_local",
        "y_local",
        "relative_area",
        "valid",
    ]


def test_xrep_resampling_weights_signature() -> None:
    assert list(inspect.signature(xrep.resampling_weights_at).parameters) == [
        "mapping",
        "x",
        "y",
        "interpolation",
        "lanczos_a",
        "two_a_footprint",
        "source_origin",
        "source_shape",
        "prepared",
        "translation_tolerance",
        "seam_tolerance",
    ]


def test_xrep_existing_function_signatures_remain_stable() -> None:
    assert list(inspect.signature(xrep.reproject_array).parameters) == [
        "source",
        "spec",
        "source_mask",
        "backend",
    ]
    device_parameters = list(
        inspect.signature(xrep.reproject_array_device).parameters
    )
    assert device_parameters[:5] == [
        "source",
        "spec",
        "source_mask",
        "backend",
        "prepared",
    ]
    assert device_parameters[5:] == [
        "source_variance",
        "variance_fill_value",
    ]
    assert (
        "variance_fill_value"
        in inspect.signature(xrep.reproject_masked_array).parameters
    )


@pytest.mark.parametrize(
    ("obj", "required_text"),
    [
        (ConstantKernelFitResult, "target - matched"),
        (ConstantKernelNoiseResult, "marginal diagonal"),
        (StandardizedResidualStatistics, "performs no whitening"),
        (StandardizedResidualSummary, "empirical diagnostics"),
        (xpois.SeparableKernelFitResult, "target - matched"),
        (xpois.SpatialALSFitResult, "target - matched"),
        (SpatialGaussianPolynomialKernelFitResult, "target - matched"),
        (PreparedReprojection, "d(source pixel)/d(destination pixel)"),
        (StampDataset, "do not alias the memory-mapped files"),
        (LinearPredictionResult, "radians per input time unit"),
        (ComponentSpec, "command-line metadata"),
    ],
)
def test_public_contract_docstrings_are_specific(
    obj: object,
    required_text: str,
) -> None:
    doc = inspect.getdoc(obj)
    assert doc is not None
    assert required_text in doc


@pytest.mark.parametrize(
    ("group", "description"),
    [
        (
            "xdr",
            "xDataReader: GPU-native FITS loading.",
        ),
        (
            "xfit",
            "xFit: Batched nonlinear least-squares fitting for astronomical "
            "models.",
        ),
        (
            "xpois",
            "Optimal image subtraction for astronomical images.",
        ),
        (
            "xscan",
            "Transient-candidate dataset, training, and review workflows.",
        ),
        (
            "xrep",
            "xRep (xReproject): WCS-aware astronomical image reprojection "
            "and stacking.",
        ),
        ("xray", "GPU-accelerated X-ray detector analysis tools."),
    ],
)
def test_umbrella_component_groups(
    group: str,
    description: str,
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "cuphoton", group, "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert description in result.stdout


def test_cli_first_package_roots_do_not_import_torch() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import cuphoton.xscan, cuphoton.xray; "
                "raise SystemExit('torch' in sys.modules)"
            ),
        ],
        check=False,
    )

    assert result.returncode == 0


def test_xpois_device_api_does_not_eagerly_import_cupy() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from cuphoton import xpois; "
                "assert callable(xpois.solve_constant_kernel_device); "
                "raise SystemExit('cupy' in sys.modules)"
            ),
        ],
        check=False,
    )

    assert result.returncode == 0


def test_xfit_api_does_not_eagerly_import_fits_or_cupy() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; from cuphoton import xfit; "
                "assert callable(xfit.fit_dipoles_device); "
                "assert callable(xfit.read_forced_photometry_stamps); "
                "assert 'astropy.io.fits' not in sys.modules; "
                "assert 'cupy' not in sys.modules"
            ),
        ],
        check=False,
    )

    assert result.returncode == 0


@pytest.mark.parametrize(
    "command",
    [
        "doctor",
        "validation-viz",
        "linear-prediction-smoke",
        "detector-artifacts",
        "gpu-policy",
    ],
)
def test_xray_subcommands_have_descriptions(command: str) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cuphoton",
            "xray",
            "help",
            command,
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "\n\n" in result.stdout
    assert "usage:" in result.stdout


def test_core_arrays_signatures_are_explicit() -> None:
    from cuphoton.core import arrays
    from cuphoton.xfit.backend import as_numpy

    assert arrays.__all__ == [
        "array_module",
        "fft_module",
        "ndimage_module",
        "to_host",
    ]
    assert list(inspect.signature(arrays.array_module).parameters) == [
        "arrays"
    ]
    assert list(inspect.signature(arrays.to_host).parameters) == ["array"]
    assert list(inspect.signature(arrays.ndimage_module).parameters) == ["xp"]
    assert list(inspect.signature(arrays.fft_module).parameters) == ["xp"]
    assert list(inspect.signature(as_numpy).parameters) == ["value"]


def test_xpois_review_selectors_are_exported_with_stable_signatures() -> None:
    assert {"identify_residual_hotspots", "residual_hotspot_table"} <= set(
        xpois.__all__
    )
    assert list(
        inspect.signature(xpois.identify_residual_hotspots).parameters
    ) == ["residual", "robust_sigma", "threshold_sigma", "max_regions"]
    assert list(
        inspect.signature(xpois.residual_hotspot_table).parameters
    ) == ["residual", "robust_sigma", "threshold_sigma", "max_regions"]
    assert (
        inspect.signature(xpois.residual_hotspot_table)
        .parameters["max_regions"]
        .default
        is None
    )
    assert list(
        inspect.signature(xpois.build_compact_source_stamp_mask).parameters
    ) == [
        "image",
        "variance",
        "valid_mask",
        "stamp_size",
        "max_stamps",
        "peak_percentile",
        "background_filter_size",
        "peak_filter_size",
        "min_separation",
        "compact_core_size",
        "backend",
    ]
    backend = inspect.signature(
        xpois.build_compact_source_stamp_mask
    ).parameters["backend"]
    assert backend.kind is inspect.Parameter.KEYWORD_ONLY
    assert backend.default == "auto"


def test_core_bulk_sanitize_json_is_exported() -> None:
    from cuphoton.core import bulk

    assert "sanitize_json" in bulk.__all__
    assert list(inspect.signature(bulk.sanitize_json).parameters) == ["obj"]

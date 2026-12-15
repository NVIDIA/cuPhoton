# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""The catalog's column contract: one schema for every item, empty or not,
scored or not.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

# name -> (dtype, stage, description)
BASE_COLUMNS: dict[str, tuple[str, str, str]] = {
    "candidate_id": ("object", "detect", "cu-<exposure_id>-<ccd_id>-<index>"),
    "x": (
        "int64",
        "detect",
        "candidate column (zero-based pixel of the rounded hotspot centroid)",
    ),
    "y": ("int64", "detect", "candidate row (zero-based)"),
    "peak_abs_sigma": (
        "float64",
        "detect",
        "peak |residual| / robust sigma within the hotspot",
    ),
    "pixel_count": (
        "int64",
        "detect",
        "pixels of the hotspot above threshold",
    ),
    "peak_value": (
        "float64",
        "detect",
        "residual at the peak pixel (image units)",
    ),
    "sign": ("int64", "detect", "+1 brightening, -1 fading"),
    "noise_match_factor": (
        "float32",
        "stamps",
        "scale applied to the stamp triplet before scoring (1 when disabled)",
    ),
}
XFIT_STATUS_COLUMNS: dict[str, tuple[str, str, str]] = {
    "converged": ("bool", "xfit", "Levenberg-Marquardt converged"),
    "chi_square": (
        "float64",
        "xfit",
        "chi-square of the dipole fit on the difference stamp",
    ),
    "reduced_chi_square": (
        "float64",
        "xfit",
        "chi-square per degree of freedom",
    ),
    "uncertainty_valid": ("bool", "xfit", "standard errors are usable"),
    "evaluations": ("int64", "xfit", "residual evaluations used"),
    "valid_pixel_count": ("int64", "xfit", "finite stamp pixels in the fit"),
}


def _position_columns(
    name: str, what: str
) -> dict[str, tuple[str, str, str]]:
    cols: dict[str, tuple[str, str, str]] = {}
    for axis in ("x", "y"):
        cols[f"{name}_{axis}"] = (
            "float64",
            "xfit",
            f"{what}, {axis} in pixels relative to the candidate's (x, y)",
        )
        cols[f"{name}_{axis}_err_fit"] = (
            "float64",
            "xfit",
            f"xFit covariance term of {name}_{axis}_err",
        )
        cols[f"{name}_{axis}_err"] = (
            "float64",
            "uq",
            f"error bar of {name}_{axis} to quote: every term in quadrature "
            "(NaN where this quantity's window is not valid)",
        )
    cols[f"{name}_xy_cov"] = (
        "float64",
        "xfit",
        f"covariance of {name}_x and {name}_y (pixels squared)",
    )
    return cols


UNCERTAINTY_COLUMNS: dict[str, tuple[str, str, str]] = {
    "quality_flags": (
        "int64",
        "xfit",
        "bits of cuphoton.xfit.DipoleQualityFlag (0 when none is set)",
    ),
    **_position_columns("center", "midpoint of the two lobes"),
    **_position_columns("positive", "lobe with positive flux"),
    "separation": ("float64", "xfit", "distance between the lobes (pixels)"),
    "separation_err": (
        "float64",
        "xfit",
        "standard uncertainty of separation (NaN for coincident lobes)",
    ),
    "lobe_flux": (
        "float64",
        "xfit",
        "total flux of each lobe, 2 pi |amplitude| sigma_x sigma_y",
    ),
    "lobe_flux_err": ("float64", "xfit", "standard uncertainty of lobe_flux"),
    "psf_flux": (
        "float64",
        "xfit",
        "forced PSF flux at the source; without a PSF width from "
        "xfit.psf_sigma_px or the refine stage's stars, the one-lobe fit's "
        "flux where fit_model is single, NaN elsewhere and without a "
        "variance plane",
    ),
    "psf_flux_err_fit": (
        "float64",
        "xfit",
        "xFit term of psf_flux_err, given the position and the PSF",
    ),
    "psf_flux_err": (
        "float64",
        "uq",
        "error bar of psf_flux to quote: every term in quadrature (NaN "
        "where its window is not valid)",
    ),
    "fit_model": (
        "object",
        "xfit",
        '"dipole" (two lobes) or "single" (one lobe, for a candidate with '
        "one unsupported lobe whose one-lobe fit is valid; positive_* then "
        "describe that lobe)",
    ),
}
BUDGET_QUANTITIES = (
    "center_x",
    "center_y",
    "positive_x",
    "positive_y",
    "psf_flux",
)
BUDGET_TERMS: dict[str, str] = {
    "corr": "correlated reference noise through the resampling and the "
    "kernel",
    "kfit": "the kernel fit's own uncertainty",
    "kmatch": "kernel mismatch times the reference flux (psf_flux only; "
    "0 for positions)",
    "mis": "residual misalignment (0 for psf_flux)",
}
# Column order is part of the catalog contract: a new column is appended at
# the end of its block, never inserted, so older catalogs stay a prefix.
BUDGET_COLUMNS: dict[str, tuple[str, str, str]] = {
    **{
        f"{q}_err_{t}": (
            "float64",
            "uq",
            f"{q}_err term: {what}"
            + ("; NaN where the factor is undefined" if t == "corr" else ""),
        )
        for q in BUDGET_QUANTITIES
        for t, what in BUDGET_TERMS.items()
    },
    "uq_valid": (
        "bool",
        "uq",
        "with the budget enabled, every computed <q>_err of the row is "
        "defined (false when fewer than half of a required window's pixels "
        "are usable, its correlation factor is undefined, or its total "
        "uncertainty is non-finite; the center requires both lobe windows "
        "to pass separately; other computed quantities' <q>_err stay "
        "defined; unavailable PSF flux is excluded when photometry does "
        "not run). Always true with the budget disabled, which copies "
        "the fit errors",
    ),
    "uq_window_masked": (
        "bool",
        "uq",
        "a valid quantity's window holds a masked pixel: its weighted sums "
        "and closed-form correlation factor use the usable pixels; an "
        "exposure-measured factor can replace a quantity's closed form "
        "(uq_corr_measured)",
    ),
    "uq_corr_measured": (
        "bool",
        "uq",
        "the corr term of at least one quantity of the row uses the "
        "exposure's correlation factor measured at empty positions instead "
        "of the quantity's closed form (summary uq.correlation)",
    ),
    "sky_err_arcsec": (
        "float64",
        "uq",
        "external astrometric uncertainty per axis in arcsec "
        "(uq.sky_astrometry_arcsec; NaN when null), not part of the "
        "pixel-frame error bars",
    ),
    "sky_err_source": (
        "object",
        "uq",
        "provenance of sky_err_arcsec (uq.sky_astrometry_source; missing "
        "when null)",
    ),
    **{
        f"source_{a}{suffix}": (
            "float64",
            "uq",
            f"{what} of the measured lobe whichever its sign: the positive_*"
            " value by default, including brightening sources without an "
            "applied refit; the dipole's negative lobe for a fading "
            "source the one-lobe fit did not replace (its error bars NaN)",
        )
        for suffix, what in (
            ("", "position in pixels relative to (x, y)"),
            ("_err_fit", "fit standard uncertainty"),
            ("_err", "error bar to quote"),
        )
        for a in ("x", "y")
    },
}
CLASSIFY_COLUMNS: dict[str, tuple[str, str, str]] = {
    "logit": (
        "float32",
        "xscan",
        "classifier logit (NaN without a checkpoint)",
    ),
    "probability": (
        "float32",
        "xscan",
        "sigmoid(logit) (NaN without a checkpoint)",
    ),
    "decision": (
        "bool",
        "xscan",
        "probability >= classify.decision_threshold (false without a "
        "checkpoint)",
    ),
}
SKY_COLUMNS: dict[str, tuple[str, str, str]] = {
    "ra": (
        "float64",
        "terminal",
        "degrees, header WCS at the integer candidate pixel",
    ),
    "dec": (
        "float64",
        "terminal",
        "degrees, header WCS at the integer candidate pixel",
    ),
}
IDENTITY_COLUMNS: dict[str, tuple[str, str, str]] = {
    "exposure_id": (
        "object",
        "identity",
        "survey exposure identifier (for example a visit number)",
    ),
    "ccd_id": (
        "object",
        "identity",
        "survey detector identifier (for example a detector name)",
    ),
    "band": ("object", "identity", "filter band"),
    "astrometry": (
        "object",
        "identity",
        "how ra/dec were derived (the survey adapter's label)",
    ),
}


def xfit_columns(
    parameter_names: Sequence[str],
) -> dict[str, tuple[str, str, str]]:
    cols: dict[str, tuple[str, str, str]] = {}
    for name in parameter_names:
        cols[name] = ("float64", "xfit", f"dipole parameter {name}")
        cols[f"{name}_err"] = ("float64", "xfit", f"standard error of {name}")
    cols.update(XFIT_STATUS_COLUMNS)
    return cols


def schema(parameter_names: Sequence[str]) -> dict[str, tuple[str, str, str]]:
    return {
        **BASE_COLUMNS,
        **xfit_columns(parameter_names),
        **UNCERTAINTY_COLUMNS,
        **BUDGET_COLUMNS,
        **CLASSIFY_COLUMNS,
        **SKY_COLUMNS,
        **IDENTITY_COLUMNS,
    }


def empty_table(parameter_names: Sequence[str]) -> dict[str, np.ndarray]:
    """Zero-row columns with the production dtypes, so an empty item merges
    without promotion.
    """
    out: dict[str, np.ndarray] = {}
    for name, (dtype, _, _) in schema(parameter_names).items():
        if name in IDENTITY_COLUMNS:
            continue
        out[name] = np.empty(0, dtype=object if dtype == "object" else dtype)
    return out


def finish_table(
    table: Mapping[str, Any],
    n: int,
    identity_columns: Mapping[str, Any],
    astrometry: str,
    exposure_id: str,
    ccd_id: str,
    parameter_names: Sequence[str],
):
    """Coerce every column to its contract dtype and add identity columns;
    returns a DataFrame.
    """
    import pandas as pd

    sch = schema(parameter_names)
    cols: dict[str, Any] = {
        "candidate_id": np.array(
            [f"cu-{exposure_id}-{ccd_id}-{i:05d}" for i in range(n)],
            dtype=object,
        )
    }
    for name, (dtype, _, _) in sch.items():
        if name in IDENTITY_COLUMNS or name == "candidate_id":
            continue
        if name in table:
            values = np.asarray(table[name])
        elif name in CLASSIFY_COLUMNS or name.startswith("psf_flux"):
            values = (
                np.full(n, False)
                if dtype == "bool"
                else np.full(n, np.nan, dtype=dtype)
            )
        else:
            raise KeyError(
                f"catalog column {name} missing from the worker table"
            )
        cols[name] = values.astype(
            object if dtype == "object" else dtype, copy=False
        )
    df = pd.DataFrame(cols)
    for k, v in identity_columns.items():
        if k in sch and k not in {"exposure_id", "ccd_id", "band"}:
            raise ValueError(
                f"identity column {k!r} conflicts with the catalog schema"
            )
        df[k] = pd.Series([v] * n, dtype=object)
    df["astrometry"] = pd.Series([astrometry] * n, dtype=object)
    return df


def write_parquet(df, path, identity_columns: Mapping[str, Any]) -> None:
    """Write a catalog whose Arrow column types do not depend on its rows.

    pandas infers the Arrow type of a text column from its values. A column
    with no rows, or with only missing values, is then written as ``null``
    and does not concatenate with the same column of another item. Here a
    text column is always ``string`` and a numeric column keeps the dtype
    that ``finish_table`` gave it. An identity extra takes the type of its
    value, and ``null`` when the selection gave none.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    fields = []
    for name in df.columns:
        dtype = df[name].dtype
        if name in identity_columns and not isinstance(
            identity_columns[name], str
        ):
            kind = pa.scalar(identity_columns[name]).type
        elif dtype.kind in "biuf":
            kind = pa.from_numpy_dtype(dtype)
        else:
            kind = pa.string()
        fields.append(pa.field(name, kind))
    table = pa.Table.from_pandas(
        df, schema=pa.schema(fields), preserve_index=False
    )
    pq.write_table(table, path)


def markdown_table(
    parameter_names: Sequence[str] = (
        "amplitude",
        "sigma_x",
        "sigma_y",
        "theta",
        "x_pos",
        "y_pos",
        "x_neg",
        "y_neg",
    ),
) -> str:
    rows = ["| column | dtype | stage | meaning |", "|---|---|---|---|"]
    for name, (dtype, stage, desc) in schema(parameter_names).items():
        rows.append(f"| `{name}` | {dtype} | {stage} | {desc} |")
    return "\n".join(rows)

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Transient chain outputs in cuPhoton 0.2.2

Field names below were read from a `local` run of the 0.2.2 example on a synthetic
pair. Meanings follow the example README.

## Files of a `local` run

| Path under `--output-dir` | Holds |
| --- | --- |
| `items/<item>/catalog.parquet` | the item's candidates, 93 columns with the generic adapter and no extra keys |
| `items/<item>/summary.json` | the item's provenance and diagnostics (next table) |
| `catalog.parquet` | the rows of all successful items |
| `summary.json` | run level: `executor`, `records`, `finalize` (`candidates`, `items`, `failed`), `setup_sec`, `wall_sec`, `worker` |
| `records/<item>.json`, `workers/` | the executor's per-item and per-worker records |

Every item writes the same columns and types, also with zero candidates.

## Per-item `summary.json`

| Key | Holds |
| --- | --- |
| `candidates`, `item_id`, `identity`, `survey` | what ran |
| `timings_sec` | seconds per stage: `read`, `template`, `refine`, `mask`, `xpois`, `detect`, `stamps`, `xfit`, `uncertainty`, `uq`, `xscan`, `terminal_d2h`, `write` |
| `diagnostics.read.receipts` | per file: `path`, `reader` that ran, `requested_reader`, `fallback_reason`, `location`, `hdus`, `decoded_bytes` |
| `diagnostics.read.has_mask`, `has_variance` | which target planes were found |
| `diagnostics.align.footprint_fraction` | finite fraction of the template on the target grid |
| `diagnostics.align.refine` | `mode` (`affine`, `template not refinable`, ...), `matches_after`, star residuals, and `misalignment` with its `reason` when there is no model |
| `diagnostics.detect` | `hotspots`, `candidates`, `edge_margin_px` (half of `stamps.stamp_size`) |
| `psf_sigma_px`, `psf_sigma_source` | PSF width used, from `stars` or `config`, or null when neither exists |
| `template_variance` | whether the reference had a variance plane |
| `uq_terms` | the terms inside `<q>_err`, out of `fit`, `corr`, `kfit`, `kmatch`, `mis` |
| `uq.excluded` | each term left out with its reason, such as `no reference variance plane`, `no target variance plane`, `no PSF width`, `no misalignment model` |
| `uq.undefined_factor`, `uq.rotated_grid`, `uq.invalid_window`, `uq.masked_window` | row counts for each condition |
| `uq.single_candidates`, `uq.single_fitted` | rows eligible for, and replaced by, the one-lobe refit |
| `checkpoint_sha256`, `inference_policy` | null when no checkpoint was given |
| `transfers` | bytes copied to the host, and `intermediate_files: 0` |

`uq` is null for an item with no candidates.

## Catalog column groups

| Columns | Notes |
| --- | --- |
| `candidate_id` | `cu-<exposure_id>-<ccd_id>-<index>` |
| `x`, `y`, `peak_abs_sigma`, `pixel_count`, `peak_value`, `sign` | the hotspot |
| `amplitude`, `sigma_x`, `sigma_y`, `theta`, `x_pos`, `y_pos`, `x_neg`, `y_neg` and `*_err` | dipole fit parameters |
| `converged`, `uncertainty_valid`, `chi_square`, `reduced_chi_square` | fit status |
| `center_x`, `center_y`, `positive_x`, `positive_y` | lobe midpoint and positive lobe, relative to (`x`, `y`), each with `_err_fit`, `_err` and the term columns `_err_corr`, `_err_kfit`, `_err_kmatch`, `_err_mis` |
| `source_x`, `source_y` with `_err_fit`, `_err` | the measured lobe of either sign. NaN errors when a fading row kept the dipole fit |
| `psf_flux`, `psf_flux_err_fit`, `psf_flux_err` and term columns | forced PSF photometry at the source |
| `uq_valid`, `uq_window_masked`, `uq_corr_measured` | error-budget status |
| `logit`, `probability`, `decision` | classifier output |
| `ra`, `dec`, `astrometry` | header WCS at the integer pixel, and its label (`header-wcs`) |
| `exposure_id`, `ccd_id`, `band` and the adapter's `extra_keys` | identity, stored as strings |

`quality_flags` bit values: `UNCERTAINTY_INVALID` 1, `WIDTH_OUT_OF_RANGE` 2,
`LOBE_OUTSIDE_STAMP` 4, `NO_LOBE_AT_CANDIDATE` 8, `LOBES_OVERLAP` 16,
`NEGATIVE_LOBE_UNSUPPORTED` 32, `POSITIVE_LOBE_UNSUPPORTED` 64. Only bit 32 marks a
brightening single source and only bit 64 a fading one. With both set, the row keeps
its dipole values and needs inspection.

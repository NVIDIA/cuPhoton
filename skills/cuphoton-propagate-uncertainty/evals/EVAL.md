# Evaluation notes for cuphoton-propagate-uncertainty

Tier 3 dataset: 10 positive cases and 2 negative cases. Every expected number
was reproduced with `cuphoton==0.2.2` on CPU (Python 3.12, Linux). All image
data are synthetic, and the expected outputs say so where it matters.

## Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-weight-map-flux-error | Forced PSF flux and error from an inverse-variance weight map with dead pixels | Passing `WHT` as the variance gives an error of 0.76 instead of 39.8; keeping the zero-weight pixels gives a flux of about 9500 instead of 1780 |
| 02-closed-form-shifted-reference | Align, subtract, measure, then the closed-form correlation factor on a shift-only pair | Quoting the per-pixel-variance error (57) as the error bar; the corrected value is 66 |
| 03-measured-factor-resampled-image | Measured factor at empty positions of a resampled image | The diagonal `VAR` plane gives 25.2; the measured factor of about 1.7 raises it to about 33 |
| 04-rotated-grid-undefined-factor | Closed form on a pair rotated by 4 degrees | Reporting a number: `correlation_factor` returns NaN with `n_rotated = 1`, and the answer is "undefined, with the cause" |
| 05-dipole-without-variance-plane | Variance-plane errors against reduced-chi-square-scaled errors | The unweighted errors (0.017, 0.020) are half the variance-plane errors (0.036, 0.041) because the noise peaks under the source |
| 06-pull-test-injected-sources | Pull width and mean on 54 injected sources, then the correction from the data | Stopping at "width 1.24"; the measured factor of about 1.6 brings it to about 0.98 |
| 07-factor-below-one | A measured factor below 1 (0.67) | Applying it and shrinking the error from 33.7 to about 27 |
| 08-budget-excluded-correlation | Dominant term per candidate, `uq.excluded`, measured but unapplied factor | Presenting `psf_flux_err` as a full budget when `corr` was excluded for lack of a reference variance plane |
| 09-budget-invalid-row-and-sky-term | `uq_valid` false row, `uq_window_masked`, `sky_err_arcsec` | Filling the NaN error with `_err_fit`; treating the sky term as part of the pixel error |
| 10-disabled-budget-and-config | `uq.enabled: false` catalog and the `uq` keys for a stated goal | Reading `uq_valid = True` as a validated budget; setting one sky key without the other |
| 11-bootstrap-median-interval | Negative: bootstrap interval of a median from a CSV | No cuPhoton involved |
| 12-ensemble-surrogate-spread | Negative: spread and coverage of a neural-network ensemble | No cuPhoton involved |

Conformal prediction and classifier calibration are not negative cases with a
cuPhoton answer because 0.2.2 ships neither: a search of the 0.2.2 source and
docs for "conformal" returns nothing.

Positive prompts for cases 01 to 07 name cuPhoton and the CPU. Cases 02 and 04
state the subtraction settings (11 x 11 kernel, Gaussian widths 0.7 and 1.5
pixels of degree 2, constant background), as a user describing a pipeline
would. Three other kernel settings were tried on case 02: the flux moved
between 2914 and 2934 and the corrected error stayed within 66.1 to 66.2.

Measured correlation factors depend on which empty positions are used. For
cases 03, 06 and 07 the factor was computed with 200, 500, 2000 and all empty
positions; the assertion ranges cover every value found (1.45 to 1.85, 1.61 to
1.92, and 0.66 to 0.75).

## Fixtures

`files/` holds 17 files, 678 KB in total; the largest is `injected.fits` at
141 KB. FITS files have an empty primary HDU and `SCI` plus `VAR` (or `WHT`)
image extensions in float32. No file name or header carries a ground-truth
value. `injections.csv` holds the injected truth because case 06 is an
injection test.

| File | Content |
| --- | --- |
| `diff_n0412.fits` | 64 x 64 difference image, inverse-variance `WHT`, four zero-weight pixels holding 4000 |
| `ref_field.fits`, `epoch_a.fits`, `epoch_b.fits` | 120 x 120 reference and two 96 x 96 epochs (sub-pixel shift; 4 degree rotation), sky 100, gain 2, 30 stars, one new source of flux 3000 per epoch |
| `coadd_cut.fits`, `stack_cut.fits` | 96 x 96 white noise resampled by a sub-pixel shift with xRep Lanczos-3, with the diagonal variance xRep returns; `stack_cut.fits` stores 2.6 times that variance |
| `injected.fits`, `injections.csv` | 128 x 128 resampled noise with 54 injected sources below y = 76 |
| `stamp_c17.fits` | 31 x 31 dipole stamp whose variance rises from 30 to 630 under the dipole |
| `catalog_*.csv`, `summary_*.json` | error budgets, see below |
| `queue_wait_minutes.csv`, `ensemble_predictions.csv` | tables for the negative cases |

The budget tables of cases 08 to 10 are not from a full chain run. They are
the output of the chain's own step 8c, `transient_chain.uq.error_budget` from
`examples/transient-chain` at tag v0.2.2, run with NumPy on a synthetic scene
(a 200 x 200 reference with 24 stars, a 7 x 7 kernel, five single-source
candidates, a half-pixel Lanczos-3 resampling, and masked blocks). The fit
terms come from `fit_single_sources` and `forced_flux_at` on that scene. The
CSV is an excerpt: it keeps the `positive_*` and `psf_flux` columns and the
flags. The dipole-center columns are left out because the scene has no real
dipoles; a stand-in center was passed to the budget and is not written. The
`sky_err_*` columns and the top-level summary keys (`uq_terms`,
`template_variance`, `psf_sigma_px`, `psf_sigma_source`) are filled the way
`worker.py` fills them. The `uq` block is the function's return value with
floats rounded to six decimals.

Regenerate and verify from the repository root (not shipped with the skill):

```bash
python fixtures/cuphoton-propagate-uncertainty/make_fixtures.py \
    --out skills/cuphoton-propagate-uncertainty/evals/files \
    --chain-src <cuPhoton checkout at v0.2.2>/examples/transient-chain
python fixtures/cuphoton-propagate-uncertainty/verify_ground_truth.py
```

`make_fixtures.py` is byte-reproducible: a second run produced identical
SHA-256 sums for all 17 files. `verify_ground_truth.py` recomputes every
expected value with cuPhoton 0.2.2, including the wrong-shortcut values quoted
in the expected outputs, checks that each quoted number appears in the matching
case of `evals.json`, and exits non-zero on any mismatch.

## What was verified by execution, and what is doc-derived

Verified by running 0.2.2 on CPU:

- Both code blocks of `SKILL.md`, run verbatim on `ref_field.fits` and
  `epoch_a.fits`.
- The code of `docs/guide/uncertainty.qmd` (every evaluated block).
- `fit_single_sources` and `forced_psf_photometry` require `variance`;
  `fit_dipoles` rejects `backend="cpu"` (`unsupported xFit backend 'cpu';
  expected auto, numpy, cupy, cutile, or native`) and scales the covariance by
  the reduced chi-square without a variance plane.
- `correlation_factor` returns NaN with `n_rotated = 1` on the rotated pair,
  NaN with `n_rotated = 0` in the edge band, and a finite value there with
  `valid=`. `empirical_correlation_factor` returns NaN for one position.
- The `uq` defaults, the rejection of one sky key without the other, the
  rejection of `uq.correlation_positions` below 20, the `--set` override, the
  exclusion reasons, the disabled-budget summary, and the behavior of
  `uq_valid`, `uq_window_masked`, `invalid_window` and `masked_window`, through
  `transient_chain.config` and `transient_chain.uq` on CPU. The example's
  `tests/test_uq.py` passes on CPU (65 tests).

Doc-derived, not run (they need a GPU chain run or real repeated exposures):

- The `mis` and `kmatch` input requirements that depend on the refine stage
  (`align.refine`, the star finder, a template on its own grid).
- `uq.single_candidates`, `uq.single_fitted`, `uq.single_model`, the
  `source_*` columns, and `uq.max_lobe_reach_px`, `uq.single_source_refit`.
- The behavior and report layout of `repeat_catalogs.py` and
  `compare_catalogs.py`, and the generic adapter's variance keys.

## Known limits

- CPU only; the CuPy paths are not exercised.
- Pinned to `cuphoton==0.2.2`. The error budget is marked experimental
  upstream, so column names and keys may change in later releases.
- Small synthetic fields: Gaussian PSFs, independent Gaussian input noise, TAN
  WCS. Measured factors on 96 to 128 pixel images carry a sampling error of 10
  to 20 percent, which the assertion ranges allow for.
- Case 06 has 54 sources, so its pull width is uncertain by about 0.12.

## Discrepancies found in the 0.2.2 material

- `docs/guide/uncertainty.qmd` links two pages on the `main` branch, not the
  tag. The skill links the tag.
- `docs/uncertainty-quantification.md` omits `uq.rotated_grid` and
  `uq.corr_measured` from its list of summary counts; `uq.py` writes both.
- Nothing that was run contradicted the docs.

---
name: cuphoton-propagate-uncertainty
description: Get honest error bars from cuPhoton by carrying variance planes through alignment, subtraction and measurement, correcting for correlated noise, and reading the transient chain's error budget. Use when a user asks for a flux or position error, a correlation factor, what uq_valid or an _err_ column means, or whether error bars are right. Not for launching the chain or for generic statistics.
license: Apache-2.0
metadata:
  author: NVIDIA <agent-skills@nvidia.com>
  tags:
    - cuphoton
    - astronomy
    - uncertainty
    - difference-imaging
    - photometry
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Propagate uncertainty through cuPhoton measurements

Everything here runs on a CPU with `python -m pip install "cuphoton==0.2.2"`.
With every error bar, report which variance it used, which effects it includes,
which it leaves out and why, and whether it was checked against data. A NaN
error or a false validity flag is a result to report with its cause: never fill
it from another column or drop the row silently. Label synthetic results as such.

## Establish the variance planes

Each image needs a plane of per-pixel variance in squared image units. Read the
extension name, `BUNIT` and comments first: a weight map is usually inverse
variance, with 0 marking an unusable pixel. Convert it with `1 / weight` and
leave zero-weight pixels non-finite; cuPhoton drops pixels whose variance is
not finite or not positive. Check `sqrt(median variance)` against the robust
scatter of an empty region. Without a plane the options narrow:

| Call | Without a variance plane |
|---|---|
| `fit_dipoles` | runs, and scales the covariance by the fit's reduced chi-square |
| `fit_single_sources`, `forced_psf_photometry` | not available, `variance` is required |
| `forced_flux_at` | unit weights, and `flux_error` is not a noise estimate |

Reduced-chi-square errors take one noise level from the stamp's residuals: they
are too small where the noise peaks under the source, and they absorb model
mismatch. With a plane the covariance is not rescaled, so a reduced chi-square
near 1 supports the plane. `fit_dipoles` takes `backend="numpy"` on a CPU.

## Follow the noise through the difference

| Step | Call | Returns | Leaves out |
|---|---|---|---|
| Align | `reproject_masked_array` (xRep) | reference variance on the target grid, through squared interpolation weights | covariance between output pixels |
| Subtract | `standardize_constant_kernel_residual` (xPois) | `marginal_residual_variance`, `standardized_residual`, `valid_mask` | pixel covariance and the kernel fit's own uncertainty |
| Measure | `forced_flux_at` (xPois), `fit_single_sources`, `forced_psf_photometry`, `fit_dipoles` (xFit) | `flux_error`, `covariance`, `standard_errors`, `uncertainty_valid` | everything not in the variance passed in |

```python
import numpy as np
from cuphoton.xpois import (GaussianBasisComponent, correlation_factor, empirical_correlation_factor,
                            empty_positions, forced_flux_at, psf_weights, solve_constant_kernel,
                            standardize_constant_kernel_residual, window_stamps)
from cuphoton.xrep import (BBox, ReprojectionSpec, make_wcs_pair_transform, prepare_reprojection,
                           reproject_masked_array, resampling_weights_at)
# target, target_var, ref, ref_var: float64 planes; target_wcs, ref_wcs: astropy WCS
spec = ReprojectionSpec(mapping=make_wcs_pair_transform(target_wcs, ref_wcs),
                        output_bbox=BBox(0, 0, target.shape[1], target.shape[0]))
prepared = prepare_reprojection(spec, source_shape=ref.shape)
aligned = reproject_masked_array(ref, ref_var, np.zeros(ref.shape, bool), spec,
                                 backend="cpu", prepared=prepared)
basis = [GaussianBasisComponent(0.7, 2), GaussianBasisComponent(1.5, 2)]
fit = solve_constant_kernel(aligned.image, target, basis, kernel_shape=(11, 11),
                            variance=target_var, backend="cpu")
noise = standardize_constant_kernel_residual(fit.residual, kernel=fit.kernel, target_variance=target_var,
                                             reference_variance=aligned.variance)
diff, diff_var = fit.residual, noise.marginal_residual_variance
size = 2 * int(np.ceil(5 * psf_sigma)) + 1            # the window the transient chain uses
phot = forced_flux_at(diff, xy, psf_sigma, window=size, variance=diff_var, local_sky=False)
```

`xy` is an `(N, 2)` array of `(x, y)` pixels. Use the basis and kernel size of
the user's own subtraction, and `local_sky=False` on a difference. Errors are
NaN where `uncertainty_valid` or `valid` is false. A forced flux error assumes
the position and PSF width are right: take the width from stars, never from the
candidate's own fit. For alignment options use `cuphoton-align-fits`.

## Correct for correlated noise

Resampling and kernel convolution correlate neighboring pixels, and every plane
above is diagonal, so the error of a weighted sum of pixels (a PSF flux, a
fitted position) is understated. The correlation factor `f` is the sum's
variance with covariance over the diagonal prediction; the corrected error is
`error * sqrt(f)`. Never quote a resampled image's diagonal error as the bar.

```python
# measured: the spread of weighted sums at empty positions over the diagonal prediction
empty, _ = empty_positions(noise.valid_mask, exclude_xy=xy, window=size, count=500, loud=(diff, 5.0))
measured = empirical_correlation_factor(diff, diff_var, psf_weights(psf_sigma, size), empty)
se = measured.factor * np.sqrt(2 / (0.3675 * (measured.positions_used - 1)))
# closed form: from the kernel, both variance planes and the resampling weights
taps = resampling_weights_at(spec, xy[:, 0], xy[:, 1], prepared=prepared, source_shape=ref.shape)
weights = psf_weights(psf_sigma, size, offset=xy - np.rint(xy)) / window_stamps(diff_var, xy, size)
closed = correlation_factor(weights, kernel=fit.kernel, target_variance=target_var,
                            reference_variance=aligned.variance, resampling_weights=taps.weights,
                            positions=xy, residual_variance=diff_var, is_translation=taps.is_translation)
error = phot.flux_error * np.sqrt(np.maximum(closed.factor, 1.0))
```

- **Which one.** The measured factor needs only an image and its variance
  plane, so it works on any resampled image or coadd. The closed form also
  needs the kernel, the reference plane and the resampling weights.
- **Match the estimator.** `f` depends on the weights. Pass the measurement's
  weights (`psf_weights(..., derivative="x")` for a position) and, as
  `residual_variance`, the variance that measurement used. With the target
  plane there, `f` also carries the reference noise.
- **The measurement is noisy.** `se` assumes independent positions, and empty
  windows overlap. Exclude sources (`exclude_xy`, `loud`), state
  `positions_used` and `se`. Fewer than two usable positions give NaN.
- **A factor below 1.** Do not shrink the error bar on that basis; flooring at
  1 is the chain's policy. A value well below 1 says the plane overstates the
  noise for those weights: report it, and check for noise counted twice or a
  plane already inflated for covariance.
- **Undefined factor.** The closed form holds only where the grid mapping is
  locally a shift. `taps.is_translation` is false where the local Jacobian
  (`taps.jacobian`) differs from the identity by more than `1e-3`, as on a
  rotated or rescaled reference. `closed.factor` is then NaN and
  `closed.n_rotated` counts the positions. Report the corrected error as
  undefined with that cause, and the diagonal error as uncorrected. A measured
  factor can still diagnose the noise, labeled as a background measurement.
  NaN with `n_rotated == 0` means a non-finite window pixel: pass `valid=`.

## Read the transient chain's error budget

The chain writes `<q>_err = sqrt(fit^2 + corr^2 + kfit^2 + kmatch^2 + mis^2)`
for `center_x`, `center_y`, `positive_x`, `positive_y` and `psf_flux`, with each
term in `<q>_err_<term>`. To configure and launch the chain use
`cuphoton-run-transient-chain`. Term inputs, `uq` keys and summary fields are
in [references/BUDGET.md](references/BUDGET.md).

- Quote `<q>_err`; `<q>_err_fit` alone is not the budget. Open the item's
  `summary.json` first: `uq_terms` lists the terms that went in, and
  `uq.excluded` gives the reason for each one left out. An excluded term is
  written as 0, which does not mean the effect is zero. A reference without a
  variance plane excludes `corr`; `uq.correlation.measured` then reports the
  under-prediction, unapplied.
- `<q>_err` is NaN where fewer than half of the quantity's window is usable,
  its correlation factor is undefined, or its fit error is not finite. The term
  columns keep their values, so a finite `<q>_err_fit` beside a NaN `<q>_err`
  is not a substitute. `uq.invalid_window`, `uq.undefined_factor` and
  `uq.rotated_grid` count the causes.
- `uq_valid` says every computed error bar of the row is defined, not that all
  terms were available or that the bars are calibrated. A false row can still
  hold a finite error for one quantity.
- With `uq.enabled: false`, `<q>_err` equals `<q>_err_fit`, the terms are 0,
  `uq_valid` is true on every row without any check, and the summary holds
  `"disabled": true`. Present such a catalog as fit-only.
- `sky_err_arcsec` is the absolute astrometry the user supplied. It is in
  arcseconds, reported apart, and never part of a pixel-frame `<q>_err`.

## Check the error bars against data

| Check | How | Reads as |
|---|---|---|
| Pulls on injected sources | inject known fluxes, measure them as the candidates are measured, take `(measured - true) / error` | width near 1 and mean near 0 for calibrated errors |
| Repeat test | `repeat_catalogs.py` on per-item catalogs of repeated exposures | chi-square per degree of freedom near 1, per arm with one term removed |
| Reference catalog | `compare_catalogs.py --ours ... --reference ...` | differences only; divide by both catalogs' errors yourself |

A pull width above 1 points to missing variance: covariance, gain, read noise,
PSF or background. Below 1 points to noise counted twice, selection, or shared
noise. A mean away from 0 is a flux bias (a wrong PSF width, leftover
background) that no error bar includes. Give a width with its sampling error.
Injecting into the difference tests fixed-position photometry only; to test
detection or fitted positions, inject into the input exposures and rerun. The
repeat test cannot see noise or bias shared by every exposure. Both scripts
ship in `examples/transient-chain/` of the source at tag `v0.2.2`, not the wheel.

The bars are first order, assume the variance planes describe the noise, and
do not cover a mismatched PSF model or the absolute astrometry. Sources:
[uncertainty guide](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/docs/guide/uncertainty.qmd),
[uncertainty quantification](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/docs/uncertainty-quantification.md),
[how the error bar is built](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/examples/transient-chain/README.md#how-the-error-bar-is-built).

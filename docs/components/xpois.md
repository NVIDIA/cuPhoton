# xPois

`cuphoton.xpois` fits PSF-matching kernels and differential backgrounds,
then subtracts a matched reference from a target image. It implements
Alard-Lupton-style Gaussian-polynomial bases for constant two-dimensional
kernels, a global separable alternating solver, and a spatially varying
separable ALS model. An experimental spatial Gaussian-polynomial model is
available through Python and the fitting CLI. Its CLI group is
`cuphoton xpois`.

## Install and smoke test

```bash
# CUDA 13
uv sync --locked --extra dev --extra gpu --extra viz
uv run python examples/run_quickstarts.py --component xpois --require-gpu

# CPU
uv sync --locked --extra dev --extra viz
uv run python examples/run_quickstarts.py \
  --component xpois --profile cpu
```

Backend selection is solver-specific. For the constant solver, `auto` prefers
CuPy, then CPU; cuTile remains explicit and experimental. For spatial ALS,
`auto` prefers CuPy when it has a usable CUDA device and otherwise uses the
CPU reference implementation. Explicit `cupy` selection requires a
usable CuPy runtime and raises an error when that requirement is unmet. The
spatial Gaussian-polynomial model follows the same automatic selection rule
and also supports explicit `native` execution. Automatic selection never
chooses its native backend.

For real images and constant two-dimensional kernels, explicit
`backend="native"` uses the [native imaging extension](../packaging.md)
for preparation, weighted fitting,
FFT convolution and diagnostics. `solve_constant_kernel_device` retains its
results in CuPy-owned buffers without compiling CuPy kernels. Native kernels
must have both dimensions greater than one; use `backend="cupy"` for
length-one kernels. Boolean and real binary fit masks are supported.
The native background polynomial degree must be between 0 and 31.
`build_compact_source_stamp_mask(..., backend="native")` also performs source
filtering and scoring in precompiled CUDA, while retaining ordered host
selection. Automatic backend selection is unchanged.

## Repeated constant-kernel fits

For a dense native fit, pass `projection="separable"` to
`solve_constant_kernel` to evaluate the Gaussian-polynomial basis with FP64
line filters. The default `projection="dense"` gathers the selected patches
and is useful for sparse stamp masks. When several exposures use the same
reference, prepare its projected planes once. Each exposure supplies its own
target, variance and fit mask. Pass the same basis and kernel options used
at preparation. Native imaging requires device or managed buffers on the active
GPU. For host inputs, use CuPy with its experimental unified-memory
programming mode disabled (the default).

```python
from cuphoton.xpois import (
    GaussianBasisComponent,
    prepare_constant_kernel_reference,
    solve_constant_kernel,
)

components = [GaussianBasisComponent(1.5, 2), GaussianBasisComponent(3.0, 1)]
prepared = prepare_constant_kernel_reference(reference, components)
for target, variance, mask in exposures:
    fit = solve_constant_kernel(
        prepared, target, components, variance=variance, fit_mask=mask,
        backend="native",
    )
    consume(fit.residual)
```

`prepared.nbytes` gives the device storage retained by the snapshot. To
overlap independent host exposures, use a bounded pipeline on the same GPU.
It yields host results in input order. `latency_ms` measures time from input
staging until the result is ready. `delivery_latency_ms` also includes the
wait for earlier results and for the caller to advance the iterator.

```python
from cuphoton.xpois import ConstantKernelPipeline

with ConstantKernelPipeline(
    prepared, components, depth=2,
) as pipeline:
    for exposure in pipeline.solve(exposures):
        consume(exposure.result.residual)
```

Choose the projection and concurrency for the mask density, device-memory
budget and required delivery latency. The [GPU measurements and adoption
guidance](../../examples/benchmarks/xpois_ozaki/RESULTS.md) also cover the
high-background photometry checks and the separate blank-sky uncertainty
diagnostic.

## Input and output contract

The reference and target are same-shaped 2D FITS or NPY images. The optional
CLI variance is target variance and must align with them. Optional masks must
also align. Kernels and auto-selected stamps use odd dimensions. See
[Data and artifact contracts](../data-artifacts.md#xpois-image-pairs).

A successful run persists `matched.npy`, `residual.npy`, `fit_mask.npy`, and
`background.npy` plus `summary.json`. Constant-kernel fits save `kernel.npy`.
Spatial ALS fits instead save the line bases and coefficient fields plus
`kernel_center.npy`, a clearly named preview evaluated at the image center.
Spatial Gaussian-polynomial fits save the two-dimensional basis kernels,
shape, photometric and background coefficients, the photometric-scale image,
and `kernel_center.npy`. Their summary records the Chebyshev terms and parent
coordinate domain needed to reconstruct a kernel at another position.
Auto-stamp fitting also saves the selected-region metadata.

## FITS reading

GPU workflows use `--fits-reader auto` to decode supported FITS images with
xDR. Use `--fits-reader astropy` for CPU decoding or `--fits-reader xdr`
to require xDR. With `--backend cpu`, automatic reading uses Astropy.
The option also applies to batch, MPI and Dragon execution. NPY inputs keep
their existing loading path.

FITS commands accept `--xdr-postprocess`, `--xdr-gzip-decoder`, and
`--xdr-decompression-backend` when xDR is the active reader. Python workflows
and `BatchFitOptions` accept the corresponding `xdr_options` keys
`postprocess`, `gzip_decoder`, and `decompression_backend`. For a CUDA-only
decoding comparison, pass `--xdr-decompression-backend cuda` or
`xdr_options={"decompression_backend": "cuda"}`. See
[xDR runtime choices](xdr.md#runtime-choices) for all values and automatic
capability selection.

Configure batch choices through the command flags or `BatchFitOptions`;
they apply to every pair and are retained by MPI and Dragon workers.
Omitted keys use xDR defaults. These controls leave the `fits_reader` policy
in charge of reader selection.

Image, variance and mask HDU selection stays the same. `summary.json` records
`fits_reader` and `fits_reads`, including the reader used and any fallback.
The standalone fitting workflows retain host input arrays: xDR accelerates
FITS decoding and copies decoded arrays back to the host before fitting.
The [persistent imaging pipeline](xscan.md#persistent-xpois-xfit-and-xscan-pipeline)
instead retains decoded images on the worker GPU. Measure reader time and
complete fit time separately.

## Fit and subtract

```bash
uv run cuphoton xpois fit-kernel \
  --reference /path/to/reference.fits \
  --target /path/to/target.fits \
  --variance /path/to/variance.fits \
  --auto-stamp-mask \
  --backend auto \
  --output-dir /path/to/runs

uv run cuphoton xpois subtract \
  --reference /path/to/reference.fits \
  --target /path/to/target.fits \
  --solver spatial-als \
  --spatial-degree 2 \
  --flux-conserve \
  --backend cupy \
  --output-dir /path/to/runs

uv run cuphoton xpois subtract \
  --reference /path/to/reference.fits \
  --target /path/to/target.fits \
  --variance /path/to/target-variance.fits \
  --fit-mask /path/to/calibration-mask.npy \
  --solver spatial-gaussian-polynomial \
  --basis-sigmas 1.1,2.2 --basis-degrees 2,1 \
  --kernel-height 15 --kernel-width 15 \
  --spatial-degree 2 --photometric-degree 0 --background-degree 1 \
  --condition-limit 1e12 \
  --backend native \
  --output-dir /path/to/runs
```

`fit-kernel` and `subtract` share the same solve but use different workflow
names. `--solver constant` remains the default. Use `--fit-mask` for a
reviewed binary NPY selection, or `--auto-stamp-mask` with an odd stamp size
for compact-source selection.

`--solver spatial-gaussian-polynomial` is available for `fit-kernel` and
`subtract`. It independently controls the kernel-shape field with
`--spatial-degree` (default 2), the kernel sum with `--photometric-degree`
(default 0), and the differential background with `--background-degree`
(default 0). `--condition-limit` defaults to `1e12`. This model always uses
zero-sum shape corrections and a separately fitted photometric field, so
`--flux-conserve` and the `--als-*` controls are rejected. Its supported
backends are `cpu`, `cupy`, `native` and `auto`. Batch execution and
`benchmark-backends` support the constant and spatial-ALS models.

Spatial ALS runs that reach the sweep budget persist their artifacts and
exit with status 0. The command prints a warning, and `summary.json` and
`evaluation.json` record `converged: false`. Raise `--als-iterations` or enable
`--flux-conserve`, then verify convergence before accepting the fit.

Inspect the fitted kernel sum (`kernel_sum_center` for either spatial model),
fit-pixel count, residual distribution and source-scale residuals before
accepting a subtraction. Gaussian-polynomial summaries record
`fit_objective` and `fit_weighting`: supplying `--variance` selects
target-variance weights, and omitting it selects uniform weights. They do
not label the objective as `chi2` or report ALS convergence iterations.

## Compare and review

Both fitting commands generate numeric hotspot metadata and, when Bokeh is
installed, an interactive HTML review by default. Add `--no-review` to skip
these artifacts and their preparation. The summary records
`review_enabled=false` and retains the fitted arrays, fit metrics, mask
metadata, and input paths. Keep the input files available to generate the
HTML later with `review-bokeh --run-dir /path/to/run`.

For large frames, including 4096 by 4096 images, inspect the summary's
`review_generation_and_write_sec` separately from `solve_sec`: review work
can exceed the solve time. Automatic stamp selection also processes the
image and contributes to `preprocess_sec`; `--no-review` still performs that
selection when requested. Hotspot significance uses the robust residual
noise measured inside the fit region, so changing the fit mask changes the
noise unit used by the review.

Residual-hotspot and mask-component summaries group labeled foreground
pixels once, avoiding a full-image scan for every component. Component
statistics retain raster order and the input residual dtype, including
`mean_residual`. Equal peaks select the first pixel in raster order; equal
component ranks retain labeling order before `max_regions` truncation.

```bash
uv run cuphoton xpois benchmark-backends \
  --reference /path/to/reference.fits \
  --target /path/to/target.fits \
  --reference-hdu 1 --target-hdu 1 \
  --variance /path/to/target.fits --variance-hdu 3 \
  --mask-policy strict --reference-mask-hdu 2 --target-mask-hdu 2 \
  --auto-stamp-mask --auto-stamp-size 31 --auto-stamp-count 5 \
  --auto-peak-percentile 99.5 \
  --solver spatial-als \
  --backends cpu,cupy \
  --reference-backend cpu \
  --repeats 5 \
  --output-dir /path/to/runs

uv run cuphoton xpois evaluate-subtraction --run-dir /path/to/run
uv run cuphoton xpois review-bokeh --run-dir /path/to/run
```

`benchmark-backends` applies the same image masks, variance, crops, and fit
selection as `fit-kernel` and `subtract`. Explicit `--fit-mask` and
`--auto-stamp-mask` are mutually exclusive. With a crop, an explicit NPY mask
may have the full image shape or the cropped shape; the commands select the
same pixels from either form.

The summary records the effective `fit_pixel_count` per backend, fit-region
selection metadata, mask policy, and HDU/crop choices. Each backend saves its
effective fit mask as an NPY artifact. Report these settings and pixel counts
with speedups: whole-frame and compact-source fits measure different workloads.

`setup_timings.load_seconds` measures input reads and
`setup_timings.preprocess_seconds` measures masking and selection. Neither is
part of the repeated `solve_seconds` measurements, which include solving and
applying the kernel. Benchmark artifacts separate timings from numerical
comparisons. Device work is synchronized for measured iterations. Bokeh review is optional and can be
rebuilt from the numeric run.

## Separable-kernel Python APIs

The curated Python API provides a separable solver. The constant CLI model
uses a full two-dimensional kernel:

```python
from cuphoton.xpois import GaussianBasisComponent, solve_separable_kernel

components = (
    GaussianBasisComponent(sigma=1.5, degree=2),
    GaussianBasisComponent(sigma=3.0, degree=1),
)
fit = solve_separable_kernel(
    reference,
    target,
    components,
    variance=variance,
)
print(fit.converged, fit.iterations, fit.kernel.shape)
```

`solve_constant_kernel`, Gaussian-basis builders, background helpers, stamp
helpers, and the result dataclasses are also exported from
`cuphoton.xpois`.

`solve_spatial_als` fits a different model. At pixel `p`, its kernel is the
outer product `K_p(v, u) = V_p(v) H_p(u)`, with Chebyshev coefficient fields
for both line profiles. Each axis has one profile, including when the basis
uses multiple Gaussian widths, so each realized kernel has rank at most one.
Shapes such as a sum of distinct circular Gaussians or a rotated anisotropic
PSF generally require a nonseparable model such as `solve_constant_kernel`.
The returned result exposes the local kernel through `kernel_at(y, x)`:

```python
from cuphoton.xpois import SpatialALSConfig, solve_spatial_als

fit = solve_spatial_als(
    reference,
    target,
    components,
    variance=variance,
    fit_mask=fit_mask,
    config=SpatialALSConfig(spatial_degree=2, flux_conserve=True),
    backend="auto",
)
center_kernel = fit.kernel_at(
    (reference.shape[0] - 1) / 2,
    (reference.shape[1] - 1) / 2,
)
```

`backend="cpu"` selects the NumPy reference implementation,
`backend="cupy"` requires a usable CUDA device, and `backend="auto"` uses CuPy
when available before falling back to CPU. Inputs and returned arrays remain
NumPy host arrays, and both implementations perform the fit in FP64.

Each kernel axis must have at least as many pixels as the line basis has
functions; the CLI default basis has six, so the spatial model needs
`--kernel-height` and `--kernel-width` of at least 7, and the solver rejects
smaller kernels with a message naming the first failing axis, its length,
and the number of basis functions.

ALS means alternating linear least squares. The solver alternates linear
updates to the horizontal and vertical profiles using NumPy or CuPy. Callers
supply already registered images and an optional variance image. A fit mask
or explicit `(y, x)` sample positions can select the fit region; when
neither is supplied, all valid pixels in the centered-kernel interior are
fitted. Repeated positions are retained as multiplicity weights. Explicit
positions raise an error if any requested target, variance, or source
footprint is non-finite; mask and default selection use valid pixels. The
calling pipeline supplies camera calibration, PSF measurement, source
selection, astrometric registration, and unit interpretation, including
calibration-derived masks, variances, or fit samples. Flux conservation is
opt-in, matching the existing xPois CLI convention. When enabled, spatial
basis corrections are zero-sum and the signed kernel sum is one fitted,
position-independent scale. With flux conservation disabled, `flux_scale` is
the vertical reference multiplier; evaluate `kernel_at(y, x)` for the local
kernel sum and photometric scale. Near dependence between reference and
correction profiles can cause poor conditioning or slow convergence. Use
`--flux-conserve` (or `flux_conserve=True`) for the spatial model unless a
position-dependent kernel sum is required.

`SpatialALSConfig.tolerance` (`--als-tolerance`) is the relative
penalized-objective change that stops the alternating updates early. A
tolerance of `0` disables that stop: the fit runs to `max_iterations` or stops
at the numerical objective floor. Reaching that floor sets `converged` to
true; exhausting the iteration budget sets it to false.

The CuPy backend accelerates one spatial fit on one GPU. MPI and Dragon can
schedule those fits across complete image-pair items, but do not shard one fit
across GPUs. Keep single-fit solver time separate from orchestration and I/O
when comparing executors.

## Spatial Gaussian-polynomial model

`solve_spatial_gaussian_polynomial_kernel` is an experimental CPU, CuPy and
native CUDA implementation of a spatial Gaussian-polynomial kernel model.
Its fixed Gaussian-polynomial basis, built from isotropic Gaussian envelopes,
represents nonseparable kernel modes. The ALS outer-product family also
represents kernels outside this fixed basis. The model follows the
spatial-kernel lineage of
[Alard (2000)](https://arxiv.org/abs/astro-ph/9903111), with independently
controlled photometric-scale, kernel-shape, and background fields as described
by [Bramich et al. (2013)](https://arxiv.org/abs/1210.2926). Integrations use the
array, coordinate, and weighting contracts described below. Import this
experimental API from its defining submodule:

```python
from cuphoton.xpois import GaussianBasisComponent
from cuphoton.xpois.spatial_gaussian_polynomial import (
    SpatialKernelDomain,
    SpatialGaussianPolynomialKernelConfig,
    solve_spatial_gaussian_polynomial_kernel,
)

components = (
    GaussianBasisComponent(sigma=1.1, degree=2),
    GaussianBasisComponent(sigma=2.2, degree=1),
)
fit = solve_spatial_gaussian_polynomial_kernel(
    reference,
    target,
    components,
    kernel_shape=(15, 15),
    variance=target_variance,
    source_variance=reference_variance,
    fit_mask=fit_mask,
    spatial_domain=SpatialKernelDomain(
        array_origin_yx=(crop_y0, crop_x0),
        normalization_bbox=(0, detector_height, 0, detector_width),
    ),
    config=SpatialGaussianPolynomialKernelConfig(
        shape_degree=2,
        photometric_degree=0,
        background_degree=1,
        condition_limit=1e12,
    ),
    backend="native",
)
local_kernel = fit.kernel_at_local(local_y, local_x)
parent_kernel = fit.kernel_at_parent(detector_y, detector_x)
```

`SpatialGaussianPolynomialKernelFitSamples` can replace `fit_mask` when an
upstream source or stamp-selection stage needs to preserve exact pixel rows.
It accepts local `(y, x)` positions and optional positive
`relative_precision`. Each measurement must appear once; duplicate pixels
raise an error. The result reports `fit_objective`, the weighted residual sum
under the named `fit_weighting` policy.
`target_variance` weighting gives a chi-square-form objective; statistical
calibration also requires valid target variances and applicable model
assumptions.

Precisely, the minimized objective is
`J = sum_i relative_precision_i * residual_i**2 / target_variance_i`, with
each omitted factor set to one. Relative precision enters at its supplied
scale. Source variance contributes to diagnostics, and the nominal degrees of
freedom are the number of unique fitted pixels minus the number of fitted
parameters.

The model fits all fixed two-dimensional Gaussian-polynomial basis terms
jointly in one convex weighted linear solve. The first, unit-sum basis carries
the photometric-scale field; every remaining basis has zero sum and describes
kernel shape, preserving the kernel sum during shape variation. All
backends use the same unregularized block QR reduction and raise an error for
ill-conditioned fits. Before the solve, a separate check rejects basis
kernels or design columns that cancel to rounding noise, such as a duplicated
component; this check complements the column-scaled condition number.
Chebyshev fields are evaluated in an explicit parent pixel-coordinate
domain. By default, each non-singleton input axis spans `[-1, 1]`; a singleton
axis maps to `0`. Supplying the crop origin and half-open parent bounding box
gives fitted coefficients the same coordinate interpretation across cutouts.
Callers associate this pixel domain with their detector and WCS metadata.
Result methods distinguish local-array from parent pixel coordinates
explicitly: local-frame evaluation is limited to the fitted array, while
parent-frame evaluation accepts coordinates between the first and last
pixel centers of `normalization_bbox`, inclusive. For a bounding box `(y0,
y1, x0, x1)`, this means `y0 <= y <= y1 - 1` and `x0 <= x <= x1 - 1`,
including fractional positions between centers. For a cutout it
extrapolates the fitted fields beyond the array within these bounds.

The CPU path is the same-model numerical reference. `backend="cupy"`
executes the two-dimensional basis contraction and FP64 block QR on one GPU.
Explicit `backend="native"` uses the
[native imaging extension](../packaging.md) for basis projection, bounded
FP64 block QR, matched-image reconstruction and source-variance propagation.
It transfers the small reduced QR factor to the shared CPU condition check
and triangular solve. Row chunks bound the design-matrix scratch storage;
the full design matrix is never materialized. CuPy still owns device
allocations and transfers, so native execution requires both a usable CuPy
CUDA 13 runtime and an extension built with spatial fitting support. Missing
native support raises an error. Inputs and returned arrays remain NumPy host
arrays. `backend="auto"` chooses CuPy when a usable CUDA device is available
and CPU otherwise.

Native library handles and scratch buffers are reused per host thread and
CUDA device. Scratch retains its largest requested capacity until that thread
exits.

The native backend supports images and basis arrays containing at most
2,147,483,647 elements each. It also checks that each QR work chunk fits
within its 32-bit indexing limits and rejects dimensions beyond those limits.

CLI artifacts preserve the model in `basis_kernels.npy`,
`shape_coefficients.npy`, `photometric_coefficients.npy` and
`background_coefficients.npy`. The `spatial_gaussian_polynomial` summary
contains each field's ordered `(x_degree, y_degree)` Chebyshev terms and
`spatial_domain`. Evaluate those fields in that domain and combine the
unit-sum basis with the photometric field and the remaining bases with their
shape fields to reconstruct the local kernel. `photometric_scale.npy` stores
the local kernel sum at each image pixel, while `kernel_center.npy` previews one
position. With a CLI crop, the domain retains the original full-image bounds
and the crop's origin; coefficients keep their parent-pixel interpretation.

`variance` supplies target-only weights for the fit objective. When
`source_variance` is also supplied, the result propagates independent source
pixel variances through each position-dependent fitted kernel and reports
`propagated_source_variance`, `marginal_residual_variance`, and
`marginal_standardized_residual`. These diagnostics use the coefficients from
the target-weighted fit and report NaN wherever a source-variance footprint is
missing. They describe marginal pixel variance for a fixed fitted model. The
residual retains cross-pixel correlations; a proper-difference or calibrated
detection-significance analysis requires additional treatment of those
correlations and fit uncertainty.

Source variance is currently a Python-only input. CLI variance diagnostics
use target variance alone and save `marginal_residual_variance.npy` and
`marginal_standardized_residual.npy` when it is supplied. Scientific model
selection requires representative held-out measurements of subtraction
quality, PSF adequacy and residual structure; backend parity establishes the
numerical implementation of the selected model.

## Fixed-kernel marginal noise diagnostics

The survey-neutral Python API can propagate a reference variance plane through
an already fitted constant kernel and combine it with target variance:

```python
from cuphoton.xpois import (
    standardize_constant_kernel_residual,
    summarize_standardized_residuals,
)

noise = standardize_constant_kernel_residual(
    fit.residual,
    kernel=fit.kernel,
    target_variance=target_variance,
    reference_variance=reference_variance,
    valid_mask=evaluation_mask,
)
standardized = noise.standardized_residual
statistics = summarize_standardized_residuals(
    standardized[None, ...],
    valid_mask=noise.valid_mask[None, ...],
)
print(statistics.pixel_pooled.cardinal_lag1_rho)
```

This is a fixed-kernel marginal-diagonal calculation. The reference variance
is convolved with `kernel**2`; a non-unit kernel sum therefore applies its own
photometric scaling. The calculation uses the completed fit's residual and
leaves its weights and chi-square unchanged. The computation runs in CuPy
when the planes or the kernel are CuPy arrays (direct `cupyx.scipy.ndimage`
sums, no host round trip) and in NumPy otherwise. The standardized residual
describes marginal noise under a fixed-kernel, independent-pixel model.
Whitening or calibrated significance requires additional treatment of
neighboring-pixel covariance, reference-target covariance, resampling
covariance, and fitted-kernel uncertainty. Prefer held-out pixels when
assessing fit quality.

`summarize_standardized_residuals` reports the RMS, the demeaned standard
deviation (the population root mean square of residuals centered on each
stamp's valid-pixel mean), and cardinal, diagonal, and radius-three lag
diagnostics for each stamp and for all valid pixels pooled together. The
pooled summary weights stamps by their valid pixels or lag-endpoint pairs; use
`per_stamp` when an equal-stamp aggregation is required. `radius3_rho_rms` is
an unweighted RMS of 24 noisy per-lag correlations, so white noise does not
drive it to zero. Gaussian white-noise simulations give a complete-stamp
floor of roughly 0.47 at the 4-by-4 minimum (where the corner lags rest on a
single pair), 0.16 at 8-by-8, and 0.03 at 32-by-32. For large stamps the
sampling contribution is about
`sqrt(mean(1 / N_lag))` over the per-lag pair counts. Per-stamp centering
also induces negative correlations: pooling many complete, independent
white-noise stamps with `N` pixels each makes each lag correlation approach
`-1 / (N - 1)`. The pooled correlation RMS therefore stays near 0.067 for
4-by-4 stamps even as the pair counts grow. Compare stamp sizes and masks
as well as pair counts, using a matching white-noise baseline. These
diagnostics do not whiten the residual, estimate a covariance model, set
acceptance thresholds, or calibrate statistical significance.

## Kernel-fit covariance and the variance it adds

`standardize_constant_kernel_residual` treats the fitted kernel as fixed.
Near a bright reference source the uncertainty of the fitted kernel and
background adds variance to every residual pixel. `kernel_fit_covariance`
returns the covariance of the fit coefficients and `kernel_fit_variance`
carries it to a residual pixel, or to a weighted sum of residual pixels such
as a PSF-weighted flux:

```python
from cuphoton.xpois import kernel_fit_covariance, kernel_fit_variance

cov = kernel_fit_covariance(
    fit,
    reference=reference,
    target_variance=target_variance,
)
added = kernel_fit_variance(
    cov,
    reference=reference,
    positions=positions,  # (N, 2) x, y target pixels
    weights=psf_weights,  # optional (N, s, s) stamps
)
```

The plain form is `(A^T W A)^-1` over the fit pixels, `A` the design matrix
of the reference convolved with each basis kernel plus the background terms
and `W = 1 / target_variance`, the weights the fit used; no reduced
chi-square scaling is applied. `H = A^T W A` is accumulated in chunks as in
the solve, without materializing the full design matrix.

The resampled reference also carries noise, which the residual contains but
the fit's weights omit. Passing `reference_variance` (the resampled
reference variance in squared reference units, the plane
`standardize_constant_kernel_residual` takes; the division by the
resampling gain `sum(resampling_weights**2)` happens inside) together with
one `(k, k)` stamp of `resampling_weights` selects the sandwich form
`H^-1 (H + M) H^-1`, `M = U diag(V) U^T` with row `j` of `U` the footprint
of the weighted design column `W A_j` on the reference's source pixels
through the kernel and the resampling weights, and `V` the source-pixel
variance. The stamp is the weights as applied to the source neighbors,
`resampled[p] = sum_q weights[q] source[p + q - c]`; a stamp symmetric
under point reflection gives the same result in either orientation. The
sandwich uses one resampling stamp for every fit pixel, so on a grid that
rotates or scales against the reference's it is an approximation, and it
holds `U` as one full-size image per coefficient in memory. The footprints
are built in chunks of coefficients (at most `chunk_elements` float64
values of coefficient images per chunk, `2**26` by default; one batched
convolution each, kernel and stamp composed, at the next fast FFT length).
Array memory on a 4096 x 4096 frame with 11 coefficients: `U` is 1.5 GB, a
chunk is 4 images (0.5 GB) with 0.6 GB spectra and transforms at the padded
4320 x 4320 size, and the sandwich peaks near 5.2 GB (the plain form near
1.0 GB). `kernel_fit_variance` (`chunk_elements` complex values of response
spectra per chunk, `2**24` by default) and `correlation_factor` are batched
over positions in chunks whose memory does not depend on the frame size
(near 0.6 GB and under 10 MB per chunk for 21 x 21 weights and a 15 x 15
kernel). Every chunk of a call has the same size, the last one padded with
zeros, so one FFT plan serves them all. On CuPy, cuFFT plan work areas come
on top of these figures. Padding to the next fast length keeps them small;
at an odd full length cuFFT would fall back to a Bluestein plan whose work
area runs to several GB. `scripts/bench_kernel_uncertainty.py` times the
three calls on a detector-sized frame on NumPy or CuPy (`--chunk` sets both
budgets), reporting the allocation high-water mark and the plan cache size
on CuPy.

The result records `form` and `covariance_represented: True`. The added
variance at a position is `gamma^T C gamma`, `gamma` the residual's
response to each coefficient, and `NaN` where a stamp and its kernel
footprint leave the image. Host and device fit results are accepted; the
computation runs in CuPy when the fit's arrays or `reference` are CuPy
arrays and in NumPy otherwise. `window_stamps(plane, positions, size)` cuts
the `(N, s, s)` windows of any plane around `(x, y)` positions, `NaN` (or
`fill`) outside the image; it is the window convention of
`kernel_fit_variance`.

## Correlation factor of weighted sums

The marginal plane treats the resampled reference pixels as independent.
The interpolation that put the reference on the target grid correlates
neighbors, and the kernel correlates them further, so a PSF flux, a position
or an aperture (all weighted sums of residual pixels) has a variance the
diagonal plane under-predicts. `correlation_factor` gives the ratio in closed
form for any weights. The variance inputs are the full planes, cut here
around `positions` with `window_stamps`, or stamps already cut on the same
windows:

```python
import numpy as np

from cuphoton.xpois import (
    correlation_factor,
    empirical_correlation_factor,
    psf_weights,
    resampling_variance_factor,
)

offset = positions - np.rint(positions)  # (N, 2) sub-pixel (dx, dy)
flux_weights = psf_weights(psf_sigma, 21, offset=offset)  # (N, 21, 21)
result = correlation_factor(
    flux_weights,  # or derivative="x" weights for a position
    kernel=fit.kernel,
    target_variance=target_variance,  # full plane
    reference_variance=reference_variance,  # full plane, resampled units
    resampling_weights=resampling_weights,  # (N, k, k) at the positions
    positions=positions,  # (N, 2) x, y target pixels
)
flux_error = flux_error * np.sqrt(result.factor)
```

For weights `w` the factor is
`(sum(w**2 V_target) + Var(sum_p w_p (K * R)_p)) / sum(w**2 V_D)`, with
`V_D` the diagonal residual variance (`marginal_residual_variance` of
`standardize_constant_kernel_residual` when passed as `residual_variance`,
otherwise `target_variance + reference_variance * sum(kernel**2)`, the same
plane under a flat reference variance). `reference_variance` is the
resampled reference variance in squared reference units, the plane
`standardize_constant_kernel_residual` takes; its division by the resampling
gain `sum(resampling_weights**2)` happens inside. The reference part of the
factor is the source-pixel variance, the `w**2`-weighted mean of that
quotient over the window, times the squared footprint of `w` on the source
pixels through the kernel and the resampling weights. Target pixels are
taken as independent.

The result records `covariance_scope: "reference_resampling_and_kernel"`,
`target_pixels_independent: True` and `n_rotated`. `factor` and
`pixel_ratio` (the same ratio for one residual pixel, mixed with the target
term) are `NaN` where any stamp of a window is not finite, where the
resampling stamp is all zero, or where the position's `is_translation` flag
is false: the closed form holds where the mapping between the grids is
locally a translation, and the flag is the one the resampling weights'
provider returns. `resampling_variance_factor` is the reference-term ratio
for one residual pixel alone, 1 for independent reference pixels.

A window that holds a masked pixel keeps its factor when the caller passes
`valid`, `(N, s, s)` booleans or a boolean plane cut around `positions`.
With `positions`, every two-dimensional validity array is a full image
plane, even when its dimensions equal the stamp size; use `(1, s, s)` to
share one validity stamp across positions. The masked pixels get zero
weight and need no finite variance, and the result's
`n_masked` counts them per position. The factor is a ratio of two quadratic
forms in the weights, so renormalizing the remaining weights (as the
estimator does over the unmasked pixels) does not change it. A window with
every pixel masked gets `NaN`. On a 21 px window
with PSF-flux or PSF-derivative weights (`psf_sigma` 2), a masked column at
4 px or more from the center moves the factor by under 10%, and at 1 to
3 px by up to 12% (17% for a masked half-plane whose edge is 1 px from the
center); what fraction of a window may be masked is the caller's rule, read
from `n_masked`.

`empirical_correlation_factor` measures the same factor on an image: the
squared robust spread of the weighted sums at empty positions over their
diagonal prediction, returned with the number of positions used and the
plain variance ratio. It checks the closed form on any image, and tells
whether a survey's variance plane already carries the correlation.

Several weightings of the same windows (a flux and the two position
derivatives, say) share the window cuts and, in `kernel_fit_variance`, the
basis response: pass them as `(N, q, s, s)` weights to `correlation_factor`
or `kernel_fit_variance` and read `(N, q)` results, the same numbers as `q`
calls with `(N, s, s)` weights.

## Measurements shared by consumers

Three measurements that every consumer of a subtraction needs, on NumPy or
CuPy planes:

```python
from cuphoton.xpois import empty_positions, forced_flux_at, kernel_centroid

cx, cy = kernel_centroid(fit.kernel)  # pixels; NaN for a zero-sum kernel
positions, n_loud = empty_positions(
    noise.valid_mask,
    exclude_xy=candidates_and_stars,  # (M, 2) x, y to keep one window from
    window=21,
    count=1000,
    loud=(fit.residual, 5.0),  # residual pixels beyond 5 robust sigmas
)
photometry = forced_flux_at(
    fit.residual, positions, psf_sigma, window=21, variance=variance,
    local_sky=False,
)
```

`kernel_centroid` is the kernel's first moment about its center pixel, the
shift the fitted kernel applied to the reference; one host transfer of three
values. `empty_positions` returns up to `count` usable pixels more than one
window (Chebyshev distance) from every excluded position and from every
loud pixel, taken at evenly spaced ranks over the empty pixels in raster
order (a cumulative count and a `searchsorted`, no random draw and no
compress), with the number of usable pixels the loud rule removed; the two
counts are the one host transfer. `forced_flux_at` cuts windows of a full
plane with `window_stamps`, subtracts each window's median when `local_sky`
is true (a plane with sources, such as the matched reference), builds the
Gaussian with `psf_weights` at the sub-pixel offsets and hands the stamps to
`cuphoton.xfit.forced_psf_photometry`, whose result it returns. Set
`weighting="uniform"` to give each usable pixel equal weight in that fit
and propagate the supplied pixel variances into the flux error.

Two review selectors take the same NumPy or CuPy planes.
`build_compact_source_stamp_mask(image, variance=..., stamp_size=31,
max_stamps=5)` ranks local maxima of the median-filtered image by
significance and compactness and returns the fit mask in the image's array
module with host diagnostics (centers, scores, threshold).
`residual_hotspot_table(residual, robust_sigma=sigma, threshold_sigma=5.0,
max_regions=None)` labels the connected pixels at or above the threshold and
returns host columns (`pixel_count`, `peak_y`, `peak_x`, `centroid_y`,
`centroid_x`, `peak_abs_sigma`, `peak_residual`, `mean_residual`, and the
bounding box `y0`, `y1`, `x0`, `x1`) sorted by peak sigma then size;
`identify_residual_hotspots` returns the same rows as records with
`max_regions=8` by default. Both functions reduce on the device and move only
the selected rows to the host.

## Distributed image-pair batches

`fit-batch` assigns complete, independent reference/target pairs to GPU
workers. Each worker performs the complete kernel solve for its assigned pair
on one GPU. The two required selection flags name different layers:

| Flag | Selects | Values |
| --- | --- | --- |
| `--executor` | process placement, lifecycle, and result aggregation | `mpi`, `dragon` |
| `--backend` | the numerical fit implementation inside each worker | `cupy`, `cutile` |

The command uses one solver and one set of fit options for every pair in a
batch. Select either the constant-kernel workflow or the spatial ALS workflow
for the whole run; per-pair solver overrides are not supported. For spatial
ALS, each worker solves one complete image pair on one GPU; the coefficient
solve is not distributed across workers.

The distributed command requires an explicit GPU backend from the table and
its runtime dependencies. `--backend auto`, CPU fallback, and options for a
different executor raise errors. Inspect the complete surface with:

```bash
uv run cuphoton xpois help fit-batch
```

### Runtime dependencies

The Dragon executor requires [DragonHPC](https://dragonhpc.github.io/dragon/doc/_build/html/index.html)
(Python distribution `dragonhpc`, import `dragon`) in the same Python
environment as cuPhoton on every participating node. The `dragon` extra
installs the runtime and keeps it in the project lock:

```bash
uv sync --locked --python 3.13 --extra gpu --extra dragon
```

The [DragonHPC 0.14.2 wheels](https://pypi.org/project/dragonhpc/0.14.2/#files)
support cuPhoton's Python 3.12 and 3.13 environments on Linux x86-64 and
AArch64 with glibc 2.28 or newer. Dragon has no Python 3.14 wheel yet;
requesting the extra there fails installation rather than silently omitting it.

Use the installed `.venv/bin/dragon` launcher with the examples below.
Keep `--extra dragon` when resynchronizing a checkout environment. Use the
same cuPhoton environment and DragonHPC version on every node. Each run
records the DragonHPC version it discovers. See the
[runtime notices](../../THIRD_PARTY_NOTICES.md#optional-distributed-runtime-inventory)
for licensing and installation details.

The MPI executor uses an external MPI or scheduler launcher. Collective
aggregation (`--aggregation-mode mpi`) also requires the `mpi` extra:

```bash
uv sync --locked --extra gpu --extra mpi
```

The extra installs mpi4py, while the MPI implementation and matching launcher
remain site-provided. Follow the [mpi4py installation instructions](https://mpi4py.readthedocs.io/en/stable/install.html)
when a site-specific build is needed. Shared-file aggregation does not import
mpi4py: it exchanges results through the filesystem, with the external
launcher managing processes. Install the selected runtime on every node.

### Manifest and storage contract

Both executors consume the same strict JSON or YAML manifest and run the same
xPois item function. Manifests use resolved filesystem paths:

```yaml
schema: cuphoton.xpois.image-pairs/v2
pairs:
  - id: detector-0001
    reference: /shared/input/reference-0001.fits
    target: /shared/input/target-0001.fits
    reference_hdu: 1
    target_hdu: 1
    variance: /shared/input/variance-0001.fits
    variance_hdu: 1
    fit_positions: /shared/input/fit-positions-0001.npy
```

`fit_positions` is optional and spatial-ALS-only. It contains post-crop
integer `(y, x)` rows; repeated rows remain repeated so overlapping source
stamps retain their multiplicity weighting. Version 2 adds this field; version
1 manifests remain accepted and retain their original canonical hash.

Within a spatial-ALS batch, different pairs can use `fit_mask` or
`fit_positions`, but a pair cannot supply both. Preflight reads each position
file to validate its dtype and coordinates before item execution; the assigned
worker reads it again for the fit. Position arrays are not cached in the
coordinator or sent through Dragon queues.

Inputs and output roots must be visible at the same paths on every node. Every
rank must resolve `--output-dir/--name` to the same final run directory.
Loading a manifest captures each unique input's resolved path, byte size, and
nanosecond modification time. That identity is checked during preflight and
before and after each item. The manifest SHA-256 binds both the canonical pair
entries and this captured identity, and MPI ranks require the same digest
before run setup. This metadata-based identity check scales to multi-gigabyte
inputs. Use an immutable dataset version or an external content checksum to
bind the run to exact input contents.

Work is assigned as deterministic input-byte-balanced whole-item shards.
Scientific arrays stay on shared storage; only compact rank or worker results
are aggregated. Runs are immutable. Use a new `--name` for each new attempt.
The marker-only recovery retry described below must reuse the existing
`--name` and `--attempt-id`.

Spatial ALS supports only `cupy` in this GPU-only command. Selecting
`cutile` with `--solver spatial-als` fails before either executor launches.
Both executor routes accept `--solver spatial-als --spatial-degree 2`
to select the spatial model.

### Launch with MPI

An external `mpirun` or Slurm `srun` establishes the rank topology. With Open
MPI, use the installed `cuphoton-openmpi-rank-exec` helper so every child
narrows `CUDA_VISIBLE_DEVICES` before Python, `mpi4py`, or a CUDA-aware MPI can
initialize CUDA:

```bash
: "${CUDA_VISIBLE_DEVICES:?must enumerate the allocated GPUs}"
mpirun -n 4 \
  --map-by slot \
  --bind-to none \
  -x CUDA_VISIBLE_DEVICES \
  .venv/bin/cuphoton-openmpi-rank-exec -- \
  .venv/bin/cuphoton xpois fit-batch \
  --executor mpi \
  --backend cupy \
  --manifest /shared/manifests/fixed-32.yaml \
  --output-dir /shared/results/xpois-mpi \
  --name fixed-32-mpi4 \
  --aggregation-mode mpi
```

The parent visibility mask must enumerate the allocation in local-rank order.
The helper validates that mask and Open MPI's local rank metadata, preserves
the allocation in `CUPHOTON_ALLOCATED_CUDA_VISIBLE_DEVICES`, selects one token,
then executes the requested command. Place the helper immediately after the
launcher, before any shell or Python process.

Rank zero opens and validates every manifest input before execution. Other
ranks load the manifest and stat its inputs to agree on the same digest and
assignment through metadata checks. Collective consensus broadcasts the
root-validated digest; file mode publishes it in the ready marker. A root
preflight failure prevents either mode from starting work. Each rank still
verifies input identity when executing its assigned items.

Collective startup errors are exchanged before rank-context setup, and every
rank verifies a root-written nonce through the resolved run directory before
GPU work starts. The launcher owns termination for MPI import and
initialization failures as well as later process exits. Configure it to
terminate the remaining collective ranks when any task exits; with
Slurm use `srun --kill-on-bad-exit=1` (or the site's equivalent) for
`--aggregation-mode mpi`. Open MPI must retain its fail-fast policy for a
nonzero or lost rank. The launcher also handles signals, process aborts, and
failures before MPI initialization.

`--aggregation-mode mpi` requires a compatible `mpi4py` installation.
`--rank-setup-timeout-sec` bounds shared-filesystem metadata handoffs: setup
markers, collective rank/record visibility before terminal audit, and staged
file-rank visibility before promotion. It applies to both aggregation modes,
defaults to 600 seconds, and must be identical on every rank. The launcher's
fail-fast policy governs MPI collectives. Each metadata phase has one shared
absolute budget covering all ranks and artifacts.

`--aggregation-mode files` instead exchanges rank metadata through the shared
output filesystem; give every rank the same explicit `--name` and one unique
shared `--attempt-id` for that launch. File-mode ownership additionally binds
ranks to the launcher's PMIx namespace or direct Slurm job and numeric step.
A nested `mpirun` uses its PMIx namespace. For other launchers, set a fresh
token before each launcher invocation and propagate it unchanged to every
rank:

```bash
CUPHOTON_MPI_LAUNCH_ID="$(python -c 'import uuid; print(uuid.uuid4().hex)')" \
  mpirun -x CUPHOTON_MPI_LAUNCH_ID ...
```

Use one shared token per launch. Launch ownership isolates rank staging and
preflight records. `--rank-timeout-sec` applies to file aggregation,
defaults to 3600 seconds, and must also be identical on every rank. It
bounds rank zero's wait for peer completion markers after rank zero finishes
its own shard, so size it above the worst expected completion skew between
rank zero and the slowest peer. The default aggregation mode is `mpi`;
select `files` explicitly for file aggregation. Rank zero claims the attempt
identity atomically and rejects reused IDs. Recovery supports an exact retry
after `summary.json` committed but the terminal attempt-marker write failed.
Rank zero validates the regular marker, ready record, run record, summary,
manifest, options, topology, and timeouts, then repairs only that marker and
directs the operator to the existing immutable summary. Interrupted attempts
without a committed summary are retained for inspection; restart with a new
`--name` and `--attempt-id`. Operators control cleanup of this retained
evidence. The output root's `.mpi-attempts/` directory holds the atomic
attempt marker and retained per-rank preflight, staging, and completion
evidence outside the immutable run directory. File-mode ranks publish their
completion marker last. Before any promotion, the coordinator requires
consistent completion and rank status, regular JSON evidence, and real local
output trees for successful items; symlinks and missing success artifacts
stay in staging and fail the run. In both executors, a failed item can
retain partial output under `items/`. Consumers must check its terminal
record before using that output. The coordinator promotes artifacts from a
completed, validated rank into the immutable run directory before writing
its summary. Results arriving after the timeout remain outside the audited
run. If a shared-filesystem rename fails mid-promotion, the failed summary
records `PartialRankPromotion` and lists the paths already published.

With file aggregation, rank zero owns the evidence timeout, terminal batch
status, and authoritative launcher exit code. Nonzero ranks return zero after
publishing their completion markers, even when their local shard failed, so
rank zero can finish collecting and persisting the launch-wide failure
evidence. With collective aggregation, rank zero broadcasts the terminal
decision and a failed batch raises consistently on every rank.
File aggregation requires a launch policy that lets rank zero finish the
audit after peers publish their evidence and return. Peer processes and their
GPU allocations remain active after a file-mode evidence timeout. Configure a
scheduler wall-time limit or use job-level cancellation for hung ranks; the
launcher owns remote-process termination and may wait for those ranks after
rank zero has exited.

When Slurm already gives each task singleton GPU visibility, it can launch the
unified command directly:

```bash
srun --nodes=2 \
  --ntasks=16 \
  --ntasks-per-node=8 \
  --gpus-per-task=1 \
  --gpu-bind=single:1 \
  .venv/bin/cuphoton xpois fit-batch \
  --executor mpi \
  --backend cupy \
  --manifest /shared/manifests/fixed-32.yaml \
  --output-dir /shared/results/xpois-mpi \
  --name fixed-32-mpi16 \
  --aggregation-mode files \
  --attempt-id fixed-32-mpi16-attempt-1
```

The manifest must contain at least one image pair per task. An empty MPI shard
raises an error before execution.

### Launch with Dragon

The checked-in wrapper routes the same `fit-batch` command with
`--executor dragon`. The following launch selects TCP explicitly for
both infrastructure and overlay transport. Verify transport availability
for your installation before launching a distributed workload:

```bash
.venv/bin/dragon -m -N 2 -w slurm -t tcp -o tcp \
  examples/xpois/dragon_batch.py \
  --backend cupy \
  --manifest /shared/manifests/fixed-32.yaml \
  --output-dir /shared/results/xpois-dragon \
  --name fixed-32-dragon16 \
  --max-workers 16 \
  --worker-timeout-sec 3600
```

Here `-m` is Dragon's multi-node override. The Dragon coordinator enumerates
the allocation's actual hosts and GPU IDs, places one ProcessGroup worker per
selected GPU, and verifies singleton visibility before importing the numerical
backend. `--max-workers`, `--worker-timeout-sec`, and
`--result-timeout-sec` apply only to this executor.

For a single-node launch, use `-s` instead of `-m -N 2 -w slurm`, while
retaining `-t tcp -o tcp` to select TCP transport.

### Repeat a batch in persistent workers

Add `--warmup-rounds` or `--measure-rounds` to the same `fit-batch` command
to measure repeated passes over the manifest. For example, the Dragon wrapper
can run one warmup and three measured rounds on a single node:

```bash
.venv/bin/dragon -s -t tcp -o tcp examples/xpois/dragon_batch.py \
  --backend cupy --manifest /shared/manifests/fixed-32.yaml \
  --output-dir /shared/results/xpois-dragon --name repeated-dragon \
  --max-workers 4 --warmup-rounds 1 --measure-rounds 3
```

Use the same two flags with a collective MPI launch:

```bash
mpirun -n 4 --map-by slot --bind-to none -x CUDA_VISIBLE_DEVICES \
  .venv/bin/cuphoton-openmpi-rank-exec -- \
  .venv/bin/cuphoton xpois fit-batch --executor mpi \
  --backend cupy --manifest /shared/manifests/fixed-32.yaml \
  --output-dir /shared/results/xpois-mpi --name repeated-mpi \
  --aggregation-mode mpi --warmup-rounds 1 --measure-rounds 3
```

File aggregation does not support synchronized rounds.
Omitting both flags preserves the ordinary single-pass execution and artifact
layout. Supplying either flag opts in; unspecified warmup and measured counts
default to zero and one respectively.

The same processes and GPU assignments remain alive across rounds. Every
round runs the ordinary image-pair workflow, including input identity checks,
input reads, host preparation, device transfers, numerical processing, and
output writes. Imports, CUDA contexts, and runtime caches can stay warm; input
arrays are not held on the device between rounds. Worker readiness includes
GPU identity initialization, so zero warmup rounds does not mean cold CUDA.
These are independent-image batch timings, not one image split across GPUs.

Each round retains its normal outputs and audits under
`rounds/warmup-0000/`, `rounds/measure-0000/`, and subsequent numbered
directories. Its run ID identifies both the parent invocation and the round.
The root `summary.json` contains a `benchmark` report with round receipts,
phase-tagged failures, explicit timing definitions, and measured minimum,
median, and maximum. An interrupted round can leave partial artifacts without
a complete receipt.
A failed warmup or measured round invalidates the aggregate. Dragon also
requires successful worker exits and cleanup before accepting an aggregate.
Failed and slow rounds remain in the evidence; no automatic
outlier removal or relabeling as warmup occurs. A failed round stops further
rounds after the normal shard processing and audits.

`batch_wall_sec` starts before the coordinator releases a round and ends when
all completion receipts arrive. It includes the normal durable item/worker
record writes but excludes subsequent coordinator artifact audits. Readiness
and function-level elapsed time are reported separately; Dragon also records
process-group join and cleanup times. MPI process exit and finalization occur
after the report, so check the launcher's status as well.
`worker_wall_max_sec` is the longest worker-local round duration. Subtracting
it from batch wall time gives a mixed remainder that includes scheduling,
communication, and publication; it is not a transport-only measurement.
External launch-to-exit wall time still requires timing the launcher.

Dragon places each command queue on its consuming worker's host so idle
workers do not occupy remote receive slots on the coordinator. Transport
selection remains a launcher option; `--executor dragon` cannot change the
transport of an already running Dragon session. The worker wall-time limit
covers the entire invocation, including warmups and all measured rounds.

See [Dragon transport and performance](../dragon-performance.md) for native HSTA TCP
launch options, consumer-local queues in the persistent executors,
and measurement boundaries.

### Results and limits

Both routes print a compact result containing the executor, run ID, run
directory, summary path, and terminal status. Durable per-item records and
the final summary audit missing, duplicate, unexpected, malformed, failed,
and assignment-inconsistent results. After an ordinary item error, the
worker continues with the remaining items in its shard. Any item, rank,
worker, or audit failure makes the batch command return nonzero after
evidence is persisted. Declared worker record-write errors still fail the
run and are reported under `shard_result_audit.write_failed_shards`,
separately from evidence mismatches. The MPI rank-result audit reports
trustworthy workload and setup failures in separate fields, apart from
malformed or identity-inconsistent rank evidence. Valid record-write
failures appear in `rank_result_audit.write_failed_ranks` and fail the run
even when a record became visible before durability failed. GPU identity
comparison prefers UUID when both peers report one and otherwise uses PCI
identity only on the same host. Partial lookup failures are retained as
warnings when a stable identifier survives, while an incomparable same-host
pair still fails closed.

For an MPI/Dragon comparison, stage one immutable manifest before timing and
hold the allocation, filesystem, cache policy, cuPhoton revision, numerical
backend, and fit options constant. Rotate launch order and compare exact output
artifacts, exactly-once records, GPU placement, clean exits, complete launcher
wall time, coordinator or rank work time, and per-item phase timings.

Select and configure the launcher before each batch. Each GPU processes
complete image pairs. After failed work or a dead process, start a new run
and inspect its terminal status before consuming outputs. The exact
marker-recovery retry described above repairs the terminal marker and exits
nonzero with an error that names the existing immutable summary.

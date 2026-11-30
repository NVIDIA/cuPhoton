# A survey's images on the GPU, end to end, under one persistent worker per GPU

One worker per GPU takes a target image from FITS bytes to a scored candidate catalog without
writing an intermediate file. A survey adapter reads the target and template planes to device
memory through the FITS reader you choose (xDR GPU decode, Astropy, or automatic); xRep, XPOIS,
the detector, xFit and XScan then work on device arrays. Headers, control data, diagnostics
and the final catalog use host memory as detailed in the per-stage table below. cuPhoton's
executors place the workers locally, under Dragon, or under MPI.

The example uses the cuPhoton development APIs in this checkout. Install the library and
example together from the same checkout. The shipped `config.yaml` holds the parameters
of the file-based reference chain on Rubin DP1; with a different `survey:` block the same
chain runs on other FITS surveys.

```
launch.py                   CLI: --executor local|dragon|mpi, --set block.key=value overrides
config.yaml                 every stage's parameters, validated at load; io.reader and survey.name live here
transient_chain/config.py      the config schema: defaults, required keys, value checks, --set overrides
transient_chain/fitsio.py      PlaneReader: auto | xdr | astropy on top of cuphoton.core.fits_io, with read receipts
transient_chain/surveys/       SurveyAdapter protocol; rubin.py (DP1 layout), generic.py (any FITS pair by parameters)
transient_chain/worker.py      the persistent worker: read -> template -> refine -> mask -> XPOIS -> detect -> stamps -> xFit -> XScan
transient_chain/ops.py         stage operations on NumPy or CuPy arrays (star finder, affine, hotspots, fit mask, stamps)
transient_chain/uq.py          the error budget per candidate: the terms behind <q>_err (step 8c)
transient_chain/catalog.py     the catalog column contract (same columns and dtypes for every item)
transient_chain/workload.py    selections -> WorkItems -> WorkloadSpec; run_local, run_distributed
compare_catalogs.py         match two catalogs by position and report differences
repeat_catalogs.py          link one detector's detections across repeated exposures and test the error bars
tests/                      host tests: ops against cuPhoton's reference code, config, adapters on synthetic FITS, catalog schema
```

## Choosing the processing path

Three choices are yours; the defaults pick the best path the environment supports.

| Choice | Where | Options | Default |
|---|---|---|---|
| FITS reader | `io.reader` | `auto`: xDR GPU decode when the file is a lossless GZIP tile-compressed or raw image and the GPU dependencies are present, Astropy otherwise; `xdr`: insist on the GPU decoder, fail before reading pixels when a file cannot take it (RICE, scaled, quantized, BLANK); `astropy`: host decode, then copy to the device | `auto` |
| Executor | `--executor` | `local`: this process, one GPU; `dragon`: one persistent worker per GPU, placed and audited by Dragon; `mpi`: one worker per rank under `mpirun` | required |
| Star finder | `align.star_finder` | `gpu`: device peaks with windowed centroids; `daofind`: photutils DAOStarFinder on host copies (the reference chain's path) | `gpu` |

Every item's `summary.json` records which reader each file took (`diagnostics.read.receipts`:
reader, fallback reason, HDUs, compression, bytes), so a run's provenance states the path, not
the request.

## What stays on the GPU and what does not

| Step | Device arrays | Host traffic |
|---|---|---|
| Read | target image, mask, variance and every template plane; GZIP tiles inflated by nvCOMP under xDR | FITS headers (WCS, mask-plane cards); under `astropy` the decoded planes cross once |
| Template | Lanczos-3 reprojection of each source onto the target grid, mean over sources, bad bits OR-ed | the WCS mapping on a coarse grid (Astropy is CPU-only; xRep expands it on the device) |
| Refine | each image median-subtracted and smoothed once; star finding on both images and the rebuilt template; per-star centroid errors and widths | two star lists of at most `align.max_stars` rows and two low-threshold peak lists (counted in `control_bytes`); affine least squares, misalignment model, PSF width |
| Mask | bad pixels to NaN; compact-source fit mask | ranking of a few hundred peaks |
| XPOIS | `solve_constant_kernel_device`, residual | chi2, dof, condition number |
| Detect | hotspot rule (threshold, 4-connected label, per-component peak and centroid) | the hotspot table |
| Stamps | search, template = search minus difference, difference; per-stamp noise-match factor | none |
| xFit | `fit_dipoles_device` on float64 difference stamps, weighted by the target variance, with masked and nonfinite pixels excluded | none |
| Budget | the kernel-fit covariance once per item, then per candidate the correlation windows, forced fluxes and kernel-fit terms | candidate positions for the misalignment model, kept-star fluxes and variances for the kernel-mismatch solve, and validity flags |
| XScan | DLPack handoff of the scaled stamps to Torch, `predict_tensors` | none |
| End | one packed download: positions, fit parameters, uncertainties, logits, probabilities | `catalog.parquet` and `summary.json` per item |

`summary.json` splits host traffic into `transfers.terminal_bytes` (the catalog),
`control_bytes` (star lists, hotspot table, candidate filter, and budget control
payloads downloaded to the host) and `diagnostic_bytes`
(cross-correlation windows), and records `intermediate_files: 0`.

After the affine fit, the refine stage measures the stars matched on the rebuilt template
(`ops.measure_matched_stars`). A star with another peak above 5 sigma within one box width
(`align.star_box_px` pixels) in either image is dropped: a neighbor moves the two centroids by
different amounts and inflates a chip-wide rms. For each remaining pair it measures the standard
error of both centroids, propagated from the pixel variance through the windowed centroid, and
the target star's second-moment width; a pair whose centroid error is not finite is dropped and
counted (`stars_nonfinite_dropped`).

The misalignment model (`ops.fit_misalignment`) is fitted only in affine mode and only with the
`gpu` star finder, whose centroids the error model describes (`daofind` centroids are skipped with
`reason: "daofind centroids"`). It is the affine fit with its covariance from the centroid noise,
the excess residual as a quadratic field across the image (one constant per axis with fewer than
30 stars) and outliers clipped at 5 sigma. `variance(x, y)` includes the squared remaining affine and
quadratic displacement because this diagnostic fit does not correct the template or catalog
positions. The worker keeps the model for the later stages. The summary under
`diagnostics.align.refine.misalignment` records `model` (`"polynomial"`, `"rms"`, or `null` with
a `reason`), the star counts, the residual rms and the excess and image-center sigma in pixels.
The template has no variance plane, so its centroid noise is counted as excess.

When at least one kept target star has a finite width, `ops.psf_width` computes the clipped
median and its standard error, written under the same diagnostics key as `psf_width`. When
`xfit.psf_sigma_px` is null that width is the one the uncertainty stage uses, and `summary.json`
records it as `psf_sigma_px` with `psf_sigma_source: "stars"` (`"config"` for a configured width,
`null` when no width is available).
Without a width, accepted one-lobe fits supply their signed flux and fit error. On all other
rows, `psf_flux` and its errors are NaN.

## Prerequisites

1. cuPhoton with the `gpu` extra (CuPy, xDR dependencies, Torch, photutils) and
   `catalog` for catalog tables, plus `dragon` or `mpi` for those executors;
   Python 3.12 or 3.13 (Dragon has no 3.14 wheel). Follow
   `docs/getting-started.md` for development environment setup and
   `docs/components/xdr.md` for the xDR native extension. From the root of this development
   checkout, install both packages in editable mode:
   ```bash
   uv pip install -e '.[gpu,catalog]' -e examples/transient-chain
   ```
   Use `'.[gpu,catalog,dragon]'` or `'.[gpu,catalog,mpi]'` for the corresponding executor.
   The example uses `pyyaml`, `pandas`, `pyarrow`, `astropy` and `scipy`, supplied
   by cuPhoton and its `catalog` extra.
   The host tests run without a GPU, from this directory, with the `dev`,
   `photometry` and `catalog` extras installed:
   ```bash
   CUDA_VISIBLE_DEVICES= pytest tests
   ```
2. A selections file (next section) and the survey's FITS files.
3. Optional: an image-only triplet XScan checkpoint with `image_size` equal to `stamps.stamp_size`
   (51 in the shipped config). Checkpoints with xFit fusion features are rejected: this worker
   scores stamps only. Without `--checkpoint-dir` the chain stops after xFit and the classifier
   columns are NaN or false.

## The selections file

`{"selections": [ ... ]}` with one object per target image (a bench `{"shards": [...]}` is
accepted too). The keys depend on `survey.name`.

For `survey.name: rubin`: `visit`, `detector`, `band`, `visit_image`, and either
`template_coadds` (a list of coadd patch files, mosaicked onto the visit grid) or `template_fits`
(a template already on the visit grid). `date`, `tract`, `patch` and `physical_filter` are
copied into the catalog when present.

For `generic`: the keys named in `survey.params` (see "Other surveys").

One entry of each form:

```json
{
  "selections": [
    {
      "visit": 2024121000367,
      "detector": "R22_S00",
      "band": "r",
      "physical_filter": "r_03",
      "date": 20241210,
      "tract": 7850,
      "patch": 17,
      "visit_image": "/data/dp1/visit_image/2024121000367/visit_image_R22_S00.fits",
      "template_coadds": [
        "/data/dp1/template_coadd/7850/17/r/template_coadd.fits",
        "/data/dp1/template_coadd/7850/18/r/template_coadd.fits"
      ]
    },
    {
      "expnum": 123456,
      "ccdnum": "N4",
      "band": "g",
      "image": "/data/decam/c4d_123456_N4_ooi_g.fits",
      "weight": "/data/decam/c4d_123456_N4_oow_g.fits",
      "mask": "/data/decam/c4d_123456_N4_ood_g.fits",
      "template": "/data/decam/templates/field_42_N4_g.fits"
    }
  ]
}
```

The second entry is for `survey.name: generic` with identity keys `expnum`, `ccdnum`, `band`,
`target.path_key: image` and `template.path_key: template`.

Every entry is validated before any GPU work: a missing key or a missing file is reported with
the entry index and the first missing path. `--only CCD` or `--only CCD/EXPOSURE` (repeatable)
selects entries by identity (`R22_S00`, `R22_S00/2024121000367`).

## Run

Local, one GPU, no launcher (smoke test or parity run):

```bash
python examples/transient-chain/launch.py --executor local --selections sel.json \
    --checkpoint-dir /path/to/run --output-dir out --only R22_S00/2024121000367
```

Dragon, one node, one worker per GPU. The script must be started by the `dragon` launcher
(`-s` single node, `-t tcp -o tcp` the transport; see the library's `docs/dragon.md`):

```bash
dragon -s -t tcp -o tcp examples/transient-chain/launch.py --executor dragon \
    --selections sel.json --checkpoint-dir /path/to/run --output-dir runs --name probe --max-workers 4
```

MPI, one prebound GPU per rank (Open MPI; `cuphoton-openmpi-rank-exec` is installed with the
library; `docs/distributed-execution.md` has the Slurm form). Under a one-task Slurm allocation
you may need `--allow-run-as-root --oversubscribe`, and preloading the venv's `libnccl.so.2`
keeps Torch from binding to an older NCCL the MPI stack loaded first:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -n 4 --map-by slot --bind-to none -x CUDA_VISIBLE_DEVICES \
    cuphoton-openmpi-rank-exec -- python examples/transient-chain/launch.py --executor mpi \
    --selections sel.json --checkpoint-dir /path/to/run --output-dir runs --name probe-mpi
```

Override any config value without editing the file: `--set io.reader=astropy`,
`--set align.star_finder=daofind`, `--set xfit.solver.max_evaluations=400`. Add
`--warmup-rounds 1 --measure-rounds 2` (dragon and mpi) for the executor's benchmark layout
(outputs under `rounds/`). Flags that do not apply to the chosen executor are rejected.

Output per item: `items/<CCD>-v<EXPOSURE>/{catalog.parquet,summary.json}`; per run or round:
`catalog.parquet` (all items), the executor's `summary.json`, and under `local` the executor's
per-item `records/`. All three executors print the same block on exit: items, failed item ids,
candidate count, catalog path.

## Configuration

`config.yaml` is validated at load: unknown blocks or keys are rejected, required keys are
named, odd sizes and enumerations are checked, and every default lives in
`transient_chain/config.py`, not in the worker. The blocks:

| Block | What it controls | Keys worth knowing |
|---|---|---|
| `io` | FITS reader | `reader: auto\|xdr\|astropy` |
| `survey` | which adapter reads the files | `name: rubin\|generic` (required, no default), `params` (adapter-specific; see below) |
| `align` | template refinement | `refine`, `star_finder`, `star_fwhm_px`, `star_threshold_sigma`, `max_stars`, `star_box_px`, `centroid_iterations`, `match_radius_px`, `verify_radius_px`, `min_affine_matches`, `min_shift_matches`, `mapping_grid_step`, `xcorr_window_px` |
| `subtract` | XPOIS and the fit mask | `kernel_height`, `kernel_width`, `basis_sigmas`, `basis_degrees`, `background_degree`, `flux_conserve`, `template_bad_dilation_px`, `auto_stamp_*` (mask selection), `auto_background_filter_size`, `auto_peak_filter_size`, `auto_compact_core_size` |
| `detect` | hotspot rule | `threshold_sigma`, `min_pixels` |
| `stamps` | stamp cutting | `stamp_size` (odd; equals the checkpoint's `image_size`) |
| `xfit` | dipole fits, quality flags, forced photometry | `mode`, `compute_dtype`, `solver` (LMConfig: `f_tol`, `x_tol`, `g_tol`, `max_evaluations`, `initial_damping`, `damping_increase`, `damping_decrease`), `psf_sigma_px` |
| `uq` | the error budget behind `<q>_err` | `enabled`, `kernel_fit` (the kernel fit's own term, one covariance per item), `max_lobe_reach_px` (largest center-to-lobe distance with a center error bar; default 32), `measure_correlation` and `correlation_positions` (the factor measured at empty positions; at least 20), `sky_astrometry_arcsec` and `sky_astrometry_source` (set together; written to `sky_err_arcsec` and `sky_err_source`), `single_source_refit` (step 8b's one-lobe refit; off with `enabled: false` too) |
| `classify` | XScan | `inference_policy: strict\|checkpoint`, `apply_noise_match`, `noise_reference_sigma`, `decision_threshold`, `batch_size` |

`classify.noise_reference_sigma` is a property of the checkpoint, not of the survey: it is the
median robust sigma of the search stamps the classifier was trained on; the value in
`config.yaml` belongs to the checkpoint the chain was developed with. Change it when you change
checkpoints, or set
`apply_noise_match: false` to score unscaled stamps.

## Other surveys

The chain downstream of the read is survey-free. What a survey contributes is an adapter: how to
turn one selection entry into target planes (image, optional bad mask, optional variance, WCS),
a template provider, and an identity (`exposure_id`, `ccd_id`, `band`, extras). Two adapters ship.

`rubin` reads IMAGE, MASK and VARIANCE from HDUs 1, 2 and 3 of the visit file, IMAGE and MASK
from HDUs 1 and 2 of each coadd patch, resolves bad pixels with the LSST stack's `MP_<NAME>`
cards under the `hsc-masklite` policy, and mosaics the patches through their WCS. Each of these
is a parameter (`image_hdu`, `mask_hdu`, `variance_hdu`, `coadd_image_hdu`, `coadd_mask_hdu`,
`coadd_variance_hdu`, `pieces`, `mask_policy`, `variance_kind`, `extra_keys`). `coadd_variance_hdu`
is null by default: set it when the patches carry a variance plane, and the template gets one;
`pieces` says how the patches' variances combine where they overlap ("Other surveys" below).

`generic` describes any FITS pair by parameters. A DECam-style layout with the image in the
primary HDU, a separate inverse-variance weight file, a separate mask file, and a template on
another pixel grid (`config-generic.yaml` ships this block with every other block filled in,
ready to load and edit):

```yaml
survey:
  name: generic
  params:
    identity: {exposure_id: expnum, ccd_id: ccdnum, band: band}   # selection keys
    extra_keys: [field]                                           # copied into the catalog
    target:
      path_key: image
      image_hdu: 0              # index, EXTNAME, or null for the first 2D image
      mask_path_key: mask       # a mask plane is read like the variance below: both null = no mask plane
      mask_hdu: 0               # (path key alone = the file's first 2D image; hdu alone = that HDU of the image file)
      variance_path_key: weight
      variance_hdu: 0           # both null = no variance (XPOIS then fits unweighted)
      variance_kind: inverse_variance   # variance | inverse_variance | none
    template:
      path_key: template
      image_hdu: 0
      mask_hdu: null
      variance_path_key: null   # the template's variance plane, read like the target's: both null = no
      variance_hdu: null        # plane (the corr term is off); a path key alone = the first 2D image of
                                # that file; an hdu alone = that HDU of the template file
      variance_kind: variance
      on_target_grid: false     # false: reproject the reference through its WCS onto the target grid
      pieces: correlated        # how overlapping template pieces' variances combine: correlated | independent
    mask_policy: strict         # none | strict (any nonzero bit) | hsc-masklite | {planes: [BAD, SAT]} | {bits: 5}
```

With `template.on_target_grid: true`, the worker skips refinement and has no matched stars
from which to measure the target PSF. For forced photometry, supply a target variance plane
and set `xfit.psf_sigma_px` to the independently measured Gaussian sigma in target pixels.
If you leave the width null, `psf_flux` holds the signed fitted flux on accepted one-lobe rows
(`fit_model = "single"`) and is NaN elsewhere. The error budget excludes `corr`, `kfit` and
`kmatch` without a width. Setting the width still leaves `kmatch` and `mis` unavailable
because refinement supplied neither matched stars nor a misalignment model.

A plain image pair with no mask and no variance needs only `identity` and the two path keys;
the defaults do the rest. Candidate ids are `cu-<exposure_id>-<ccd_id>-<index>`, and the
catalog has the columns `exposure_id`, `ccd_id`, `band` plus the adapter's extras (for Rubin: `visit`,
`detector`, `date`, `tract`, `patch`, `physical_filter`).

Adding a third survey is one file in `transient_chain/surveys/` implementing `required_keys`,
`identity`, `input_paths`, `payload`, `load_target` and `build_template`, registered in
`surveys/__init__.py`. A template provider that is not a mosaic returns `refinable = False` and
the refine stage skips itself. A survey with a template variance plane hands it to the provider
(`GridTemplate(..., variance=)` for a template on the target grid, `TemplateSource(image, mask,
wcs, variance)` per piece of a reprojected or mosaicked one); the provider's `variance()` then
returns the plane on the target grid after each build and `resampling(x, y)` the resampling
weights of that build, and `summary.json` records `template_variance: true`. The two go together:
a provider that declares `has_variance` must implement both, and the base adapter's `template()`
rejects one that does not. `ReprojectedSources` implements `variance()` and `resampling()` the
same way for every survey: each piece's variance is reprojected with its image (the same
weights, squared), and where `n` pieces overlap their variances combine under `pieces`: `correlated` (the default) gives `(mean sigma_i)^2`, exact when the pieces' noise is
fully correlated, as for patches cut from one coadd of the same exposures; `independent` gives
`sum(var_i) / n^2`, exact when the pieces' noise is independent, as for separate reference
frames. A pixel has a variance only when every contributing piece has a finite, nonnegative
variance. The resampling weights are those of the first covering piece. A
provider without a variance plane drops the reprojection's prepared mappings after each build
(hundreds of megabytes per piece on a 4k grid); the correlation term and kernel-fit covariance
read them when the reference has a variance plane.

## Catalog columns

Every item writes the same columns with the same dtypes, whether it found zero candidates or a
thousand and whether a checkpoint was given, so per-item catalogs merge without type promotion.

| column | dtype | stage | meaning |
|---|---|---|---|
| `candidate_id` | object | detect | `cu-<exposure_id>-<ccd_id>-<index>` |
| `x`, `y` | int64 | detect | zero-based pixel of the rounded hotspot centroid |
| `peak_abs_sigma` | float64 | detect | peak abs(residual) / robust sigma within the hotspot |
| `pixel_count` | int64 | detect | pixels of the hotspot above threshold |
| `peak_value` | float64 | detect | residual at the peak pixel (image units) |
| `sign` | int64 | detect | +1 brightening, -1 fading |
| `noise_match_factor` | float32 | stamps | scale applied to the stamp triplet before scoring (1 when disabled) |
| `amplitude`, `sigma_x`, `sigma_y`, `theta`, `x_pos`, `y_pos`, `x_neg`, `y_neg` and `*_err` | float64 | xfit | Gaussian dipole parameters and standard errors |
| `converged`, `uncertainty_valid` | bool | xfit | solver status |
| `chi_square`, `reduced_chi_square` | float64 | xfit | fit quality on the difference stamp |
| `evaluations`, `valid_pixel_count` | int64 | xfit | solver bookkeeping |
| `quality_flags` | int64 | xfit | bits of `cuphoton.xfit.DipoleQualityFlag`; 0 when none is set |
| `fit_model` | object | xfit | `"dipole"` (two lobes) or `"single"`: a candidate with one unsupported lobe refit with the one-lobe model, whose `positive_*` columns describe that lobe (next section) |
| `center_x`, `center_y`, `positive_x`, `positive_y` and `*_err_fit`, `*_err`, `center_xy_cov`, `positive_xy_cov` | float64 | xfit, uq | lobe midpoint and positive-flux lobe in pixels relative to (`x`, `y`). `<q>_err_fit`: standard uncertainty from xFit's covariance alone. `<q>_err`: the error bar to quote, every term in quadrature, NaN where the quantity's window is not valid (see below). `*_xy_cov`: x-y covariance from xFit's covariance |
| `separation`, `lobe_flux` and `*_err` | float64 | xfit | distance between the lobes and each lobe's total flux, with standard uncertainties |
| `psf_flux`, `psf_flux_err_fit`, `psf_flux_err` | float64 | xfit, uq | forced PSF photometry at the source. `psf_flux_err_fit`: conditional uncertainty from xFit alone. `psf_flux_err`: the error bar to quote, NaN where its window is not valid. Without a PSF width from `xfit.psf_sigma_px` or the refine stage's stars, the columns hold the one-lobe fit's signed flux and fit-only error on `fit_model = "single"` rows and NaN elsewhere; all three are NaN without a variance plane |
| `<q>_err_corr`, `<q>_err_kfit`, `<q>_err_kmatch`, `<q>_err_mis` for `q` in `center_x`, `center_y`, `positive_x`, `positive_y`, `psf_flux` | float64 | uq | the terms of `<q>_err` beyond `<q>_err_fit`, each a standard uncertainty in the quantity's units (next section); 0 where a term does not apply or could not be computed for the item; `<q>_err_corr` NaN where the factor is undefined |
| `uq_valid` | bool | uq | every `<q>_err` of the row is defined; false where fewer than half of a quantity's window pixels are usable or its correlation factor is undefined (that quantity's `<q>_err` is NaN, the others stay defined, the term columns keep their values) |
| `uq_window_masked` | bool | uq | a valid quantity's window holds a masked pixel: its weighted sums and correlation factor were taken over the usable pixels (next section) |
| `uq_corr_measured` | bool | uq | the `corr` term of at least one quantity of the row uses the exposure's correlation factor measured at empty positions instead of the quantity's closed form (`uq.correlation` in `summary.json`, next section) |
| `sky_err_arcsec`, `sky_err_source` | float64, object | uq | the external astrometric uncertainty per axis and its provenance, copied from `uq.sky_astrometry_arcsec` and `uq.sky_astrometry_source` (NaN and None when null); never added to the pixel-frame error bars |
| `source_x`, `source_y` and `*_err_fit`, `*_err` | float64 | uq | the measured lobe whichever its sign, in pixels relative to (`x`, `y`), filled from `positive_*` after the budget, including brightening rows without an applied refit. On `fit_model = "single"` rows these describe the measured lobe of either sign. A fading row with no applied one-lobe result (refit disabled, no variance plane, or invalid fit) takes the dipole's negative lobe, `2 center - positive`, with NaN error bars because the budget was built for the positive lobe only. Use these to score or quote a source position without reading `fit_model` |
| `logit`, `probability` | float32 | xscan | classifier output (NaN without a checkpoint) |
| `decision` | bool | xscan | `probability >= classify.decision_threshold` (false without a checkpoint) |
| `ra`, `dec` | float64 | terminal | degrees from the header WCS at the integer candidate pixel, not the xFit sub-pixel position |
| `exposure_id`, `ccd_id`, `band` | object | identity | generic identity, plus the adapter's extras |
| `astrometry` | object | identity | how `ra`/`dec` were derived (`header-wcs-approx` for Rubin: the header WCS, unrefined) |

`transient_chain.catalog.markdown_table()` prints this table from the schema.

## How the error bar is built

For `center_x`, `center_y`, `positive_x`, `positive_y` and `psf_flux`, `<q>_err` is the error bar
to quote: the quadrature of `<q>_err_fit` and the four terms below, each written to its own column
so a user can rebuild the bar with any term left out (step 8c, `transient_chain/uq.py`). Every
term is a standard uncertainty in the quantity's units, pixels for a position and image units for
the flux.

The terms that depend on the reference's noise (`corr`, `kfit`) are computed for a weighted sum of
residual pixels that stands in for xFit's estimator: the PSF-weighted sum at the photometry
position for the flux (the forced-photometry estimator), the PSF-derivative-weighted sum at a lobe
divided by the lobe flux for the lobe's position (a shift in pixels), and the mean of the two
lobes' shifts for the center, built as one weight stamp over both lobes so the covariance between
them is kept. Each stamp is centered on the sub-pixel position it measures; a window covers
`2 ceil(5 psf_sigma) + 1` px (`uq.window_px` in `summary.json`, `uq.center_window_px` for the
center's stamp over both lobes).

- `fit` (`<q>_err_fit`): xFit's covariance, weighted by the target variance plane; the template's
  noise is not in that plane (below). For a single source (`fit_model = "single"`, next paragraph)
  the `positive_*` fit term is the one-lobe fit's covariance.
- `corr` (`<q>_err_corr`): `<q>_err_fit * sqrt(f - 1)`, `f` the correlation factor of the
  quantity's weighted sum, floored at 1. The resampling and the kernel correlate the reference's
  pixels. The factor is relative to the target variance used by xFit, so it includes both the
  reference noise and its correlations. `f` comes from two places:
  - The closed form (`cuphoton.xpois.correlation_factor`) at the candidate, from the reference's
    variance plane on the target grid and the resampling weights of the template build, both from
    the survey adapter's template provider ("Other surveys"). Without a template variance plane
    the term is 0, `summary.json` records `template_variance: false` and lists `corr` under
    `uq.excluded`. The factor is undefined where the window has no usable pixel or the reprojection
    filled the reference, and where the grid mapping is not locally a translation; `uq.undefined_factor`
    counts the rows with an undefined factor and `uq.rotated_grid` those among them on a rotated
    grid.
  - The measurement, once per exposure (`cuphoton.xpois.empirical_correlation_factor`): the closed
    form models the resampling of independent reference pixels through the kernel and nothing
    else, so a coadd's own pixel correlation or faint sources in the windows escape it. The chain
    measures the squared robust spread of the weighted sums over their diagonal prediction at up to
    `uq.correlation_positions` empty positions, for the PSF-flux weights and the two
    position-derivative weights. Empty means a usable pixel more than one window from every
    candidate, star and loud pixel (a residual more than 5 robust sigmas from the median;
    `positions_excluded_loud` counts the pixels that rule removed).
  The exposure uses the measured factor for a weighting only where it exceeds 1 and exceeds the
  median closed form at the same positions by more than two standard errors of the measurement,
  `f * sqrt(2 / (0.3675 (n - 1)))` over `n` positions (the spread of a sample variance, widened
  by the efficiency of the median absolute deviation the measurement uses); otherwise the closed
  form stands. Each quantity's `f`
  is then its own closed form, or the measured factor where the exposure chose it and it exceeds
  the candidate's closed form; such rows carry `uq_corr_measured` (`uq.corr_measured` counts them)
  and the kernel-mismatch fit at the stars uses the same factor. `summary.json` writes
  `uq.correlation` with the positions requested and used, `closed_form`, `measured`, `measured_se` and
  `plain_ratio` per weighting (`psf_flux`, `position_x`, `position_y`), and `source` (`"measured"`
  or `"closed_form"`; null without a template variance, where the measured values are reported as
  the diagonal plane's under-prediction but not applied). `uq.measure_correlation: false` skips the
  measurement.
- `kfit` (`<q>_err_kfit`): the subtraction kernel's own uncertainty carried to the same weighted sum,
  `cuphoton.xpois.kernel_fit_covariance` once per item over the fit pixels (the sandwich form when a
  reference variance plane exists, else the plain form) and `kernel_fit_variance` per candidate.
  Largest where a candidate sits on a bright reference source. Without a target variance plane
  the term is excluded because its noise scale is unknown. The position terms are 0 where
  the lobe flux is not usable. `uq.kernel_fit: false` skips it.
- `kmatch` (`<q>_err_kmatch`, flux only): `eta` times the kernel-matched reference flux `T` at the
  photometry position. `eta` is the fraction of a static star's reference flux that the subtraction
  leaves in the residual beyond noise: at the stars the refine stage kept, the residual's forced
  flux `D` has predicted variance `uD^2 f + kfit` when the kernel is right, and `eta^2` is the
  extra variance, in units of `T^2`, that puts the median of `D^2` over that prediction at the
  chi-square(1) median (a variable star or two does not move a median). Positions get 0: a
  kernel-mismatch term for the position of a residual on a bright reference source is a planned
  addition.
- `mis` (`<q>_err_mis`, positions only): the misalignment model's `variance(x, y)` at the position.
  The center of a resolved dipole gets 1/4 of it: each lobe moves with its own image, and the
  center is their mean. The positive lobe of a candidate with one supported lobe gets `lambda^2`
  times it, `lambda = (D + T) / D` with `D` the residual's forced flux and `T` the matched
  reference's at the lobe (a faint change on a bright source moves with the source, not with the
  residual); `|lambda|` is capped at 10 and `uq.sensitivity_capped` counts the rows it capped. A
  resolved dipole's positive lobe gets `lambda = 1`. For a fading single source with
  `fit_model = "single"` the `positive_*` columns describe the measured negative lobe, so the term
  applies to it; with `fit_model = "dipole"` (no valid one-lobe result was applied) they describe the
  unsupported lobe and `psf_flux` is the quantity to use. 0 without a misalignment model
  (refinement off, a shift-only refinement, or the `daofind` star finder).
- `sky` (`sky_err_arcsec`): the exposure's absolute astrometry, an input the chain does not measure;
  reported with its provenance and kept out of the pixel-frame columns.

Masked pixels (a bad pixel of either image, a non-finite residual, target variance or template
variance, the edge of the image) do not cost a candidate its error bar. A quantity's weighted
sums run over the usable pixels of its window, with zero weight on the rest and the
normalization taken over the usable ones, and its correlation factor is computed over the same pixels
(`cuphoton.xpois.correlation_factor(valid=...)`); the row is flagged `uq_window_masked` so a user
can tell a renormalized bar from a full-window one. On a 21 px window a masked column 4 px or
more from the center moves the factor by under 10%, and one at 1 to 3 px by up to 12% to 17%.
The quantity is invalid only where fewer than half of its window's pixels are usable (both
lobes' windows for a center), or where its correlation factor is undefined: `<q>_err` is NaN
there while the term columns keep their values (`<q>_err_corr` is NaN with the factor).
Invalid original measurement positions and nonfinite total uncertainties also leave their
quantity's error undefined. `uq_valid` is true where every quantity of the row is valid, so a candidate at the edge of a
masked block can carry a valid `positive_x_err` and a NaN `psf_flux_err` in the same row with
`uq_valid` false. The kernel-mismatch fit at the stars keeps only stars whose window is fully
usable. A term the item could not compute is written as 0 and `summary.json` records the terms
that went into the bars (`uq_terms`) with the reason for each one left out (`uq.excluded`), the
kernel-fit form, the kernel-mismatch fit at the stars (`eta`, the stars used and the median
residual-to-reference flux ratio), the window sizes and the counts of rows with an invalid window
(`uq.invalid_window`), a renormalized one (`uq.masked_window`), an undefined factor
(`uq.undefined_factor`, of which `uq.rotated_grid` on a rotated grid) and a capped sensitivity
(`uq.sensitivity_capped`). `uq.enabled: false` writes
`<q>_err = <q>_err_fit`, zero terms and `uq_valid` true.

The xFit standard errors come from the target's variance plane. The template's noise, carried
through the subtraction kernel, is not in that variance, so the standard errors understate the
difference image's noise by that amount. Without a variance plane, xFit scales each covariance by
the fit's reduced chi-square, which estimates the noise from the stamp's residuals.

These are local errors conditional on the supplied diagonal weights. A valid
covariance does not establish calibrated coverage for the difference image,
and reduced-chi-square scaling does not account for spatial correlation or
separate noise from model mismatch.

A single source leaves one lobe in the difference image. The one-lobe model fits
that source without a spare lobe.
Step 8b refits every candidate whose quality flags leave exactly one lobe unsupported with the
one-lobe model (`cuphoton.xfit.fit_single_sources`), with the same solver, weights and mask as the
dipole fit: a brightening source (`NEGATIVE_LOBE_UNSUPPORTED` alone) with sign +1 from the dipole's
positive lobe, a fading one (`POSITIVE_LOBE_UNSUPPORTED` alone) with sign -1 from its negative lobe;
the lobe is circular at `xfit.psf_sigma_px` (or the stars' width) when one is known, elliptical
otherwise. Where that fit's covariance is valid the row carries `fit_model = "single"` and its
`positive_x`, `positive_y`, `positive_*_err_fit` and `positive_xy_cov` are the one-lobe values, so
for a fading source they describe the measured negative lobe; the `corr`, `kfit` and `mis` terms
are built at that position with the one-lobe weights the budget already uses for a lobe (the
PSF-derivative-weighted sum divided by the one-lobe flux), and `psf_flux` is measured there. With
a variance plane but no PSF width, the one-lobe fit's flux and error stand in for
`psf_flux` and `psf_flux_err_fit` on those rows. A single source whose one-lobe fit is invalid
keeps the dipole values and `fit_model = "dipole"`; every other row is untouched. Without a
variance plane nothing is refit: the dipole covariance is then scaled by its reduced chi-square
and the two fits would not be comparable. `summary.json` records `uq.single_candidates`,
`uq.single_fitted`, `uq.single_fallback` and `uq.single_model` (`circular`, `elliptical`, or
`null` when refitting was not attempted).
`uq.single_source_refit: false` (or `uq.enabled: false`) skips the refit: every row keeps the
dipole values and `fit_model = "dipole"`, and `uq.single_fitted` is 0. In either case the
`source_*` columns name the measured lobe whichever its sign (column table above).

`quality_flags` marks fits that a valid covariance does not exclude: widths outside 0.5 to 2.5 times
the PSF width (xFit's default range when none is known), lobes outside the stamp, no lobe at the
candidate, overlapping lobes, and an unsupported lobe. A candidate with only
`NEGATIVE_LOBE_UNSUPPORTED` is a brightening single source and one with only
`POSITIVE_LOBE_UNSUPPORTED` a fading one; for them `psf_flux` is measured at the supported lobe (the
one-lobe fit's position where `fit_model` is `"single"`, else the dipole's supported lobe), and the
dipole parameter columns (`x_pos`, `x_neg`, ...) still describe both lobes of the dipole fit. Every other candidate's
`psf_flux` is measured at the positive-flux lobe, including when the lobes overlap. For overlapping
lobes, only the fitted center coordinates and the product of amplitude and separation are
identifiable; neither the separation nor the individual lobe flux is measured independently.
This is a limit on interpreting the dipole fit, not a switch of the forced-photometry position.
The PSF is a circular Gaussian of width `xfit.psf_sigma_px`, or of
the width measured from the refine stage's stars when that key is null (`summary.json` records
which, see above). Forced photometry requires a width measured independently of the candidate fits.
For forced photometry, `psf_flux_err` assumes the position and the PSF are fixed and
correct. The position is the fit's, measured on the same stamp, so the uncertainty is conditional on
it; a fitted dipole width used as the PSF would make it far too small.

## Compare with a reference catalog

```bash
python examples/transient-chain/compare_catalogs.py --ours out/catalog.parquet \
    --reference reference.csv --out report.json
```

The reference is a CSV or parquet catalog with pixel positions and the same detector-exposure
identity columns. Candidates are matched within 1.5 px, one reference row per candidate, each
reference row counted once (duplicates are reported, not counted). Exact agreement with a
DAOStarFinder-aligned chain is not expected under the `gpu` star finder: the alignment differs
at the sub-pixel level and the residual with it; `--set align.star_finder=daofind` matches
that alignment.

## Repeat test across repeated exposures

```bash
python examples/transient-chain/repeat_catalogs.py out/items/*/catalog.parquet --out repeat.json
```

Without a reference catalog, a source that does not move should land at the same place in every
exposure of a detector, so its scatter divided by its error bars gives a chi-square per degree of
freedom near 1 when the bars are right (survey pipelines call this repeatability). The script
scores the chain against itself from the catalogs it wrote for a detector's repeated exposures;
several detectors are linked separately and pooled.

Positions reach the sky in two steps. The refine affine from the `summary.json` beside each
per-item catalog (identity when there is none) moves each sub-pixel position into the reference
frame. The catalog's own `ra`/`dec` at the integer candidate pixel then anchors it: per exposure
an affine pixel-to-tangent-plane map is fitted to finite anchors (at least 10, with a centered,
unit-scaled design condition number at most 1e3; exposures that fail are listed under
`detectors.<id>.exposures_without_anchor_fit`),
and a detection's sky position is its anchor's plus the linear part of that map applied to the
offset from the integer pixel. The header WCS's distortion stays in the anchors, and dithers and
rotations between exposures are not scatter. `detectors.<id>.anchors.<exposure>` records each
exposure's detections, the transform applied (`identity`, `shift` or `affine`) and the anchor fit
(anchors, residual rms in arcsec, arcsec per pixel).

Detections are linked across exposures within `--link-px` (default 2) after duplicates within an
exposure are dropped within `--duplicate-px` (default 1, keeping the highest `peak_abs_sigma`). A
group seen in fewer than two exposures, or twice in one, is dropped.

Three quantities are scored, each on the classes whose columns describe the source. The classes come
from `quality_flags`, `converged`, `uncertainty_valid` and `fit_model`: `resolved` (two supported lobes),
`overlapping`, `single` (a brightening source: only the positive lobe supported), `fading` (only
the negative lobe supported), `failed` (both lobes unsupported, width out of range, no lobe at the
candidate, or a lobe outside the stamp) and
`invalid` (no usable covariance). After the dipole validity checks, `fit_model = "single"`
classifies an accepted one-lobe row as `single` or `fading` according to the supported lobe.
The dipole center (`center_*`) is scored on resolved and
overlapping candidates; the source position (`positive_*`) on resolved and single ones; the source
position of either lobe (`source_*`, the measured lobe whichever its sign) on resolved, single and
fading ones, so a fading single's measured negative lobe is scored where its one-lobe fit held.
The `source_*` arms read the `positive_*` term columns, which the `source_*` bar copies.

For each quantity, overall and per class, the report gives two statistics: the pooled chi-square
per degree of freedom, and the median per-group ratio (the median over groups of chi-square over
the chi-square median for the group's degrees of freedom, 1 for correct bars at any group size).
Both are given for six arms: `<q>_err`, `<q>_err_fit` alone, and `<q>_err` with each of the corr,
kfit, kmatch and mis terms removed in quadrature. All arms start with the rows whose `<q>_err`
is finite and positive on both axes in groups that keep two detections. Each arm then drops rows
with nonfinite or non-positive-definite covariance, so its group count and degrees of freedom can
differ. Each arm's covariance
is transformed through the refine affine and anchor map into the tangent plane. The fit's
x-y covariance is included when available; other terms supply their per-axis variances.
The fitted mean and chi-square use the resulting full covariance. The JSON holds
every number; the printed table shows quantity, class, groups, arm, chi-square per degree of
freedom and the median ratio.

What the test cannot see, stated in its output: the reference's noise is the same in every
exposure of a detector and never scatters between them, so an arm that includes this noise can
have a chi-square below 1 by that share even with correct error bars; and a bias common to all
exposures (a reference position error, a systematic of the fit) moves every detection alike and
passes unseen.

## Known issues

- In this development checkout, device reprojection propagates mask bits with a bilinear
  2x2 footprint even when the image is sampled with Lanczos-3 (`xrep/backends/cupy_backend.py` does not pass
  the spec's interpolation to the mask kernel; the host path does). A bad coadd pixel 2 to 3
  source pixels from an output center can therefore contaminate the template value without
  setting a bad bit. `subtract.template_bad_dilation_px: 3` is the stopgap until the library
  passes the interpolation through; the shipped config keeps 0 to match the reference chain.
- Stage timings in `summary.json` use the names `read, template, refine, mask, xpois, detect,
  stamps, xfit, uncertainty, uq, xscan, terminal_d2h, write`. `xfit` is the fit alone,
  `uncertainty` the quality flags, propagated uncertainties and forced photometry after it, and
  `uq` the error budget; data captured before this version used `headers`, `xdr_read` and
  `mosaic`.

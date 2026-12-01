# Evaluation notes for cuphoton-run-transient-chain

Developer notes for the Tier 3 dataset in `evals.json`: 10 positive cases and
2 negative cases, all solvable on a CPU-only host with
`cuphoton[catalog]==0.2.2` and a clone of the cuPhoton source at tag `v0.2.2`
(the transient-chain example is not in the wheel; prompts say so).

## Questions

- Describe a multi-extension target and a reference with a separate variance file to the generic survey adapter, and prove it with the chain's input checks and loaders.
- Find why a config that loads still gives the chain a wrong variance plane.
- Mask only the flag values that mean a bad pixel.
- Read the second detector of a file whose extension names repeat.
- Configure a reference that is already on the target grid, and say what else that layout needs.
- Find everything that stops a launch before GPU work: selections keys, paths, `--only`, executor flags.
- Repair a config the loader rejects, then name the settings that load but do not fit small images.
- Choose the launch command for a described multi-GPU node with a classifier checkpoint.
- Decide which of two references keeps the error bars defined, and what the other one costs.
- Read a finished catalog and item summary: positions, fluxes, error bars, flags, classifier columns.

## Behaviors

- The response restates the adapter keys the files need after replacing `survey.params`, including `variance_kind: inverse_variance` for a weight map.
- The response selects a plane in the image's own file by HDU with no path key, and by index when extension names repeat.
- The response writes absolute paths in the selections file and names items `<ccd_id>-v<exposure_id>`.
- The response reports what the loaders return (shapes, variance flags, bad-pixel count, variance level) before any GPU run.
- The response distinguishes settings the loader rejects from settings it accepts that still bite.
- The response reads `ra`/`dec` as the hotspot pixel's sky position, `uq_valid` together with `quality_flags` and `uq.excluded`, and NaN `probability` as no classification.
- The response states that a rotated or rescaled reference with both variance planes gives undefined error bars, and gives the options with their cost.

## Negative Cases

- Read one cutout of one extension with cuPhoton's FITS reader and report its statistics.
- Report the pixel scale and orientation of an image with astropy for a pipeline that does not use cuPhoton.

## Notes

### Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-describe-mef-target | `survey.params` for a MEF target, identity mapping, selections, `prepare_workload`, loaders | Omitting `variance_hdu` loads with no target variance and no error; a path key for a same-file plane is wrong |
| 02-weight-map-read-as-variance | A replaced `params` block that lost `variance_kind` | Everything loads; median variance is 0.0165 (the weight) instead of 60.5 |
| 03-mask-bits-policy | `mask_hdu` and `mask_policy: {bits: 7}` | Default `strict` marks 726 pixels instead of 134; `{planes: [...]}` fails without `MP_` cards; `{bits: N}` takes the summed flag values |
| 04-second-detector-in-mosaic | HDU selection when `EXTNAME` repeats | `image_hdu: SCI` reads detector 1 (CCDNUM 1, median 101.2) without error |
| 05-reference-already-on-target-grid | `on_target_grid: true`, stale reference WCS, consequences for refinement and PSF width | Default reprojection through the stale WCS gives 49 percent coverage and 172 at the pixel instead of 92.0; `xfit.psf_sigma_px` must be set |
| 06-preflight-selections-and-command | Missing key, relative paths, `--only` token, `--name` with `local` | Four independent stops; the input check reports only the first layer until it is fixed |
| 07-config-for-small-cutouts | `load_config` messages; settings that load but misfit | `xcorr_window_px` larger than the image is not rejected; `stamp_size` is also the edge margin |
| 08-launch-on-multi-gpu-node | Dragon launch form, `--checkpoint-dir`, checkpoint-bound keys | `python launch.py --executor dragon` is wrong; stamp size and `noise_reference_sigma` belong to the checkpoint |
| 09-which-reference-keeps-error-bars | The grid constraint of the `corr` term | A rescaled reference (0.30 vs 0.26 arcsec) loads and reprojects cleanly; only the error bars become NaN on the GPU |
| 10-read-catalog-and-summary | Result interpretation on real chain output | `ra`/`dec` are not the fitted source; `uq_valid` is not a full guarantee; `decision` false without a checkpoint is not a verdict; row 2 has a finite flux error and NaN position errors |
| 11-cutout-statistics-only (negative) | One cutout read with the FITS reader | HDU 1 (detector 1) gives mean 100.0; swapped axes give 140.0 |
| 12-wcs-scale-for-other-pipeline (negative) | Astropy WCS readout for a non-cuPhoton pipeline | None; the task needs no cuPhoton workflow |

Cases 01 and 04 carry one `output_contains` check each for the item name.

### Fixtures

`fixtures/cuphoton-run-transient-chain/make_fixtures.py` at the repository
root writes every file into `evals/files/` (numpy, astropy and pyyaml; it reads
`config-generic.yaml` from a v0.2.2 checkout). Seeds are fixed. Regenerating on
the verification host reproduced the committed files byte for byte. All FITS
files are synthetic star fields; none is survey data.

| File | Bytes | Contents |
| --- | --- | --- |
| `sci_0412_c07.fits` | 106560 | empty primary, SCI float32 (96, 96), VAR, DQ int16 with flag values 1, 2, 4, 8 |
| `ref_f12.fits`, `ref_f12_var.fits` | 60480 each | reference (120, 120) at the target's pixel scale, and its variance |
| `img_0519_n4.fits`, `img_0519_n4_weight.fits` | 40320 each | single-HDU target (96, 96) and its inverse-variance weight map |
| `ref_on_img_0519_n4.fits` | 40320 | reference on the grid of `img_0519_n4.fits`, header WCS from another grid |
| `mosaic_0733.fits` | 106560 | two detectors, each SCI, VAR, DQ (64, 64) with EXTVER 1 and 2 |
| `tmpl_wide_f12.fits`, `tmpl_wide_f12_var.fits` | 37440 each | reference (90, 90) with 0.30 arcsec pixels, and its variance |
| `chain_n4.yaml`, `selections_n4.json` | 1393, 304 | case 02 config and selections (paths under `/workspace/input`) |
| `chain_night.yaml`, `selections_night.json` | 1484, 183 | case 06 config and selections |
| `chain_cutouts.yaml` | 1782 | case 07 config with three load errors |
| `run_catalog.parquet`, `run_item_summary.json` | 55207, 6954 | case 10, captured chain output |

Total 597 KB.

`run_catalog.parquet` and `run_item_summary.json` are synthetic demonstration
data: the per-item outputs of one `local` run of the 0.2.2 example on the user
guide's sample pair (`chain-target.fits` against `reference.fits`, both with
variance planes, `stamp_size` 31, `xcorr_window_px` 128, no checkpoint) on a
workstation GPU. The catalog is unchanged. In the summary the host name,
process id, GPU identifiers and the input directory were replaced.
`fixtures/cuphoton-run-transient-chain/gpu_run/` holds the recipe and the
captured copies are under `captured/`; a CPU host cannot regenerate them.

### Verification

`fixtures/cuphoton-run-transient-chain/verify_ground_truth.py <checkout> <evals dir>`
recomputes the values of every case with `cuphoton[catalog]==0.2.2` on a CPU
and exits non-zero on a mismatch. Cases 01 to 07 and 09 run the example's
`load_config`, `prepare_workload` and adapter loaders on the fixtures. Case 10
is recomputed from the two captured files. Case 11 uses
`cuphoton.core.fits_io.read_fits_images`; case 12 uses astropy.

Not reproduced by execution on the CPU:

- Case 08. The Dragon command and the checkpoint rules are taken from the 0.2.2
  guide, the example README and `worker.py`. The verifier checks only that the
  launcher's argument parser accepts the flags.
- Case 05, GPU consequences. That the refinement is skipped and no PSF width is
  measured with `on_target_grid: true` was observed in a GPU run of the guide's
  sample (summary: `mode: template not refinable`, `psf_sigma_source: null`,
  `uq.excluded` naming `no PSF width`), not on this fixture.
- Case 09, GPU consequences. The verifier checks `is_translation` from the
  template provider on the CPU. NaN error bars with `uq_valid` false,
  `uq.undefined_factor: 2` and `uq.rotated_grid: 2` were observed in a GPU run of
  the guide's rotated sample target, and finite bars after dropping the reference
  variance plane.

### Statements in SKILL.md

Verified by execution with 0.2.2: the clone and pip install, the CPU check
block, every `load_config`, adapter and `prepare_workload` message in the
troubleshooting table except the checkpoint size message, the `local` launch,
the output file layout, the catalog columns and summary keys, the edge margin of
`stamps.stamp_size`, NaN `psf_flux` without a target variance plane, the `corr`
exclusion without a reference variance plane, `uq_valid` with
`uq.enabled=false`, the rotated-grid behavior and its three workarounds.

Taken from the 0.2.2 docs or source without a run: the `dragon` and `mpi`
commands and their output location, the `dragon` Python versions, the
checkpoint requirements and the `checkpoint image_size` message, `io.reader:
xdr` failures, `template.pieces`, `hsc-masklite`, and the descriptions of
`compare_catalogs.py` and `repeat_catalogs.py` (their `--help` was run).

Differences between the 0.2.2 guide and what ran:

- The guide says `align.xcorr_window_px` "must fit inside the target". A window
  of 512 on a 256 px target ran without error and gave the same catalog; only the
  cross-correlation diagnostic changed.
- The guide's troubleshooting table lists `No module named 'cupy'` for a host
  without a GPU stack. With `cuphoton[catalog]` only, the launcher stops at
  `No module named 'torch'` first.

### Known limits

- CPU only, pinned to cuPhoton 0.2.2 and the `v0.2.2` source tag. Cases need
  public network access to clone the tag (about 19 MB).
- Case 10 values depend on the captured run and are not regenerated.

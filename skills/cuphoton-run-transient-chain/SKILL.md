---
name: cuphoton-run-transient-chain
description: Run cuPhoton's end-to-end transient detection chain on a FITS target and reference pair, from the survey adapter configuration and CPU input checks to the launch and the candidate catalog. Use for difference-imaging candidates, the transient-chain example, selections files, and catalog.parquet or summary.json questions. Not for a single read, reprojection alone, or classifier training.
license: Apache-2.0
metadata:
  author: NVIDIA <agent-skills@nvidia.com>
  tags:
    - cuphoton
    - astronomy
    - transients
    - difference-imaging
    - fits
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Run the cuPhoton transient chain on your own images

The chain takes a target image and its reference from FITS files to a catalog of
candidates with positions, fluxes, error bars and, with a checkpoint, a real/bogus
score. It is the example package `examples/transient-chain/` of a cuPhoton source
checkout. The wheel does not ship it. Use the checkout at the tag of the installed
version. The chain needs an NVIDIA GPU. Configuration, input checks and file loading
run on a CPU, so do those first.

```bash
git clone --branch v0.2.2 --depth 1 https://github.com/NVIDIA/cuPhoton
pip install "cuphoton[gpu,catalog]==0.2.2"   # CPU checks need only "cuphoton[catalog]==0.2.2"
pip install -e cuPhoton/examples/transient-chain   # optional, launch.py finds the package itself
```

Add the `dragon` extra (Python 3.12 or 3.13) or the `mpi` extra for those executors.
To read one cutout use `cuphoton-read-fits`. To reproject without subtracting use
`cuphoton-align-fits`.

## Describe the files to the generic adapter

Copy `config-generic.yaml`, not `config.yaml`, and replace `survey.params`. A key you
leave out takes the adapter default, not the shipped value, so restate everything
your files need.

| Key | Default | Rule |
| --- | --- | --- |
| `target.path_key`, `template.path_key` | `image`, `template` | name of the selections key that holds the path |
| `image_hdu`, `mask_hdu`, `variance_hdu` | null | an index, an `EXTNAME`, or null for the first 2-D image |
| `mask_path_key`, `variance_path_key` | null | set only when the plane is in another file |
| `variance_kind` | `variance` | `inverse_variance` for a weight map, `none` to ignore the plane |
| `template.on_target_grid` | `false` | `false` reprojects the reference through its WCS |
| `template.pieces` | `correlated` | `independent` for separate reference frames that overlap |
| `identity` | `exposure_id`, `ccd_id`, `band` | selections keys that fill those catalog columns |
| `mask_policy` | `strict` | `none`, `strict`, `{bits: N}`, `{planes: [...]}`, `hsc-masklite` |

- A plane in the image's own file needs its `*_hdu` and no path key. With both null
  the plane is absent and nothing warns: no mask, or no variance.
- An `EXTNAME` selects the first HDU with that name and ignores `EXTVER`. When names
  repeat, as in a multi-detector file, give the index.
- A weight map read as `variance` loads without error and inverts every weight in
  the fit. `config-generic.yaml` ships `inverse_variance` for the target. A replaced
  block loses it.
- `strict` marks any nonzero mask value bad. When some bits are informational, pass
  `{bits: N}` with `N` the sum of the bad flag values. `{planes: [...]}` and
  `hsc-masklite` need `MP_<NAME>` cards in the mask header. The mask must be an
  integer plane.
- `on_target_grid: true` needs a reference with the target's shape and ignores its
  WCS. The star refinement is then skipped, so no PSF width is measured. Set
  `xfit.psf_sigma_px`, or `psf_flux` is NaN for most rows.
- Without a target variance plane `psf_flux` and its errors are NaN. Without a
  reference variance plane the `corr` error term is left out.

## Write the selections file

One entry per target image, with the identity keys and every path key the block
names. Write absolute paths. A relative path resolves against the directory each
process starts in.

```json
{"selections": [{"exposure_id": 412, "ccd_id": "C07", "band": "r",
  "image": "/data/sci_0412_c07.fits", "template": "/data/ref_c07.fits"}]}
```

Each item is named `<ccd_id>-v<exposure_id>`. `--only C07` or `--only C07/412` selects
items. An exposure number alone matches nothing.

## Check the inputs on a CPU

```python
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "cuPhoton/examples/transient-chain")  # not needed once installed
from transient_chain.config import load_config
from transient_chain.fitsio import PlaneReader
from transient_chain.surveys import make_adapter
from transient_chain.workload import prepare_workload

spec = prepare_workload(Path("selections.json"), Path("chain.yaml"), None)
print(spec.manifest_payload["items"])
cfg = load_config("chain.yaml")
adapter = make_adapter(cfg["survey"])
entry = json.loads(Path("selections.json").read_text())["selections"][0]
reader = PlaneReader("astropy", device=False)
target = adapter.load_target(entry, reader)
provider = adapter.template(entry, target, reader,
                            mapping_grid_step=cfg["align"]["mapping_grid_step"])
template, template_bad, coverage = provider.build()
print(target.shape, template.shape, np.isfinite(template).mean())
print(target.variance is not None, provider.has_variance,
      None if target.bad is None else int(target.bad.sum()))
print(provider.resampling(np.array([target.shape[1] / 2]),
                          np.array([target.shape[0] / 2])).is_translation)
```

`load_config` rejects unknown blocks and keys and stops at the first problem.
`make_adapter` rejects unknown `survey.params` keys. `prepare_workload` reports every
entry with a missing key or file. The third argument is the checkpoint directory.
Before spending GPU time, confirm that:

- both variance flags are true, and `np.nanmedian(target.variance)` is near the
  squared pixel scatter of the sky. A reciprocal value means the wrong
  `variance_kind`.
- the bad-pixel count matches the flags you meant to mask.
- the finite fraction of the template covers the target, and the same stars sit at
  the same pixels in both arrays.
- `is_translation` is true (see "Keep the grids parallel").

## Set these keys for new data

| Key | Default | Set it when |
| --- | --- | --- |
| `align.xcorr_window_px` | `512` | the target is smaller. Nothing rejects a larger window. The alignment diagnostic is then cut off center |
| `stamps.stamp_size` | `51` | it must equal the checkpoint's `image_size`. Candidates within half a stamp of the edge are dropped |
| `xfit.psf_sigma_px` | null | the refinement cannot measure the width from matched stars |
| `align.star_fwhm_px`, `align.star_threshold_sigma`, `align.match_radius_px` | `4.0`, `20.0`, `8.0` | seeing, depth or astrometric accuracy differ |
| `subtract.basis_sigmas` | `[1.5, 3.0, 6.0]` | the two PSF widths differ from the shipped case. Keep the length of `basis_degrees` |
| `io.reader` | `auto` | `astropy` forces host decoding. `xdr` fails on RICE, scaled or quantized files |
| `classify.noise_reference_sigma` | the shipped checkpoint's | you change checkpoints, or set `classify.apply_noise_match: false` |

Override one value for one run with `--set BLOCK.KEY=VALUE`, nested keys included,
such as `--set survey.params.template.on_target_grid=true`.

## Launch

```bash
python examples/transient-chain/launch.py --executor local \
    --config chain.yaml --selections selections.json --output-dir out

dragon -s -t tcp -o tcp examples/transient-chain/launch.py --executor dragon \
    --config chain.yaml --selections selections.json --output-dir runs --name run1 --max-workers 4

CUDA_VISIBLE_DEVICES=0,1,2,3 mpirun -n 4 --map-by slot --bind-to none -x CUDA_VISIBLE_DEVICES \
    cuphoton-openmpi-rank-exec -- python examples/transient-chain/launch.py --executor mpi \
    --config chain.yaml --selections selections.json --output-dir runs --name run1
```

`local` runs the items in turn on one GPU and rejects `--name` and `--max-workers`.
`dragon` must be started by the `dragon` launcher and places one worker per GPU. `mpi`
runs one worker per rank. Both need every node to see the same absolute paths. Without
`--checkpoint-dir` the chain skips classification. The directory must hold an
image-only triplet `checkpoint.pt`. Without `--config` the launcher uses `config.yaml`,
which is set up for one survey's data release. The first item on a new environment
spends most of a minute compiling GPU kernels.

## Read the results

`local` writes `out/items/<item>/catalog.parquet` and `summary.json`, the merged
`out/catalog.parquet` and a run-level `out/summary.json`. `dragon` and `mpi` write the
same under `<output-dir>/<name>/`. The exit status is 1 when any item failed.

| Column | Read it as |
| --- | --- |
| `x`, `y` | integer hotspot pixel, zero-based |
| `ra`, `dec` | header WCS at (`x`, `y`). It is not the fitted source position |
| `source_x`, `source_y` | measured source, in pixels relative to (`x`, `y`) |
| `sign` | +1 brightening, -1 fading |
| `psf_flux`, `psf_flux_err` | difference flux at the source in target units. NaN without a target variance plane or a PSF width |
| `fit_model` | `dipole`, or `single` when a one-lobe refit replaced it |
| `quality_flags` | bits of `cuphoton.xfit.DipoleQualityFlag`. 0 means none set |
| `probability`, `decision` | NaN and false without a checkpoint. False is then not a verdict |
| `uq_valid` | every computed `<q>_err` of the row is defined |

`uq_valid` does not say that every error term was available or that the fit is good.
A row can have a finite `psf_flux_err` and `uq_valid` false because a position error is
NaN. With `uq.enabled=false` it is true for every row. Read it together with
`quality_flags`, `uncertainty_valid`, and in `summary.json` `uq_terms` and
`uq.excluded`, which name each term left out and why. Report those with any error bar
you quote. `cuphoton-propagate-uncertainty` explains each term. The other summary
fields and column groups are in [references/OUTPUTS.md](references/OUTPUTS.md).

## Keep the grids parallel

With both variance planes the `corr` term is active. It is defined only where the
reference maps to the target by a shift. A reference that is rotated or has another
pixel scale gets NaN for every `<q>_err`, `uq_valid` false, and counts under
`uq.undefined_factor` and `uq.rotated_grid`. Fluxes and positions are still written.
State which of these the user chose:

- Use a reference with the target's pixel scale and orientation. A shift is fine.
- Drop the reference variance plane. The bars are defined, `uq.excluded` records
  `corr`, and they omit the reference noise.
- Resample the reference onto the target grid beforehand and set `on_target_grid:
  true` with `xfit.psf_sigma_px`. The bars are defined, but the earlier resampling's
  pixel correlation is not in the closed form and the refinement is skipped.
- `uq.enabled=false` gives fit-only errors.

## Troubleshooting

| Message | Fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'torch'` or `'cupy'` at launch | the host has no GPU stack. Install the `gpu` extra on a GPU host |
| `config block 'uq' has unknown keys ['enable']` | misspelled key in the file or in `--set`. The message lists the valid keys |
| `survey.params.target has unknown keys [...]` | misspelled adapter key |
| `selection 0 lacks keys [...]` | the entry misses a key the block names |
| `selection 0 (C07-v412): 1 input file(s) not found, first: ...` | wrong or relative path |
| `--only [...] matched nothing` | use `CCD` or `CCD/EXPOSURE` |
| `--checkpoint-dir ...: no checkpoint.pt inside` | point at the folder that holds `checkpoint.pt` |
| `checkpoint image_size ... != stamps.stamp_size ...` | set `stamps.stamp_size` to the checkpoint's size |
| `mask header lacks MP_ plane cards` | use `strict` or `{bits: N}` |

## Check a finished run

```bash
python examples/transient-chain/compare_catalogs.py --ours out/catalog.parquet --reference reference.csv --out report.json
python examples/transient-chain/repeat_catalogs.py out/items/*/catalog.parquet --out repeat.json
```

The first matches candidates to a reference catalog within 1.5 px. The second links
one detector's detections across repeated exposures and tests the error bars. See the
[transient chain guide](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/docs/guide/transient-chain.qmd)
and the [example README](https://github.com/NVIDIA/cuPhoton/blob/v0.2.2/examples/transient-chain/README.md)
for every key, column and known issue.

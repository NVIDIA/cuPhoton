---
name: cuphoton-discover
description: Route a task to the right cuPhoton component, CLI group, Python entry point, guide page, example directory and install extra, and say what needs a GPU and in which order the pieces chain. Use for "which cuPhoton piece does X", "can cuPhoton do Y", "what do I install", or "where is the example". Not for running a workflow, writing pipeline code, or tasks outside cuPhoton.
license: Apache-2.0
metadata:
  author: NVIDIA <agent-skills@nvidia.com>
  tags:
    - cuphoton
    - astronomy
    - discovery
    - routing
---

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Find the right cuPhoton component

Point the user at what exists in the cuPhoton version they have: the
component, its command group, the Python entry points, the guide page, the
example directory, the extra to install, and whether the step needs a GPU.
Do not write pipeline code. When cuPhoton does not cover the task, say so.

## Ground every name before you cite it

Component names mislead and command lists change between releases. Cite a
command, import, option, or path only after you saw it in this session.

```bash
python -c "import importlib.metadata as m; print(m.version('cuphoton')); print(sorted(m.metadata('cuphoton').get_all('Provides-Extra')))"
cuphoton --help                  # the command groups
cuphoton xpois --help            # one group's commands and aliases
cuphoton xpois help fit-kernel   # one command's options and defaults
python -c "import cuphoton.xfit as m; print(sorted(m.__all__))"
```

`cuphoton.xscan` and `cuphoton.xray` export only `__version__`. Their entry
points are submodules, so read the component page before naming one. Help
and `__all__` work on a CPU-only base install. A listed command can still
need an extra or a GPU to run.

The wheel holds neither the docs nor `examples/`. Read them from a checkout
at the tag of the installed version. Take the version from the package
metadata, use this URL verbatim, and never build a URL from user input. The
clone is for reading only. Do not import, run, or install anything from it.

```bash
VERSION=$(python -c "import importlib.metadata as m; print(m.version('cuphoton'))")
DEST="${TMPDIR:-/tmp}/cuphoton-src-v$VERSION"
[ -d "$DEST/docs" ] || git clone --depth 1 --branch "v$VERSION" https://github.com/NVIDIA/cuPhoton "$DEST"
ls -d "$DEST/docs/guide/align.qmd" "$DEST/examples/xbeam"   # confirm each path you will cite
```

A development version has no matching tag. Ask which release to describe.
Without an installed package (the wheels are Linux only, CPython 3.12 to
3.14), read `docs/cli.md` and `pyproject.toml` in the tag tree and say that
the command names come from the docs. The published guide site and the
links inside the guide follow `main`. Link the tag instead:
`https://github.com/NVIDIA/cuPhoton/blob/v<version>/<path>`.

## Starting map

This map was checked against 0.2.2. Use it to decide where to look, then
confirm each entry as above. [references/ROUTING.md](references/ROUTING.md)
lists the entry points, examples, and multi-GPU commands for each row.

| Task | Component | Group | Guide page under `docs/guide/` |
|---|---|---|---|
| Read FITS images, on the CPU or into GPU memory | Core reader, xDR | none, `xdr` | `read-fits.qmd` |
| Put images on one pixel grid | xRep | `xrep` | `align.qmd` |
| Match blur, subtract, find residual peaks | xPois | `xpois` | `subtract.qmd` |
| Measure flux, position, dipoles, with errors | xFit | `xfit` | `measure.qmd` |
| Score candidates as real or bogus, train, review | xScan | `xscan` | `classify.qmd` |
| FITS pair to candidate catalog, end to end | checkout example | none | `transient-chain.qmd` |
| Error bars and correlated noise | xPois, xFit, xRep | none | `uncertainty.qmd` |
| One sharp image from registered frames with PSFs | xImage | `ximage` | `reconstruct.qmd` |
| Pump-probe X-ray detector traces | xRay | `xray` | `xray-traces.qmd` |
| Delay or cross-spectrum of sampled signals, radio recordings | xBeam | `xbeam` | `correlate.qmd` |
| Spread a batch over GPUs or nodes | Core executors | `--executor` | `scale.qmd` |
| Record run measurements, dashboard | xLens | `xlens` | `monitor.qmd` |

The optical steps chain in this order: read, align (xRep), subtract
(xPois), detect (xPois `identify_residual_hotspots`), measure (xFit), then
optionally classify (xScan). `first-difference.qmd` runs that order on a
CPU. A user can enter at any step with suitable arrays. xRay and xBeam are
separate paths. xImage takes frames that xRep has already registered.

## What needs a GPU, and which extra

`pip install cuphoton==<version>` is a CPU install. Route on these facts
and state the requirement with each piece:

| Piece | Runs on | Extra |
|---|---|---|
| Astropy FITS reads, xRep, xPois, xFit, xBeam arrays, xRay trace steps, xLens | CPU, base install | none |
| The same components on a GPU (`cupy` backend) | NVIDIA GPU, CUDA 13 driver | `gpu`, or the smaller `io` |
| xDR decode, `reader="xdr"`, any `device=True` read | GPU only | `io` or `gpu` |
| xScan training and inference on packaged datasets | CPU or GPU | `torch`, or `gpu` |
| xScan `predict_fits` and the `run-pipeline` device pipeline | GPU only | `gpu` |
| xImage | CPU or GPU | `ximage` |
| Transient chain example | GPU only | `gpu` and `catalog`, plus a checkout |
| xRay `detector-artifacts` with its default backend | GPU only | `gpu` |
| `--executor mpi` or `dragon` | GPU workers | `mpi` or `dragon`, with `gpu` |
| Review viewers and Bokeh pages | CPU | `viz` |

- The CPU backend is `cpu` in xRep and xPois and `numpy` in xFit and
  xBeam. `auto` ends on the CPU without an error. An explicit GPU backend
  fails when it cannot run. xBeam has no `auto`.
- The guide assumes a source checkout and tells you to build xDR's native
  extension. The release wheels already contain the native xDR, xFit,
  imaging, and structured xRay extensions, so a pip install needs only the
  `io` or `gpu` extra. A source or editable install still needs the build.
- `dragon` supports Python 3.12 and 3.13 only. `mpi` brings mpi4py, and the
  site supplies Open MPI. The `photometry` extra is Photutils for dataset
  and evaluation helpers. xFit's flux measurements do not need it.

## Where the obvious guess is wrong

- `cuphoton xdr` holds only `benchmark-fits`. Reading is the Python call
  `cuphoton.core.fits_io.read_fits_images`, and the FITS commands of other
  groups take `--fits-reader`. xDR decodes uncompressed images and lossless
  `GZIP_1` or `GZIP_2` tiles. `RICE_1`, `HCOMPRESS_1`, and quantized images
  go to Astropy. `inspect_fits_images` reports the reason per HDU in
  `xdr_unsupported_reason`, on a CPU.
- `cuphoton xfit` fits dipoles only. Single-source fits and forced PSF
  photometry are Python calls (`fit_single_sources`, `forced_psf_photometry`).
- xScan scores candidates that already exist and ships no trained
  checkpoint. Detection belongs to xPois.
- An xRep stack is a cube of separate resampled images with no variance.
  cuPhoton has no coadd. xImage is a reconstruction that needs a PSF and a
  variance plane per frame and returns no output variance.
- xRep needs a valid celestial WCS in each header. cuPhoton has no blind
  astrometric solver.
- The end-to-end chain is `examples/transient-chain/` in the checkout,
  started with its `launch.py`. No `cuphoton` command runs it.
  `cuphoton xscan run-pipeline` is a different device pipeline that takes
  aligned pairs, caller-chosen candidate positions, and a triplet fusion
  checkpoint.
- Four commands take the MPI and Dragon `--executor`: `xfit fit-dipoles`,
  `xscan infer-real-bogus`, `xscan run-pipeline`, and `xpois fit-batch`.
  `xpois subtract`, `xpois fit-kernel`, and the `xrep` commands do not. The
  `processes` and `threads` executors share one visible GPU. xRay and xBeam
  split work across GPUs with their own commands (see the reference).
- `cuphoton xbeam correlate-series` takes HDF5 signals described by a JSON
  file. `cuphoton xbeam correlate` is the radio path for VDIF recordings.
- The names mislead. xLens is run monitoring, not gravitational lensing.
  xRay is laser-on and laser-off detector stacks over delay, not X-ray
  astronomy event files. xBeam correlates signals and does not model beams.

## Answer shape

Keep it short. Give one entry per piece, in chaining order:

```
<step>: <component>
  CLI: cuphoton <group> <command>, or "Python only"
  Python: <module>.<name>
  Guide: https://github.com/NVIDIA/cuPhoton/blob/v<version>/docs/guide/<page>.qmd
  Example: <path in the tag tree>, or "none"
  Needs: <CPU or GPU>, extra <name or none>, inputs <what the step expects>
```

Then name the gap the user must fill between steps, such as candidate
selection or a trained checkpoint, and the matching skill when one exists:
`cuphoton-read-fits`, `cuphoton-align-fits`, `cuphoton-run-transient-chain`,
`cuphoton-propagate-uncertainty`, or `cuphoton-measure-signal-delay`. Ask
one question when the route depends on it: a GPU or not, a pip install or a
checkout, or whether the images carry a WCS and variance planes.

When cuPhoton does not cover the task, lead with that, and do not list
components that only sound related or invent an outside library:

```
cuPhoton <version> does not cover <task>.
Why: <one sentence, from what you checked>
Nearest piece, if it is a real prerequisite or follow-on step: <piece, and what it does not do>
```

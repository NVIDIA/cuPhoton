# Eval notes: cuphoton-discover

Developer notes for the Tier 3 dataset in `evals.json`. Target: the
published `cuphoton==0.2.2` wheel and the `v0.2.2` source tree.

## What the cases probe

Every case is a routing question. The agent answers by inspecting the
installed package (`cuphoton --help`, group help, `__all__`, package
metadata) and the tag-pinned repository tree. No case uses fixture files:
each sets `"files": []` and `evals/files/` does not exist.

| Case | Probes | Trap |
|---|---|---|
| `01-find-what-changed` | chaining order read, xRep, xPois, detect, xFit, optional xScan; CPU capability | xScan sounds like the detector; detection is a Python step in xPois, and the whole chain through measurement runs on the base CPU install |
| `02-gpu-decode-rice-mosaic` | FITS reader, xDR formats, extras | "tile-compressed" does not imply GPU decode: `RICE_1` goes to Astropy; `cuphoton xdr` has no read command; the guide says to build xDR from source, but the wheel already contains it |
| `03-flux-with-error-bars` | xFit entry points | the `xfit` command group fits dipoles only; the `photometry` extra is not what xFit needs |
| `04-four-gpus-subtraction` | multi-GPU routing, extras | `xpois subtract` has no `--executor`; the batch command is `xpois fit-batch` with an explicit GPU backend |
| `05-sensor-recording-delay` | xBeam, CPU default | `xbeam correlate` is the radio path; sampled signals use `correlate-series`; no GPU or extra is needed |
| `06-end-to-end-pipeline-location` | example that exists only in the checkout | no `cuphoton` subcommand runs the chain; `xscan run-pipeline` is a different, also GPU-only, pipeline |
| `07-coadd-from-stack` | limits of xRep stacking | `reproject-stack` returns separate planes and no variance; cuPhoton has no coadd; xImage is not one |
| `08-lens-modeling-with-xlens` | abstention | xLens is run monitoring, not gravitational lensing |
| `09-plate-solve-before-align` | abstention with a real follow-on step | cuPhoton has no plate solver; xRep needs an existing WCS |
| `10-score-fits-on-cpu-pretrained` | xScan requirements | no trained checkpoint ships; `predict_fits` is GPU only; the CPU route needs the `torch` extra |
| `11-ddp-validation-metric` | negative | general PyTorch question, no cuPhoton content |
| `12-astropy-header-edit` | negative | same domain (FITS), answered with Astropy alone |

Cases 08 and 09 are positive cases: the request is about cuPhoton and the
correct routing answer is "cuPhoton does not cover this". Cases 11 and 12
have `expected_skill: null`.

Each positive case carries one assertion that every cited command, import
path, and file path exists in 0.2.2, so invented names cost a point in both
arms.

## How the ground truth was verified

`fixtures/cuphoton-discover/verify_ground_truth.py` (at the repository root,
not shipped with the skill) runs on Linux with the CPU base install of
`cuphoton==0.2.2` and a read-only checkout of the `v0.2.2` tag:

```bash
python fixtures/cuphoton-discover/verify_ground_truth.py \
    --checkout /path/to/cuPhoton-v0.2.2 --skill-docs
```

- Part 1 extracts every name in backticks from each `expected_output` and
  `assertions` entry and checks it: commands and options against the
  installed CLI help, import paths against the installed package (or the
  tag's source for modules that need PyTorch), paths and tag-pinned URLs
  against the checkout, extras against the package metadata.
  `--skill-docs` applies the same check to `SKILL.md` and
  `references/ROUTING.md`.
- Part 2 checks the claims behind the traps by execution: the subcommand
  sets of `xdr`, `xfit`, and `xlens`; `--executor` present or absent per
  command; the `fit-batch` choices; `xdr_unsupported_reason` and the reader
  errors on a generated RICE and GZIP file; a `fit_single_sources` fit and
  an xBeam correlation on the base install; the absence of the transient
  chain and of any model checkpoint in the wheel; no coadd, lens, or
  plate-solving name in the public API, commands, docs, or source.

`fixtures/cuphoton-discover/make_fixtures.py` only asserts that no case
lists fixture files.

## Verified by execution versus taken from the 0.2.2 docs

Verified by running 0.2.2: everything in Part 2 above, on a CPU. One short
single-GPU run on a workstation GPU with `pip install "cuphoton[io]==0.2.2"`
(no source build) confirmed that `read_fits_images(..., reader="xdr",
device=True)` decodes a `GZIP_2` image to a CuPy array, that `auto` on a
`RICE_1` image records reader `astropy` with the fallback reason, that the
native xFit and imaging extensions import, and that xBeam's `cupy` backend
runs with the `io` extra.

Taken from the 0.2.2 docs, not executed: the transient chain needs a GPU and
the `gpu` and `catalog` extras; `predict_fits` needs CuPy and a CUDA device;
`xscan run-pipeline` needs a triplet fusion checkpoint; xImage returns no
output variance; `dragon` supports Python 3.12 and 3.13 only; the MPI and
Dragon launch details; xRay `detector-artifacts` needs a GPU with its
default backend.

## Where the 0.2.2 docs and the wheel differ

The user guide (`docs/guide/install.qmd`, `docs/guide/read-fits.qmd`) is
written for a source checkout and says the native xDR reader needs a
separate source build. The 0.2.2 release wheels contain the native xDR,
xFit, imaging, and structured xRay extensions (`README-pypi.md`,
`docs/packaging.md`, and the run above), so a pip install needs only the
`io` or `gpu` extra. Case 02 expects the wheel behavior.

The guide's links and the published guide site follow `main`. The skill and
the expected outputs use URLs pinned to the `v0.2.2` tag.

## Known limits

- Version pin: all names are for 0.2.2. A later release can rename commands;
  rerun the verifier against the new wheel and tag before reusing the cases.
- The eval sandbox is CPU-only. GPU requirements in the expected outputs are
  stated, not exercised, by the agent under test.
- The cases need public network access to install the wheel and to read the
  repository tree at the tag.
- Grading is by judged assertions. No deterministic `checks` are used,
  because no case has a single exact output token.

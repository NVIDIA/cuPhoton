# Evaluation notes for cuphoton-align-fits

Tier 3 dataset: 10 positive cases and 2 negative cases. Every expected number
was reproduced with `cuphoton==0.2.2` on CPU (Python 3.12, Linux) using the
`cuphoton xrep reproject-stack` CLI and the `cuphoton.xrep` Python API.

## Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-two-visits-to-reference | Basic stack onto a reference HDU, per-plane coverage, common-source centroid, cube WCS at center and corners, units | Written cube has no `BUNIT`; the unit must come from the inputs |
| 02-mosaic-grid-in-hdu2 | Destination grid in a non-default HDU | Without `--target-hdu 2` the CLI takes HDU 1 (a 40 x 40 detector frame) |
| 03-surface-brightness-background | Area scaling for surface brightness (`MJy/sr`, 1.1 and 1.8 to 1.5 arcsec/pixel) | Default area scaling turns a 7.5 background into 13.96 and 5.21 |
| 04-flux-per-pixel-photometry | Area scaling for flux per pixel (`electron`, 0.20 and 0.30 to 0.25 arcsec/pixel) | Disabling area scaling gives 3200 and 7190 instead of 5000 |
| 05-science-hdu-differs | Inputs whose science HDUs differ | `--hdu 1` for both aligns the weight map of `night2.fits` |
| 06-pointing-without-overlap | Per-exposure overlap, including none | The CLI exits 0 and writes an all-NaN plane for the off-field pointing |
| 07-inaccurate-header-astrometry | Common-source check in destination pixels | Output WCS matches the reference exactly, yet the star is 3.0 pixels off |
| 08-frame-without-wcs | Input lacking a celestial WCS | Primary header has `RA`/`DEC` pointing keywords that invite an invented WCS |
| 09-variance-and-dq-planes | Masked-array API, footprint bit, bitwise-OR flags, variance | Default `invalid_mask_value=1` is this dataset's bad-pixel bit |
| 10-bilinear-science-and-dq | Science plus DQ with bilinear four-neighbor propagation | The Lanczos masked path gives 288/36/64 instead of 96/4/16 |
| 11-cutout-without-resampling | Negative: pixel cutout from one file | No reprojection involved |
| 12-combine-aligned-cube | Negative: median combine of an already aligned cube | No reprojection involved |

Positive prompts name cuPhoton xRep and the CPU backend because several
expected counts (mask footprints, variance) are specific to its kernels. They
never mention the skill. Centroids are quoted as 0-based (x, y) with a 0.1
pixel tolerance: different window sizes move a flux-weighted centroid by about
0.02 pixel.

## Fixtures

`files/` holds 20 synthetic FITS files (8.6 to 54.7 KB, 548 KB in total):
TAN WCS, Gaussian stars at known sky positions, uniform sky, Gaussian noise
with fixed seeds. Optical frames are in `electron` (flux per pixel) around
RA 150.12, Dec 2.205; the infrared maps are in `MJy/sr`. No file name or
header carries a ground-truth value.

Regenerate and verify from the repository root (not shipped with the skill):

```bash
python fixtures/cuphoton-align-fits/make_fixtures.py skills/cuphoton-align-fits/evals/files
python fixtures/cuphoton-align-fits/verify_ground_truth.py skills/cuphoton-align-fits/evals
```

`make_fixtures.py` is byte-reproducible (no `DATE` or checksum cards).
`verify_ground_truth.py` reruns every case with cuPhoton 0.2.2, compares 96
values against its `EXPECTED` table, checks that each quoted number appears in
the matching case of `evals.json`, and exits non-zero on any mismatch. It also
recomputes the wrong-shortcut values quoted in the expected outputs.

## Known limits

- CPU only (`--backend cpu`, `backend="cpu"`); GPU backends are not exercised.
- Pinned to `cuphoton==0.2.2` through `scripts/requirements.txt`. Mask
  footprint counts and the propagated variance may change in other versions.
- Small fields with pure TAN WCS: no SIP or lookup-table distortion cases.
- Cases 09 and 10 use exact pixel counts from cuPhoton's kernels; an
  independent implementation can differ by a few pixels at footprint edges,
  which the assertion tolerances allow for.

## SKILL.md against cuPhoton 0.2.2

No instruction in SKILL.md contradicted the 0.2.2 CLI or API. Observed
behavior that the skill does not spell out, recorded here for case authors:

- With `--target-wcs` and no `--target-hdu`, the CLI uses the first image HDU
  (HDU 1 of `survey_template.fits`).
- An input with no celestial WCS makes `reproject-stack` exit 1 with
  `ERROR: Number of world inputs (1) does not match expected (2)`; the message
  does not name the file or the missing WCS.
- An input with zero overlap is not an error: exit code 0 and an all-NaN plane.
- `ReprojectionSpec.invalid_mask_value` defaults to 1, the same value the
  skill's example uses; a dataset whose bit 1 means bad pixel needs another
  value, as the skill says ("spare invalid-footprint bit").
- `reproject_array(..., source_mask=...)` propagates flags over four neighbors
  for both `bilinear` and `lanczos3`; only with `interpolation="bilinear"`
  does that match the science kernel, which is what the skill instructs.
- The written cube adds `BACKEND`, `INTERP` and `COUNT` cards, is float32, and
  has no `BUNIT`, as the skill states. The CLI also saves
  `artifacts/mask_stack.npy` (boolean, True where a plane has no coverage).

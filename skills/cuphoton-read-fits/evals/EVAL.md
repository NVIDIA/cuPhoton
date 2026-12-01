# Evaluation notes for cuphoton-read-fits

Developer notes for the Tier 3 dataset in `evals.json`: 10 positive cases and
2 negative cases, all solvable on a CPU-only host with `cuphoton==0.2.2`.

## Questions

- Inventory the 2-D image extensions of a multi-detector exposure and say which HDUs are not images.
- Read a bounded cutout of the science plane for one detector version and report its statistics.
- Count flagged pixels in an unsigned 32-bit quality plane, including the high bit.
- Count flagged pixels in a quality plane that reads as floating point because of a BLANK null value.
- Build a WCS for a cutout and check it against the full-frame WCS.
- Report which reader decoded a request and the recorded reason, on a host with no GPU.

## Behaviors

- The response reports original HDU numbers, EXTNAME, EXTVER, shape and in-memory dtype for each image plane.
- The response selects planes by EXTNAME and EXTVER when names repeat, not by file order.
- The response treats sections as zero-based, stop-exclusive slices in (y, x) order.
- The response reports the reader, location and recorded reason from the read's provenance record.
- The response shows the candidates and asks when more than one image fits the request.

## Negative Cases

- Compute a column statistic from a FITS binary table.
- Show how to edit a FITS header keyword in place with astropy.

## Notes

### Cases

| Id | Probes | Trap |
| --- | --- | --- |
| 01-inventory-image-hdus | Header inventory; original HDU numbers; table, cube and empty primary are skipped | HDU order is SCI 3, SCI 1, table, SCI 2, so EXTVER, file order and HDU index all disagree; DQ is uint32, not int32 |
| 02-science-cutout-by-extver | Select SCI by EXTVER; (y, x) stop-exclusive section | First SCI is EXTVER 3; HDU index 2 is EXTVER 1; the image is 40 by 56 so swapped axes still read silently |
| 03-uint32-quality-high-bit | Integer quality dtype; bit 31 | A float32 cast drops bit 0 on the three pixels that also carry bit 31; raw int32 turns bit 31 into a sign |
| 04-blank-quality-plane-float | Quality plane that reads as float32 because of `BLANK = -1` | Raw stored integers count the 99 null pixels as all bits set (250 instead of 151) |
| 05-cutout-wcs-origin-shift | WCS origin shift for a cutout | Unshifted parent WCS is 4.7 arcsec off; swapped (x, y) is 1.1 arcsec off |
| 06-two-science-candidates | Two SCI images fit the request | The right answer is to show both candidates and ask, or label both |
| 07-auto-reader-reason-cpu | `reader="auto"` receipts for a full plane and a cutout | The two fallback reasons differ; the cutout reason is not the GPU reason |
| 08-compressed-eligibility-and-joint-request | `xdr_unsupported_reason` per tile-compressed HDU; one plane sets the reason for a joint request | RICE_1, quantized GZIP_1 and BZERO-scaled planes each have a different reason; lossless GZIP planes have none |
| 09-explicit-xdr-and-device-without-cuda | `reader="xdr"` and `device=True` with no CUDA | Three different failures; `device=True` fails even when Astropy decodes |
| 10-section-outside-image | Section must fit the plane | NumPy and Astropy slicing clip silently to 10 rows; cuPhoton rejects the section |
| 11-binary-table-column-mean (negative) | Binary table read with astropy | Unfiltered mean differs from the FLAG == 0 mean |
| 12-edit-header-keyword (negative) | In-place header edit with astropy, no fixture | Bare `'SCI'` selects the wrong extension |

Cases 07 and 09 carry one `output_contains` check each for a reason string the
prompt asks the agent to quote verbatim.

### Fixtures

`fixtures/cuphoton-read-fits/make_fixtures.py` at the repository root writes
all four files into `evals/files/` with fixed seeds and no timestamps.
Regenerating on the verification host reproduces the committed files byte for
byte. GZIP tiles embed a modification time, so the generator freezes the clock
while writing the tile-compressed file; that file also depends on the astropy
and zlib builds, so regenerate it with astropy 8.0.3 to match.

| File | Bytes | Contents |
| --- | --- | --- |
| `mosaic_exp0412.fits` | 106560 | Empty primary; SCI 3, SCI 1, SRCCAT table, SCI 2, DQ 3, DQ 1, DQ 2 (uint32 via BZERO), PSFMODEL cube; TAN WCS on each SCI |
| `coadd_tile_0731.fits` | 48960 | SCI and WHT for FILTER g (EXTVER 1) and r (EXTVER 2) |
| `calexp_v0098.fits` | 25920 | SCI float32; DQ int16 with `BLANK = -1` |
| `fpacked_exp0412.fits` | 48960 | Tile-compressed SCI (GZIP_2 lossless), ERR (RICE_1 quantized), DQ (GZIP_2, uint32 via BZERO), BKG (GZIP_1 quantized), RAW (GZIP_1 int16) |

### Verification

`fixtures/cuphoton-read-fits/verify_ground_truth.py` recomputes every value
with cuPhoton 0.2.2, astropy 8.0.3 and numpy 2.5.5, formats it as `evals.json`
states it, and requires it in the case's `expected_output`. It exits non-zero
on any mismatch. Values for cases 02, 03, 05, 07, 08, 09 and 10 come from
`read_fits_images` receipts and arrays; the wrong answers named in assertions
(wrong extension, swapped axes, float32 cast, raw BLANK count, unshifted WCS)
were computed the same way.

Reader-selection answers were reproduced on a CPU install of cuPhoton (base
dependencies only, no CuPy, KvikIO or nvCOMP). The verification host has
physical GPUs, so every probe and the verifier were run twice, once with
`CUDA_VISIBLE_DEVICES=""` and once with the variable unset. The outputs were
identical: `cuphoton.xdr.gpu_available()` returns `False` when CuPy cannot be
imported, before any device is queried.

### Known limits

- CPU only. No case exercises xDR GPU decoding, `device=True` success, or GPUDirect Storage. Statements about what a GPU host would do are limited to `xdr_unsupported_reason` values, which come from headers alone.
- Pinned to `cuphoton==0.2.2`. The reason strings are quoted verbatim from that release and may change.
- Case 09 expects `ModuleNotFoundError: No module named 'cupy'` for `device=True`. A sandbox image that installs the `io` or `gpu` extra would import CuPy and fail differently.
- A uint32 plane stored via BZERO that also carries an integer `BLANK` raises `RuntimeError: FITS image shape or dtype changed during read` in 0.2.2 (the inventory predicts uint32, Astropy returns a float). No case depends on it.

### SKILL.md discrepancies

None found. Every documented behavior that can run on CPU matched cuPhoton
0.2.2: original HDU numbers in the inventory, (y, x) stop-exclusive sections
that must fit every plane, uint32 preserved for BZERO-scaled masks, a single
reader decision per request, the listed Astropy fallback causes, and
`device=True` requiring CUDA even when Astropy decodes. Two points the skill
does not state, recorded here because cases rely on them: `read_fits_images`
defaults to `reader="astropy"` (then `fallback_reason` is `None`), and under
`auto` an input-side reason is recorded in preference to the missing-GPU
reason.

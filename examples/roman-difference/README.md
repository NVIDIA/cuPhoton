# Difference imaging with Roman commissioning data

This example builds a reference from seven WFI01/F146 exposures of the Large
Magellanic Cloud, matches it to an eighth exposure and subtracts it. All eight are native Level 2
ASDF products from program 1018, Dataset M. The run also plants a point source
in a copy of the target detector image and measures it after alignment and
subtraction.

From the root of this cuPhoton checkout, run the following command with uv and
internet access. The locked Python 3.12 environment uses the CPU backends of
xRep and xPois.

```bash
uv run --locked --script examples/roman-difference/run.py
```

The first run downloads 1.66 GB. Subsequent runs verify and reuse the files in
`~/.cache/cuphoton/roman-m-1018`. Use `--data-dir DIR` to select an existing
cache and `--output DIR` to change the default `roman-difference-output/`.

## Inputs and output

The selection takes the first eight visits in the Nov 29–30 F146 sequence, all
on **2026-11-29 between 23:22 and 23:41 UTC**. The STScI article calls the
sequence CAR-166.1, and the visit table labels it CAR-166. The final visit,
`0101802001001001010`, supplies the held-out target. The manifest lists the
eight archive filenames, MAST download URLs, sizes, timestamps and SHA-256
digests. The program verifies the hashes and compares the Level 2 identities
and start times with native ASDF metadata. [STScI Dataset M](https://roman-docs.stsci.edu/roman-news-hub/roman-commissioning-datasets/high-cadence-time-series-datasets) · [Visit table](https://roman-docs.stsci.edu/files/278176941/278176948/1/1796739031571/visits_M.csv) · [Input manifest](flight-manifest.json)

| Output | Contents |
| --- | --- |
| `difference.png` | Matched reference, unmodified target and signed flight-data difference over the full common field. |
| `injection.png` | The same comparison at the injection site. The circle marks the five-pixel measurement aperture. Tan pixels in both figures are masked. |
| `difference.asdf` | Science arrays, cutout GWCS, local solid angles, coverage, fit mask, kernel, diagonal variances, native and propagated DQ planes and usable-pixel masks. The native DQ arrays each carry their detector origin. |
| `measurements.json` | Checksums, software versions, crop origins, direct GWCS checks, matched star coordinates, injected and measured fluxes, centroids and individual blank-aperture fluxes. |

The `difference` plane is the flight target minus the matched reference.
`injected_difference` is the repeat with the artificial source. Open the output
with `asdf.open`. Its `wcs` accepts zero-based cutout `(x, y)` coordinates.
Arrays use `[y, x]`.

## Registration, variance and flux

The default 384 × 384 grid starts at detector pixel (1852, 1852) of the first
reference. For each source, the mapping adds that output origin, projects to
the sky, inverts the native GWCS and subtracts the source crop origin. The code
checks xRep’s prepared map against 121 direct transforms per exposure, checks
the inverse round trip, and matches reference stars against independently
measured native centroids. It reopens the written product to verify the cutout
GWCS. In this field the seven cross-exposure comparisons yielded 162–204
mutual star matches each, with median separations of 0.053–0.079 pixel.
The worst numerical GWCS round trip was 0.000155 pixel. Individual stellar
matches in this crowded field reached 2.84 pixels.

These products have `cal_step.flux = INCOMPLETE` and carry calibrated rates
in DN/s. Their conversion to surface brightness is 0.21521181 (MJy/sr)/(DN/s).
`ERR` contains total uncertainty and `var_poisson` is the sole stored
variance component. The example checks that it is bounded by `ERR²` within
storage precision and scales `ERR²` by the square of the conversion. xRep
interpolates surface brightness with bilinear weights, propagates marginal
variance with squared weights, and checks both against direct calculations.
Flux sums use local GWCS pixel solid angles, about 2.80 × 10⁻¹³ sr here.
[RomanCal flux step](https://github.com/spacetelescope/romancal/blob/1.2.0/romancal/flux/flux_step.py) · [RomanCal surface brightness to flux](https://roman-pipeline.readthedocs.io/en/latest/roman/source_catalog/main.html#surface-brightness-to-flux-conversion)

The conservative native mask requires both `dq` and `dq2` to be zero and
checks the science and variance planes for usable values. This excludes
informational flags as well as bad pixels. The originals retain every uint32
bit. Each aligned DQ plane is the bitwise OR over contributing interpolation
taps. The reference averages sky-leveled pixels with equal weights and requires
a majority of the seven exposures at each pixel. All seven contribute across
the measured injection aperture. xPois fits a 5 × 5 constant kernel and a
differential sky level to match reference to target. The two fits use the same
16-pixel exclusion radius around the injection, and their fitted kernels agree
exactly. [Roman WFI data quality](https://roman-docs.stsci.edu/data-handbook/wfi-data-levels-and-products/data-quality-information)

## Recovery on this field

The injected source uses a sky-subtracted empirical target star truncated at
six native pixels. It is shifted to a subpixel location and added before xRep
with a known integrated flux. This deterministic signal adds no source shot
noise. The flux measurement uses a five-pixel aperture and an off-source,
masked sky annulus spanning 7–10 pixels.

| Measurement | Default run |
| --- | ---: |
| Injected integrated flux | 3.80281 µJy |
| Aligned integrated increment | 3.80281 µJy |
| Injected increment inside the aperture | 3.72684 µJy |
| Recovered aperture flux on the difference | 3.70628 µJy |
| Same aperture on the unmodified difference | −0.02021 µJy |
| Recovered aperture flux after control subtraction | 3.72649 µJy |
| Centroid error | 0.0608 pixel |
| Blank pixel scatter, 1.4826 × MAD | 0.02512 MJy/sr |
| Blank aperture scatter, standard deviation over 30 positions | 0.15364 µJy |

The raw aperture measurement is 2.54% below the total injection. About 2.00%
of the injected flux falls outside the aperture after alignment. Blank
apertures use the same radius, subpixel phase and annular sky estimator and
are selected using the reference and validity masks. Their scatter includes
resampling correlations, local sky estimates and subtraction residuals. The
diagonal variance estimate for the aperture sum alone is 0.05567 µJy. The
reported recovery tests one location, one pixel phase and one empirical PSF.

# A light curve on dithered detector pixels

Measure the changing brightness of a simulated microlensed star in a crowded field. The 64 exposures visit a pattern of 16 detector positions four times. A catalog supplies the approximate source position and the dithers. The fit refines one position correction shared across the sequence and measures a separate signed flux in each exposure.

From the cuPhoton checkout, run

```bash
uv run --locked --extra photometry python examples/dithered-lightcurve/run.py --output light-curve.csv
```

For xFit on a CUDA 13 GPU, run

```bash
uv run --locked --extra gpu python examples/dithered-lightcurve/run.py --device cuda --output light-curve-cuda.csv
```

The CSV gives the time in minutes, injected and measured excess flux in electrons per second, conditional flux error and validity of each fit. The seeded injection peaks at 297.37 electrons/s at 480 minutes. The script also prints the fitted position correction in detector pixels.

## Measuring the star

At each trial position, Photutils evaluates the detector-dependent PSF on the native pixels of each distinct stamp. Epochs share a template when both the detector coordinates and stamp origin match exactly. The example restores the templates to observation order before passing them to xFit. It minimizes the sum of the pixel chi-squares over all epochs, fitting independent fluxes at each trial position. On the GPU path, the images stay on the device while each trial transfers its PSFs and positions to the GPU and returns its objective value to SciPy. [Fit and exact-position reuse](lightcurve.py)

Both science and reference exposures include sky, a steady neighbor and the unlensed source. Each epoch has its own independently drawn, co-pointed reference. The difference variance is the sum of the two expected Poisson variances. The fit uses these variances and masks a bad detector column. The reported xFit flux error is conditional on the fitted position, supplied PSF and per-pixel variance.

The simulator integrates Gaussian profiles over detector pixels and blends four field-grid nodes. The fitter samples an oversampled Photutils grid of the same optics. The analytic PSF has unit total integral, so the fitted amplitude includes the modelled light outside the stamp. [Simulation and CLI](run.py)

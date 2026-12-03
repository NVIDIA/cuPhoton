# Select a synthetic PSF width with eight complete XPOIS fits

The nominal fixture plants a 15 × 15 subtraction kernel, a constant sky
background, and two sources excluded from the fit. Eight hypotheses scale
both Gaussian widths from 0.75 to 1.25 times their planted values. Each
hypothesis has nine Gaussian-polynomial basis terms. The benchmark projects
all 72 terms together, runs the native constant-kernel solver once per
hypothesis, and selects the smallest weighted residual sum of squares.

From this directory, with a CUDA 13 cuPhoton native build and CuPy installed,
run the two production projection controls:

```bash
python benchmark_width_search.py --modes dense separable --output controls.json
```

Build the optional contraction providers for your GPU and compare them on
the same synthetic exposure. This example targets a B200:

```bash
CUDA_ARCH=sm_100 ./build_calibration.sh build 15 72
OPENBLAS_NUM_THREADS=1 python benchmark_width_search.py \
    --build-dir build --size 512 --warmups 2 --repeats 7 --output widths.json
```

`native`, `dynamic` and `fixed55` select native double precision, automatic
fixed-point precision, and 55-bit fixed-point precision in cuBLAS. `fp8`
and `fp4` select the paper's residue-based schemes. These five modes use
the same CuPy patch packing and 72-column contraction. The `dense` and
`separable` controls use cuPhoton's native preparation routines.

The JSON records synchronized host latency for bank preparation and for the
eight fits plus model selection. The independent CPU checks compare every
hypothesis's coefficients, fitted image, residuals, mask, and score against
FFT convolution and weighted QR. The selected width must recover both
planted fluxes. Each fit has a digest of its full scientific result. Use
`--save-fits DIR` to retain all eight sets of output arrays per mode.

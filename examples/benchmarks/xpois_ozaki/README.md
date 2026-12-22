# Experimental Blackwell XPOIS projection

This experiment runs the FP4 E2M1 and FP8 E4M3 schemes of Mazumder, Calotoiu and Hoefler on the nine 15 × 15 basis kernels of a cuPhoton constant-kernel fit. It implements the paper’s scaling, low-precision residue products and exact reconstruction for an inner dimension of 225. It selects its own moduli and forms for that dimension. [Paper](https://arxiv.org/html/2609.37693v1)

On Linux with CUDA 13.5 and a B200 or GB300, use an environment that supplies NumPy, CuPy and cuPhoton’s native imaging extension. From this directory, run the following commands.

```sh
python verify_scheme.py
./build_projection.sh
python check_projection.py
```

The generated tables are included. To reproduce them, run `python generate_scheme.py`. The search considers one-limb, two-limb Toom and two-limb schoolbook forms over a finite pool of prime powers and bases. It selects 21 moduli for each format. Their products exceed the signed reconstruction window for 225 terms, and the verifier tests every residue pair. The hardware test compares the GPU result with independently rounded, scaled integer dot products.

The [constant-kernel benchmark](../benchmark_xpois_native_fp64.py) generates
a 512 × 512 reference, target, variance and mask and runs the public native
solver. These commands measure one complete host-to-host fit in each fresh
process. Run them from this directory after building the projection library
and the native imaging extension from this checkout.

```sh
(
    set -e
    bench=../benchmark_xpois_native_fp64.py
    python "$bench" single --size 512 --warmups 0 --repeats 1 --output native.json
    for mode in fp4 fp8 fp4-gather fp8-gather; do
        XPOIS_PROJECTION_MODE="$mode" LD_PRELOAD="$PWD/paper_projection.so" \
            python "$bench" single --paper-projection "$mode" --size 512 \
            --warmups 0 --repeats 1 --output "$mode.json" 2>"$mode.log"
        grep -E "XPOIS_PROJECTION mode=$mode calls=[1-9][0-9]* rows=[1-9][0-9]* " \
            "$mode.log"
    done
)
```

The JSON records the requested mode in `parameters.paper_projection`, the
synchronized elapsed time and the science checks, including aperture fluxes.
The `paper_dispatch` check requires positive intercepted calls and exactly
one projection for each selected row across all warmups and repetitions.
Failure returns exit code 1. The separate exit line in stderr records the
process-wide counters for each mode. For one fit on this
fixture, `rows` must equal `science[0].fit_rows`, and `calls` must be
positive. A zero count means the interposer forwarded all projection calls
to cuBLAS. The FP4 and FP8 materialized modes intercept the selected-patch
9 × 225 FP64 GEMM. The two gather modes pack directly from the image.
`XPOIS_MARK_PROJECTION=1` emits NVTX ranges around the intercepted work.

Each GPU block gathers one selected 15 × 15 patch, computes its scaling exponent, and writes the low-precision residue planes from register-held pixel values. The default tile holds up to 16,384 selected pixels. Rebuild with `XPOIS_GATHER_TILE_ROWS=65536 ./build_projection.sh` to pack and project a full native chunk in one tile; this increases scratch allocation and reduces kernel launches. The fit reuses the packed basis across tiles and releases its scratch before the small linear solve. Check that `basis_packs` equals the number of fits and `gather_tiles` is positive. Setting `XPOIS_MARK_PROJECTION=1` also marks basis preparation. The direct GPU check exercises repeated calls, reordered patch centers and a partial tile against the same integer oracle.

The GEMMs store exact E2M1 or E4M3 values and accumulate in FP32. The E2M1 path uses unity block scales. The original two paths materialize the quantized operands. All four paths reconstruct each output with mixed-radix integer CRT and one final binary64 rounding. Per-vector truncation in the initial scaling step can lose low-order bits. The implementation assumes the finite inputs prepared by the native XPOIS solver.

## Empirical calibration

`benchmark_calibration.py` times a full call to
`cuphoton.xpois.empirical_correlation_factor` on device-resident residual
and variance images. For each weighting the diagnostic cuts windows at the
supplied positions, projects the residuals and variances, and measures both
the squared robust spread and the sample variance of the standardized sums.
The benchmark runs this calculation with six choices for the two projections.

| Mode | Contraction |
|---|---|
| `stock` | The public diagnostic with CuPy `einsum` |
| `native` | Native cuBLAS FP64 on the same operand layouts |
| `dynamic` | cuBLAS fixed-point FP64 emulation with dynamic mantissa control |
| `fixed55` | cuBLAS fixed-point FP64 emulation with 55 mantissa bits |
| `fp8` | Paper residue products using E4M3 inputs and FP32 accumulation |
| `fp4` | Paper residue products using E2M1 inputs, unity block scales and FP32 accumulation |

Use Linux, a CUDA 13.5 toolkit with matching cuBLAS and cuBLASLt libraries,
NumPy, CuPy and this checkout of cuPhoton. Build into a directory outside
the source tree. Set `CUDA_ARCH` to `sm_100`, `sm_103` or `sm_120` for
your device. From this directory, the following commands build both shapes.

```sh
export CUDA_HOME=/usr/local/cuda-13.5
export CUDA_ARCH=sm_103
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
build_dir="$(mktemp -d)"
./build_calibration.sh "$build_dir" 15 3
./build_calibration.sh "$build_dir" 63 32 64 128 256 512
```

If the Python environment ships another version of cuBLASLt, its loader
can resolve the two libraries to different toolkit versions. Use the
following setting for the standalone calibration, width and square
benchmarks in that environment.

```sh
export LD_PRELOAD="$CUDA_HOME/lib64/libcublasLt.so.13:$CUDA_HOME/lib64/libcublas.so.13"
```

Each stamp side gets its own certified set of moduli for the actual dot
length. The independent verifier checks every modular residue pair, the
accumulation and reconstruction bounds, and exact scaled reference dots.
The build records the certificate and verification JSON beside the compiled
libraries. Each standalone library accepts one weight count and one dot
length. Its symbols and modulus tables are isolated so several libraries can
be used in one process.

Start with the deterministic synthetic image and a nested bank of
two-component PSF weights. Set `--positions` and `--repeats` to adjust
the number of noise windows and timed trials. The stock-only command also
works without building the libraries.

```sh
python benchmark_calibration.py --build-dir "$build_dir" --output synthetic.json
python benchmark_calibration.py --modes stock --widths 32 --positions 256
```

For an observation, supply an NPZ with matching two-dimensional arrays
`residual` and `variance`, finite `weights` of shape `(q, side, side)`,
and `xy` of shape `(n, 2)` in pixel coordinates. Each bank prefix uses the
same positions. The optional [FITS preparation script](prepare_calibration_field.py)
builds this NPZ from aligned `REFERENCE`, `TARGET`, `VARIANCE` and
binary `FIT_MASK` FITS image extensions (1 selects a fit pixel). It fits
the background and subtraction kernel, selects 64 suitable sources, makes
eight weightings per observed profile and samples 4,096 quiet positions.
Choose a field large enough for those selections. An optional
`--crop Y0 Y1 X0 X1` uses zero-based indices and exclusive upper bounds.

```sh
python prepare_calibration_field.py registered.fits field.npz --profiles 64 --positions 4096
python benchmark_calibration.py --build-dir "$build_dir" --observation field.npz \
    --stamp-size 15 --widths 3 --analytic-control --positions 4096 --output control.json
python benchmark_calibration.py --build-dir "$build_dir" --observation field.npz \
    --stamp-size 63 --widths 32 64 128 256 512 --positions 4096 --output bank.json
```

The three-weight control uses a circular Gaussian flux weight and its two
position derivatives (`psf_weights(2, 15)`) on the **same residual, variance
and positions**. The larger comparison uses the supplied empirical weights.
The production diagnostic drops out-of-frame or invalid windows separately
for each stamp size.

For each width, an untimed warmup verifies the count of valid positions and
both calibrated arrays against an independent NumPy implementation that
extracts the windows, multiplies the flattened weights and computes both
statistics. The maximum allowed absolute error for each array is 1e−10.
Timed rounds rotate the mode order and synchronize the current CUDA stream
before and after every diagnostic. JSON reports all synchronized samples in
milliseconds, both calibrated arrays, maximum absolute errors, and library
digests. Use multiple fresh processes for timing comparisons. Device upload,
compilation, CPU validation, backend handle creation and JSON serialization
are outside the timed region. The paper implementations quantize and pack on
every contraction; fixed-55 and dynamic use distinct cuBLAS handles with the
eager emulation strategy. NVTX marks each measured width and mode.

# FP64 projection and uncertainty calibration on Blackwell GPUs

For a single dense 1024 × 1024 constant-kernel fit, separable FP64 filters shortened the complete solve from 6.51 to 5.24 ms on B200 and from 23.35 to 8.25 ms on GB300. A wider uncertainty calibration favored different arithmetic. At 512 PSF weightings, the paper’s FP8 scheme beat native FP64 on GB300 and RTX PRO 6000 Blackwell, and cuBLAS fixed-point emulation with a 55-bit bound was fastest on all three GPUs.

## Constant-kernel fits

The solver fitted nine independent Gaussian-polynomial coefficients and one background to registered images using 15 × 15 kernels. Five horizontal filters supplied the nine vertical projections. The dense case selected 1,012,827 pixels. The sparse mask selected 61,518 pixels in 16 × 16 stamps. Each time below is the median of three fresh-process medians, with two warmups and seven synchronized host-input to host-result solves per process. Peak MiB counts incremental live device allocations in a separate cold trace, including inputs, outputs and library workspaces.

| 1024 × 1024 workload | B200, ms | GB300, ms |
|---|---:|---:|
| Dense mask, fresh reference, native patch GEMM | 6.51 | 23.35 |
| Dense mask, fresh reference, separable | 5.24 | 8.25 |
| Sparse mask, fresh reference, native patch GEMM | **4.59** | 5.42 |
| Sparse mask, fresh reference, separable | 4.76 | **5.14** |
| Dense mask, already prepared with patch GEMM | 4.14 | 6.71 |
| Dense mask, already prepared with separable filters | 4.30 | 6.74 |

Whole-solve latency also depends on delivery to host memory. A B200 replay on the same card and native binary measured 5.30 ms fresh separable and 4.08 ms prepared with the original harness. With freshly generated, byte-identical inputs in separate benchmark processes it measured 11.68 and 11.14 ms. Alternating those inputs in one process gave 5.06 ms fresh for both and 4.31–4.33 ms prepared. In paired traces of the prepared fit, the same 160 kernels took 0.80–0.81 ms in total, while copying the three 8 MiB images to pageable host memory took 1.33 or 5.73 ms. With the public runner, retaining the host heap reduced prepared latency from 10.60–10.87 to 4.31 ms and median minor page faults from about 1,780 to seven per fit. The [allocator comparison](CONSTANT.md#host-output-allocation-on-linux) reproduces this sensitivity. On GB300, the public runner reproduced the dense-mask advantage at 24.61 ms fresh dense versus 9.00 ms fresh separable. Measure full host delivery under the intended allocation and concurrency pattern before relying on the table for a latency target.

The fresh dense separable fit used 387.3 MiB on B200 and 387.2 MiB on GB300, down from 426.3 and 426.2 MiB. Profiles favored 128 CUDA threads per block on B200 and 64 on GB300. For sparse single fits, use the patch gather on B200 and separable filters on GB300 at the measured stamp coverage. Under a 256 MiB limit, a separate fused cuTile FP64 run held the dense fit to 112.2 MiB on both GPUs and took 26.26 ms on B200 and 26.51 ms on GB300.

In a separate 1024 × 1024 dense-mask comparison, replacing the 9 × 225 patch projection with dynamic cuBLAS emulation, paper FP4 or paper FP8 took **17.04, 33.35 and 36.27 ms** on B200, against a 6.56 ms native control. GB300 took **24.26, 39.99 and 38.68 ms**, against 23.37 ms native. On GB300 the FP8 GEMMs took only 2.68 ms, while residue packing took 19.76 ms. Each whole fit includes operand conversion and reconstruction. [Projection implementation and integer checks](README.md)

**Prepare a shared reference starting at two exposures** on both GPUs. Paired cumulative measurements held the separable algorithm fixed and changed the targets, masks and variance weights. Warm preparation took 1.06 ms on B200 and 1.59 ms on GB300. Its image, nine planes and basis occupied 80.02 MiB. Each exposure rebuilt its own weighted equations.

| Scheduling with a prepared reference, 12 exposures | Fits/s | Host-ready latency, ms | Ordered latency, ms | Peak MiB |
|---|---:|---:|---:|---:|
| B200, two pipeline slots | **210.40** | 8.13 | 9.12 | 725.6 |
| B200, two ordinary host workers | 159.61 | 11.80 | — | 725.6 |
| GB300, two pipeline slots | 160.97 | 11.96 | 12.01 | 725.6 |
| GB300, two ordinary host workers | **171.35** | 11.43 | — | 725.6 |

Under a 1 GiB incremental device-memory budget, use two bounded pipeline slots on B200 and two ordinary host workers on GB300. Ordered latency includes waiting for preceding exposures and was measured for the pipeline. One B200 four-slot cold run rejected a valid fit. Repeat attempts succeeded, but the cause remains unresolved. Four slots also exceeded the memory budget.

### Transient photometry

The nominal images contained +1 and −10⁻⁴ count transients. The stress case added a 10,000-count background, wider weights and a bright reference pixel, with +1 and −10⁻⁵ count transients. Recovered flux is the signed sum over a held-out 7 × 7 aperture. Clean residuals exclude the injected footprints.

| Separable fit | Bright recovered, counts | Faint recovered, counts | Clean residual RMS / maximum, counts |
|---|---:|---:|---:|
| B200, nominal | +0.999999999999666 | −0.000100000000231 | 1.43e−14 / 7.46e−14 |
| GB300, nominal | +0.999999999999617 | −0.000100000000147 | 1.43e−14 / 7.02e−14 |
| B200, stress | +1.000000000035 | −0.000009999628674 | 1.06e−10 / 1.71e−8 |
| GB300, stress | +0.999999999476 | −0.000009999323083 | 4.33e−10 / 8.90e−8 |

Nominal fits passed all 15 checks, including agreement with independent weighted CPU block QR. The stress faint-flux errors were 37.13 ppm on B200 and 67.69 ppm on GB300 against a 5 ppm limit. Both also failed the background and maximum-residual checks. The paper projections likewise failed the latter two checks. These measurements rule out adopting any tested constant-kernel arithmetic for photometry requiring those stress tolerances.

### Selecting a PSF width

An eight-hypothesis search on B200 projects 72 basis planes, fits eight complete constant-kernel models and selects the lowest weighted residual sum of squares. At 512 × 512, grouped separable preparation took 1.68 ms, compared with 15.77 ms for paper FP8 and 18.08 ms for paper FP4. The complete searches took 37.09, 51.81 and 54.50 ms, respectively. All three selected the planted widths and passed independent weighted QR and flux checks. A vendor-dynamic trial recorded a faster whole search, but its projection was slower and the downstream timing advantage disappeared under matched warm tracing. Use grouped native separable preparation for this search. [Eight-model benchmark](WIDTH_SEARCH.md)

## Wide uncertainty calibration

The separate `empirical_correlation_factor` diagnostic measured flux and centroid variance across 4,096 blank-sky positions on one registered image pair. The wide case evaluated 512 PSF weightings in 63 × 63 windows. Its two matrix products each reduced 3,969 pixels per weighting and position. The clock starts with resident residuals, variances, positions and weights, and ends after stamp gathering, both products, factor calculation and synchronization. The upstream image fit and one-time weight-bank construction are outside this clock. Each entry is the median of three process medians with five interleaved samples per implementation.

| Complete 512-weight call, ms | Stock CuPy | Native FP64 GEMM | cuBLAS dynamic | cuBLAS fixed-55 | Paper FP8 | Paper FP4 |
|---|---:|---:|---:|---:|---:|---:|
| B200 | 4.24 | 4.08 | 4.09 | **3.70** | 9.52 | 9.88 |
| GB300 | 35.44 | 35.27 | 6.00 | **5.47** | 10.50 | 10.83 |
| RTX PRO 6000 Blackwell Workstation Edition | 24.23 | 23.81 | 8.04 | **6.34** | 13.79 | 14.98 |

The standard three-weight, 15 × 15 control favored native FP64 over fixed-55 and paper FP8 on every GPU. Among nested banks of **32, 64, 128, 256 and 512** weightings on 63 × 63 windows, paper FP8 first beat matched native at **128 on GB300** and **256 on RTX PRO 6000**. Native won at every sampled B200 width against paper FP8. Fixed-55 first beat native at 32 on GB300 and RTX PRO 6000, and at 512 on B200. At 32 weights on RTX the measured difference was only 0.048 ms.

An independent NumPy calculation checked all 512 robust and 512 ordinary factors on the wide case. The largest absolute difference for either paper format was 1.53e−13. All three devices agreed with the stock implementation within 1e−10 absolute across the width sweep. The fixed-55 result supports evaluating this mode for wide calibration. Additional fields and outlier distributions are needed before selecting a fixed precision in production.

## Square matrix controls

On the RTX PRO 6000 Blackwell Workstation Edition, dense square products also favored accelerated arithmetic. Timings in milliseconds include encoding both operands and reconstructing the result for the paper implementations. At order 8192 the FP8 result differed from native by 3.07e−15 in relative Frobenius norm.

| Square order | Native FP64 | cuBLAS dynamic | cuBLAS fixed-55 | Paper FP8 | Paper FP4 |
|---|---:|---:|---:|---:|---:|
| 4096 | 73.76 | 6.50 | 4.09 | 22.74 | 25.62 |
| 8192 | 588.69 | 36.62 | 25.72 | 114.73 | 122.61 |

The paper paths use their respective FP4 or FP8 residue GEMMs and reconstruct with the Chinese remainder theorem. The vendor modes request cuBLAS fixed-point emulation. The square controls time matrix multiplication alone. [Paper by Mazumder, Calotoiu and Hoefler](https://arxiv.org/abs/2609.37693) · [cuBLAS floating-point emulation](https://docs.nvidia.com/cuda/cublas/#floating-point-emulation)

To reproduce the square controls, set `CUDA_ARCH` for the target GPU as described in the [build instructions](README.md). From the repository root, run the following commands for each fresh process.

```sh
bench=examples/benchmarks/xpois_ozaki
for order in 4096 8192; do
    "$bench/build_calibration.sh" build/square --square "$order"
    python "$bench/benchmark_square.py" --build-dir build/square --order "$order" \
        --output "square-$order.json"
done
```

The runner generates two seeded FP64 matrices with independent power-of-two row scales. It checks all entries against a fresh native result using relative Frobenius norm, plus 64 sampled dot products against a NumPy long-double sum scaled by the sum of absolute terms. Each mode warms once and runs five times in interleaved order. The JSON includes each synchronized sample and the input library hashes.

# Experimental Blackwell XPOIS projection

This experiment runs the FP4 E2M1 and FP8 E4M3 schemes of Mazumder, Calotoiu and Hoefler on the nine 15 × 15 basis kernels of a cuPhoton constant-kernel fit. It implements the paper’s scaling, low-precision residue products and exact reconstruction for an inner dimension of 225. It selects its own moduli and forms for that dimension. [Paper](https://arxiv.org/html/2609.37693v1)

On Linux with CUDA 13.5 and a B200 or GB300, use an environment that supplies NumPy, CuPy and cuPhoton’s native imaging extension. From this directory, run the following commands.

```sh
python verify_scheme.py
./build_projection.sh
python check_projection.py
```

The generated tables are included. To reproduce them, run `python generate_scheme.py`. The search considers one-limb, two-limb Toom and two-limb schoolbook forms over a finite pool of prime powers and bases. It selects 21 moduli for each format. Their products exceed the signed reconstruction window for 225 terms, and the verifier tests every residue pair. The hardware test compares the GPU result with independently rounded, scaled integer dot products.

Run a Python program that calls `cuphoton.xpois.ois.solve_constant_kernel(..., backend="native")` with a 15 × 15 kernel and Gaussian-polynomial components that produce nine basis kernels (for example, degrees 2 and 1). For example, with an existing fit script named `fit.py`, choose a projection per process.

```sh
XPOIS_PROJECTION_MODE=fp4 LD_PRELOAD="$PWD/paper_projection.so" python fit.py
XPOIS_PROJECTION_MODE=fp8 LD_PRELOAD="$PWD/paper_projection.so" python fit.py
```

The shared library intercepts the cuBLAS call matching the native solver’s 9 × 225 projection. Run one fit at a time in a dedicated process. Check the `XPOIS_PROJECTION` line at exit for positive call and row counts. The library forwards other GEMM shapes and leaves the default solver available when the experiment is disabled. Setting `XPOIS_MARK_PROJECTION=1` emits NVTX projection ranges.

The GEMMs store exact E2M1 or E4M3 values and accumulate in FP32. The E2M1 path uses unity block scales. The code materializes the quantized operands, reuses scratch across 21 moduli, and reconstructs each output with mixed-radix integer CRT and one final binary64 rounding. Per-vector truncation in the initial scaling step can lose low-order bits. The implementation assumes the finite inputs prepared by the native XPOIS solver.

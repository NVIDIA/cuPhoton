# Native FP64 constant-kernel image subtraction

Run the benchmark from the repository root in an environment with cuPhoton,
NumPy and SciPy. GPU modes also require CuPy and the built CUDA 13 native
imaging extension. Use the default native FP64 arithmetic with cuBLAS
emulation and experimental projection interposers disabled. Each invocation
generates its inputs locally and writes a JSON record to stdout or
`--output`. The record includes input hashes, software versions and, for a GPU
run, the device name, PCI address and native extension hash.

```sh
bench=examples/benchmarks/benchmark_xpois_native_fp64.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$bench" oracle --fixture nominal --size 64
python "$bench" single --fixture nominal --size 1024 --projection dense --output dense.json
python "$bench" single --fixture stamps --size 1024 --projection separable --output stamps.json
python "$bench" single --fixture stress --size 512 --projection dense --output stress.json
python "$bench" crossover --size 1024 --projection separable --counts 1 2 3 4 6 8 12 16 --output crossover.json
```

## Inputs and science checks

The nominal field uses a seeded normal reference and a 15 × 15 kernel with
nine Gaussian-polynomial terms. The target adds a constant background and
two Gaussian transients of integrated flux +1 and −0.0001. Each 7 × 7
transient aperture is withheld from fitting. Nominal variance ranges from
1 to 2, and a regular set of pixels is masked. The stamps fixture additionally
selects 16 × 16 regions on a 64-pixel grid. The stress fixture brings the
two Gaussian widths closer, introduces a bright reference pixel, adds a
large background, spans six decades in variance, and reduces the faint
transient to −0.00001. Use sizes 512 and 1024 for nominal, 1024 for
stamps, and 512 for stress to compare these regimes.

The independent CPU oracle uses SciPy FFT convolution of each basis and QR on
the weighted tall design. The record gives each gate, both measured aperture
fluxes, clean residual RMS and maximum, weighted chi-square, conditioning,
and the fitted, injected and QR coefficients. For each transient both the
absolute error (< 1e-9) and relative error (< 5e-6) must pass. The maximum
absolute residual outside the apertures in the valid interior must be below
1e-9. Other gates check the model, basis, masks, degrees of freedom, border,
reconstruction and chi-square. A science run exits zero when all its gates
pass. A failed gate exits one and preserves the measured values in JSON.
A rejected solve records the exception and its cause and exits one.

## Timing and reuse

`single` measures one public host solve from NumPy input through the return
of all NumPy outputs and device synchronization. `--prepared` prepares one
reference before the timed solves and reports the preparation cost and
retained device bytes separately. `--projection dense` and
`--projection separable` select the two implementations. The separable
CUDA kernels accept `--tile-width 32|64|128|256`.

`crossover` alternates fresh and prepared arm order by repetition. Each arm
solves the same exposure sequence, with a device synchronization at every
requested prefix and intervening exposure. Each prepared trial charges one
new preparation before its first exposure. The reported break-even is the
smallest *measured* count for which median cumulative reuse time is faster
at that count and every larger measured count. A null value means the tested
counts did not establish a sustained advantage.

`batch` cycles through four exposure variants with different targets, weights
and masks on one shared reference. It times complete ordered batches using
two warmups and seven measured repeats by default. The final cohort is checked
against the serial host API for exact equality of all returned arrays and
diagnostics. The science gates cover every distinct exposure in that cohort.
The following four runs illustrate the independent effects of projection,
preparation and scheduling.

```sh
python "$bench" batch --size 1024 --projection dense --scheduler serial --output serial.json
python "$bench" batch --size 1024 --projection separable --scheduler serial --output separable.json
python "$bench" batch --size 1024 --projection dense --prepared --scheduler serial --output reuse.json
python "$bench" batch --size 1024 --projection dense --scheduler pipeline --depth 2 --output streams.json
```

For combinations, repeat at each projection with and without `--prepared`
and at each pipeline depth (1, 2, 4). At each depth also run
`--scheduler threaded` to measure the public host solver on independent
streams. For example, the two commands below compare schedulers at the same
projection, preparation and depth.

```sh
python "$bench" batch --size 1024 --projection separable --prepared --scheduler pipeline --depth 2 --output combined.json
python "$bench" batch --size 1024 --projection separable --prepared --scheduler threaded --depth 2 --output threaded.json
```

Batch timing includes host input staging, GPU fitting, result transfers and
ordered delivery. Each service latency ends when the complete host result is
ready. Ordered delivery also includes waiting for preceding exposures. Both
start just before the respective scheduler stages the input or calls the
solver. The record includes individual latencies and fits per second.
Reference preparation and pipeline construction appear in the separate
initialization measurement. For comparative timings, run each arm in at
least three fresh Python processes and rotate the order of the arms.
`--warmups`, `--repeats` and `--exposures` control within-process sampling.

### Host output allocation on Linux

A complete fit returns three large NumPy images. The B200 1024² prepared
replay was sensitive to whether the host allocator retained those pages
between calls. On a glibc system, compare two fresh processes with the
same default CuPy configuration and CPU thread count. The second command
raises glibc’s mmap and trim thresholds for that process. It isolates the
cost of returning images to host memory and can retain more process memory.

```sh
OPENBLAS_NUM_THREADS=1 python "$bench" single --size 1024 --prepared \
    --projection separable --warmups 2 --repeats 7 --output default-heap.json
MALLOC_MMAP_THRESHOLD_=33554432 MALLOC_TRIM_THRESHOLD_=536870912 \
    OPENBLAS_NUM_THREADS=1 python "$bench" single --size 1024 --prepared \
    --projection separable --warmups 2 --repeats 7 --output retained-heap.json
```

## Device workspace

Capture a fresh process without warmups in Nsight Systems. The range includes
the selected solver workload, including preparation and staging. Fixture
generation and post-run validation occur outside the range.

```sh
nsys profile --trace=cuda,nvtx --cuda-memory-usage=true --sample=none --cpuctxsw=none \
    --export=sqlite --output=xpois-cold \
    python "$bench" batch --size 1024 --projection separable --prepared \
    --scheduler pipeline --depth 2 --warmups 0 --repeats 1 --output cold.json
python "$bench" workspace --trace xpois-cold.sqlite --output workspace.json
```

The reducer follows device allocation and deallocation events for the
process in the `xpois_workload` NVTX range. It reports the peak incremental
live device allocation above the starting level, including memory retained in
allocator pools. Pre-existing CUDA context allocations, host result storage
and host-pinned staging are outside that measure. Inspect the same trace in
the Nsight Systems timeline for kernel and copy overlap by stream.

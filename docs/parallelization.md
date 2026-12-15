# CPU parallelization

## 1. Objective

Compare a compiled serial and a compiled shared-memory parallel implementation of the same explicit finite-difference solver. Measure the speedup of the spatial pressure update within one simulation. No GPU, implicit solver, or MPI implementation is required.

**Implementation status:** both compiled kernels are implemented in
`src/acoustic_waves/solver.py`, with the serial kernel as the comparison baseline
and NumPy/physics checks providing independent validation. The row-wise `prange`
backend, thread control, benchmark runner and offline plots are implemented.
See the [performance experiments](experiments.md#7-performance-experiments) for
the current sweep protocol, figures and measurements.

## 2. Dependencies and task decomposition

At time $n$, every fluid cell reads only its own previous value, the current field at itself and its face neighbors, and immutable coefficients. Each cell writes a unique location in the next buffer. Thus the spatial stencil has independent writes and may be executed concurrently. Solid cells also receive their zero sentinel. Time levels are dependent and must remain ordered; finish the spatial update before rotating buffers. No worker may overwrite a value read by another worker in the current step.

Use row-wise partitioning of C-contiguous arrays: parallelize `j` (rows), keep `i` as the contiguous inner loop. Numba schedules rows among CPU threads. Avoid nested `prange`, locks, per-cell tasks, Python callbacks or allocations inside the stencil.

## 3. Required backends

| Backend    | Implementation                         | Purpose                                |
| ---------- | -------------------------------------- | -------------------------------------- |
| `serial`   | `@njit`, outer `range`                 | Compiled reference and timing baseline |
| `parallel` | `@njit(parallel=True)`, outer `prange` | Shared-memory CPU execution            |

Use the same masked face stencil, coefficient precomputation, precision, pulse initialization and buffer rotation for both. A single shared scalar stencil helper may be inlined, or matching kernels may be used with tests against drift. Keep `fastmath=False` for both initially. Do not compare pure Python against parallel JIT as evidence of parallel speedup.

Implemented in [solver.py](../src/acoustic_waves/solver.py): `serial_update` and
`parallel_update`, also exported as `update_serial` and `update_parallel`. Both
accumulate face differences in order j-1, j+1, i-1, i+1. The parallel decorator is
`njit(cache=True, parallel=True, fastmath=False)` and only the outer loop uses
`prange`. Low-level calls require matching C-contiguous arrays and three distinct
pressure buffers; callers own validation and must not mutate inputs during a call.

`run_parallel(model, recurrence_steps, dtype=np.float64, threads=None)` reuses
`create_serial_state` and the serial Taylor initializer. It returns levels k and
k+1 after k recurrences, including p0/p1 when k=0. It accepts nonnegative integer
counts and positive integer threads up to Numba's initialized maximum, rejecting
booleans and fractional values before setup. A requested thread count is temporary
and restored in `finally`, including after setup or stepping errors. `None` uses
the caller's current setting. Importing the package does not select a threading
layer or set thread environment variables. The serial public API is unchanged.

`iter_frames` uses these same prepared buffers and kernels to expose signed
pressure snapshots for preprocessing; its copies and thread-restoration points
are outside the benchmark path. It restores threads before every yield so a
consumer can pause or stop iteration safely. Initial/final inclusion, strides,
time levels, buffer ownership and both backends are tested. The runnable
`examples/iterate_frames.py` demonstrates consumption without rendering or saving.

The maximum thread pool size cannot be enlarged by `set_num_threads`. If needed,
set the process maximum before Python starts. Example from PowerShell (subject to
available hardware):

```powershell
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && NUMBA_NUM_THREADS=4 .venv/bin/python scripts/simulate.py --config configs/04_layered_circle.toml --backend parallel --threads 4 --steps 100'
```

Fresh `scripts/inspect_parallel.py --types` diagnostics on 2026-12-14 identified
the row loop as parallel for float32 and float64 and reported an already optimal
parallel structure with no allocation hoisting. Type reports show float32
neighbor differences and `a*curr+b*prev`, but a float64 flux accumulator, promoted
`d*flux` and final sum before casting to float32 storage. This matches the serial
baseline and must be retained when interpreting timings. See the
[measured validation and timing](experiments.md#9-engine-validation-and-representative-timing-2026-12-14).

### Optional optimizations, in order

- Precompute stencil coefficients and damping denominator outside the loop.
- Reuse three pressure buffers; avoid allocating a full-grid temporary per step.
- Use `float32` for performance runs and `float64` for reference validation; use a consistent arithmetic precision within each benchmark and report any promotion by the implementation.
- Inspect Numba `parallel_diagnostics(level=4)` and report actual thread counts via `get_num_threads()`; use `set_num_threads()` for the sweep.
- Only after a correct baseline, consider a fast interior path and separate boundary handling. Apply equivalent changes to both backends or report them as a separate optimization experiment.

## 4. Other computations

Geometry construction and coefficient initialization are independently parallelizable over cells but occur only once. Do not prioritize them. Receiver interpolation and snapshot conversion can be parallelized in principle, but the small receiver count and output bottleneck make them secondary. Manim rendering is a separate workflow, excluded from solver speedup. Multiprocessing across the four cases is not a substitute for single-simulation scaling.

If time permits, MPI domain decomposition can be investigated separately: split the rows among ranks, exchange one halo row with each adjacent rank per time step, compute interior rows while messages are in flight, and finish edge rows before advancing. The mask/coefficients and initial geometry are static; pressure halos are dynamic. This introduces communication and is not part of the required API, dependency set, or deliverables.

## 5. Performance protocol

Use scenario 04 for strong scaling. Use the grid/worker/step settings in `configs/benchmark.toml`, changing only the fields explicitly described there. Run on the same machine, using the same scenario, grid, step count and precision for each serial/parallel comparison. Thread counts must not exceed the runtime limit or available hardware; record skipped counts. Use physical cores first, logical cores only as an explicitly labeled extension. Prevent nested BLAS/OpenMP oversubscription if other threaded libraries are active.

Warm up both JIT backends using the same dtype/layout and the parallel runtime for each requested thread count. Exclude compilation, configuration, geometry, coefficient precomputation and pulse sampling, allocation, initial Taylor state, output, visualization and validation scans from the core timing. Start timing immediately before the first recurrence update, stop after the final buffer rotation, with synchronous kernel completion. Reinitialize buffers outside the timer for each repeat. The configured benchmark count means recurrence updates after initialization ($p^1$ already exists). Include all per-step loop and dispatch costs. Report optional end-to-end timing separately.

Use `time.perf_counter()` and at least five measured repeats. Report median and spread (e.g. min/max or interquartile range). Rotate or randomize measurement order if possible; record CPU model, core/thread counts, RAM, OS, Python/NumPy/Numba versions, dtype, grid, number of updates, Numba threading layer and effective threads. A benchmark run need not complete the full physical scenario: it is a controlled update-count test with output disabled. Across different grid sizes the time step scales with $h$ and the simulated physical duration changes; do not label this weak scaling or equal-time comparison.

The implemented runner is console-only by default. It accepts a physical config
through `--scenario` and explicit workload overrides; the default strong-scaling
case remains scenario 04. Each invocation compares serial and parallel on the
same resolved workload and validates both final pressure levels. No CSV or plots
are produced. An explicit `--output` saves optional JSON records. The small
`configs/benchmark_smoke.toml` and `tests/test_execution.py -k benchmark` examples
check the pipeline, including rejection of an intentionally incorrect parallel
result; smoke-test timings are not performance evidence.

For $P$ threads, with median serial runtime $T_s$ and parallel runtime $T_P$:

$$S(P)=T_s/T_P,\qquad \eta(P)=S(P)/P.$$

Also report the parallel backend with one thread, optionally using $T_{P=1}/T_P$ as a separate intra-backend scaling metric. Count throughput as `nx * ny * updates / elapsed_seconds / 1e6` in million visited grid cells per second (includes solid cells; label it accordingly). Validate results before drawing speedup conclusions. Memory traffic and synchronization per time step can limit scaling; a more elaborate obstacle shape does not inherently make this stencil significantly more expensive. No minimum speedup is guaranteed.

## References

- [Numba: Automatic parallelization and explicit parallel loops](https://numba.readthedocs.io/en/stable/user/parallel.html)
- [Numba: Threading layers and thread-count control](https://numba.readthedocs.io/en/stable/user/threading-layer.html)

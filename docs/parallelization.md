# CPU parallelization

## 1. Objective

Compare a compiled serial and a compiled shared-memory parallel implementation of the same explicit finite-difference solver. Measure the speedup of the spatial pressure update within one simulation. No GPU, implicit solver, or MPI implementation is required.

**Implementation status:** the compiled serial kernel is implemented in `src/acoustic_waves/solver.py` and is the reference for correctness. The `prange` backend, serial/parallel comparison, benchmark runner and performance results remain TODO.

## 2. Dependencies and task decomposition

At time $n$, every fluid cell reads only its own previous value, the current field at itself and its face neighbors, and immutable coefficients. Each cell writes a unique location in the next buffer. Thus the spatial stencil has independent writes and may be executed concurrently. Solid cells also receive their zero sentinel. Time levels are dependent and must remain ordered; finish the spatial update before rotating buffers. No worker may overwrite a value read by another worker in the current step.

Use row-wise partitioning of C-contiguous arrays: parallelize `j` (rows), keep `i` as the contiguous inner loop. Numba schedules rows among CPU threads. Avoid nested `prange`, locks, per-cell tasks, Python callbacks or allocations inside the stencil.

## 3. Required backends

| Backend | Implementation | Purpose |
|---|---|---|
| `serial` | `@njit`, outer `range` | Compiled reference and timing baseline |
| `parallel` | `@njit(parallel=True)`, outer `prange` | Shared-memory CPU execution |

Use the same masked face stencil, coefficient precomputation, precision, pulse initialization and buffer rotation for both. A single shared scalar stencil helper may be inlined, or matching kernels may be used with tests against drift. Keep `fastmath=False` for both initially. Do not compare pure Python against parallel JIT as evidence of parallel speedup.

Illustrative kernel structure (pseudocode, not a complete implementation):

```python
@njit(parallel=True)
def update_parallel(prev, curr, nxt, fluid, a, b, d):
    ny, nx = curr.shape
    for j in prange(ny):
        for i in range(nx):
            if not fluid[j, i]:
                nxt[j, i] = 0
                continue
            center = curr[j, i]
            flux = 0.0
            # Add neighbor - center for each in-bounds fluid face.
            # Use explicitly checked indices; never read a solid neighbor.
            nxt[j, i] = a[j, i]*center + b[j, i]*prev[j, i] + d[j, i]*flux
```

The placeholder flux must be implemented as specified in [numerical_method.md](numerical_method.md). The serial kernel uses the same operations with `range`. Each timed step includes the stencil and the buffer rotation.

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

For $P$ threads, with median serial runtime $T_s$ and parallel runtime $T_P$:

$$S(P)=T_s/T_P,\qquad \eta(P)=S(P)/P.$$

Also report the parallel backend with one thread, optionally using $T_{P=1}/T_P$ as a separate intra-backend scaling metric. Count throughput as `nx * ny * updates / elapsed_seconds / 1e6` in million visited grid cells per second (includes solid cells; label it accordingly). Validate results before drawing speedup conclusions. Memory traffic and synchronization per time step can limit scaling; a more elaborate obstacle shape does not inherently make this stencil significantly more expensive. No minimum speedup is guaranteed.

## References

- [Numba: Automatic parallelization and explicit parallel loops](https://numba.readthedocs.io/en/stable/user/parallel.html)
- [Numba: Threading layers and thread-count control](https://numba.readthedocs.io/en/stable/user/threading-layer.html)

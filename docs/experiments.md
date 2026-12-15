# Experiments and verification plan

## 1. Shared setup

All four scenarios start from the same compact initial pressure profile with zero pressure rate. The pulse is centered at (850, 750) m, has radius 80 m and continuous peak pressure 1 Pa. The box measures 2000 by 1500 m. At spacing 2 m the grid has 1000 by 750 cells. A time step of 0.0004 s gives 3000 steps to 1.2 s and 301 snapshots at stride 10. The quadratic sponge is 410 m wide with side-edge damping 180 per second.

Density is 1000 kg/m³ throughout the fluid. The homogeneous speed is 1500 m/s. Layered cases have the same speed above y = 600 m and 2500 m/s below it. The Courant numbers are 0.3 and 0.5, respectively. Scenarios 03 and 04 use the same rigid circle centered at (1350, 750) m, radius 100 m. Its lowest point is at y = 650 m. Comparing cases in pairs isolates the effect of each change.

| Scenario | Configuration                | Purpose                                                     |
| -------- | ---------------------------- | ----------------------------------------------------------- |
| 01       | `01_homogeneous.toml`        | Verify propagation speed, symmetry, dispersion and sponge   |
| 02       | `02_layered.toml`            | Verify transmission/reflection at the material interface    |
| 03       | `03_homogeneous_circle.toml` | Verify rigid boundary implementation and scattering         |
| 04       | `04_layered_circle.toml`     | Final scientific visualization and strong-scaling benchmark |

## Current verification status

- **Done:** strict unknown-key and receiver-cell validation; operator and serial/parallel reference tests; float32/float64 and thread-count comparisons; smooth homogeneous eigenmode convergence; discrete energy identity; near-limit CFL stability; reduced-grid circle symmetry/solid sentinels; signed planar-interface coefficients and positive unit-amplitude rigid-wall reflection.
- **Done:** scenario-01 first left-wall return attenuation is measured with the production grid and `left_far` receiver by `scripts/measure_sponge.py`.
- **Done:** three complete 4/2/1 m sweeps, offline scaling plots and a frame iterator for all four scenarios. Section 7 reports the Ryzen 7 5700U measurements. Section 9 records the historical Ryzen 5 5600H experiment.
- **Done:** production scenario-01 travel-time cross-correlation and scenario-03 trace refinement at $h=4,2,1$ m; see sections 3 and 5.
- **Done:** scenario-02 reflected/transmitted receiver peak timing and h=4/2/1 m refinement; see section 4.
- **Done:** the CLI exports complete run directories and the offline scene renders all four scenarios. See section 6.

The focused unit tests verify solver mechanisms; they do not claim that every planned full-scenario observation has been measured.

## 2. Numerical unit tests (before production runs)

- A constant pressure field has zero masked Laplacian, including beside rigid walls, outer faces and across the layer interface. Check that the sum of `L_h p` over fluid cells is approximately zero and its quadratic form is nonpositive for random fields.
- Test an isolated fluid cell, a planar solid face, a corner and a circle mask. For a planar face, compare the stencil with an explicit equal-pressure ghost cell. Test that solid values never affect adjacent fluid updates, even if the input solid sentinel is changed in a stencil-only test.
- Check the sampled pressure against the analytic profile, including zero outside the support and the symmetry of the pulse. Verify $p^1-p^0=(\Delta t^2/2)c^2 L_hp^0$ and check receiver weights and output indices, including the last time level. Reject invalid CFL, a misaligned interface, overlapping pulse and obstacle, a disk touching the interface or sponge, and receiver interpolation cells inside the solid.
- In a homogeneous, undamped rectangular box without forcing, use the analytic Neumann eigenmode `cos(m*pi*x/Lx) * cos(n*pi*y/Ly) * cos(omega*t)`, where `omega = c*pi*sqrt((m/Lx)**2 + (n/Ly)**2)`. Initialize with the analytic first two time levels for this controlled test. Verify approximate second-order convergence for smooth solutions by halving h and dt together; choose a final time with nonzero reference norm and modes that avoid a roundoff floor.
- In a small source-free undamped test with nontrivial initial data, check conservation of the discrete staggered energy. Repeat with damping and check its nonincrease, within floating-point tolerance. Use float64.
- On a small nontrivial grid, compare serial and parallel results across multiple steps and threads, including both material and mask edges, damping and the Taylor initialization. Suggested comparison: `max(abs(p_parallel - p_serial)) <= tol * max(1 Pa, max(abs(p_serial)))`, with `tol = 1e-11` for float64 or `1e-5` for float32. Also check receiver traces and solid sentinels. These are starting numerical test tolerances, not measured results.

## 3. Scenario 01 — homogeneous medium

Expected observations: concentric circular wavefronts in 2D, constant travel speed, no artificial scattering in the interior, and damping as waves approach the sponge. Pressure need not decay as a 3D spherical wave.

**Travel time:** receivers `left_near` (650,750) and `left_far` (450,750) lie 200 and 400 m from the pulse center. The predicted differential travel time is 200/1500 = 0.13333 s. The reproducible measurement is `uv run --locked python scripts/measure_receiver_studies.py --threads 4`. It samples bilinearly from float64 parallel frames every 0.0008 s and cross-correlates windows centered on the predicted arrivals: 0.07920–0.18747 s at `left_near` and 0.21253–0.32080 s at `left_far`. The measured differential is 0.13333 s, with a 0.000 ms residual at 0.8 ms sample resolution, within the provisional 5 ms tolerance. The absolute peak time depends on pulse width and 2D spreading.

**Symmetry:** the initial pulse, domain in y and sponge are symmetric around y=750. Compare pressure with its vertical reflection over the complete box, using a normalized L2 error when the field is nonzero. The paired receiver traces `circle_lower_side` and `circle_upper_side` should agree within numerical roundoff. Radial symmetry in the physical interior is approximate on a Cartesian grid and before boundary effects arrive.

**Sponge:** run `uv run --locked python scripts/measure_sponge.py` to compare scenario 01 with damping disabled and with the configured sponge, using float64 and bilinear sampling at `left_far`. The first left-wall return is measured over 0.80–0.96 s. With a 200 m sponge, the measured peaks were 0.0510179 Pa undamped and 0.0137370 Pa damped (11.40 dB), below the provisional 20 dB objective. Sweeping the common width while keeping `sigma_max_s_inv = 180` gave 21.71 dB at 410 m; all four scenario configs now use that width. The updated measured damped peak was 0.00418847 Pa (21.71 dB reduction). This meets the tuning target for this window; it is not a claim of a reflectionless boundary. Compare discrete energy from the first half-step onward when reviewing other windows or settings.

## 4. Scenario 02 — two-layer medium

Expected observations: reflected wave in upper medium, transmitted wave moving faster in lower medium, refraction, and possibly critical-angle/head-wave phenomena. No rigid objects are present.

Use scenario 01 as a reference at upper-layer receivers. At `above_pulse` (850,850), subtract the homogeneous trace to isolate the interface-induced contribution before outer-boundary returns. Measured from the pulse center at time zero, the normal reflected path is 400 m, giving 0.26667 s. At `below_interface` (850,450), the center-based transmitted travel time is 150/1500 + 150/2500 = 0.160 s. The first possible continuum signal comes from the nearest edge of the 80 m support, at (400 - 80)/1500 = 0.21333 s for reflection and (150 - 80)/1500 + 150/2500 = 0.10667 s for transmission. The profile tapers to zero at that edge. Off-axis receivers may have refracted paths, so do not use straight-line distance with a single velocity.

**Measured arrivals:** run `uv run --locked python scripts/measure_receiver_studies.py --threads 4`. The script streams float64 frames for scenarios 01 and 02 at h=4, 2 and 1 m, dt=0.0008, 0.0004 and 0.0002 s, and samples their traces at common 0.0008 s intervals through 0.4 s. It picks the largest absolute sample in the reflection window 0.21253–0.32080 s, transmission window 0.10587–0.21413 s, and homogeneous-reference window 0.14587–0.25413 s. At `above_pulse`, the peak of `scenario02 - scenario01` is 0.0211–0.0213 Pa at 0.2568 s for every spacing, 9.87 ms earlier than the 0.26667 s center-path reference. At `below_interface`, the scenario-02 transmitted peak is 0.1157–0.1166 Pa; compare its timing with the scenario-01 homogeneous peak:

| h (m) | Reflected difference peak (s) | Offset from 0.26667 s (ms) | Transmitted peak (s) | Offset from 0.160 s (ms) | Homogeneous below peak (s) |
| ----: | ----------------------------: | -------------------------: | -------------------: | -----------------------: | -------------------------: |
|     4 |                        0.2568 |                      -9.87 |               0.1512 |                     -8.8 |                     0.1912 |
|     2 |                        0.2568 |                      -9.87 |               0.1504 |                     -9.6 |                     0.1904 |
|     1 |                        0.2568 |                      -9.87 |               0.1504 |                     -9.6 |                     0.1904 |

The transmitted-to-homogeneous peak shift is -40.0 ms at each spacing, matching the difference between the two center-path references on these sampled traces. These are peak picks, not continuum onset picks; the support-edge arrival estimates above are earlier. Peak times are quantized at the common 0.8 ms sample interval, so identical h=2 and h=1 picks do not establish sub-millisecond convergence. The separate planar-wave unit test verifies the signed normal-incidence coefficients +0.25 and +1.25 within 5%; do not infer those coefficients from raw 2D receiver peaks.

For a quantitative interface-amplitude check, use a small auxiliary 1D planar-wave test of the same stencil (or a y-dependent field constant along x with reflecting side boundaries and no side damping). Use an incident traveling pulse and extract incident/reflected/transmitted signals before unrelated boundary returns. The expected normal-incidence pressure coefficients are +0.25 and +1.25. Use 5% relative error as an initial target for each coefficient; refine if necessary. Do not equate the raw reflected/direct amplitude ratio of the 2D radial-pulse traces to 0.25 because spreading differs.

## 5. Scenario 03 — homogeneous medium with rigid circle

Expected observations: reflection from the illuminated side, waves bending around both sides, a transient acoustic shadow, and interference behind the circle. A shadow does not imply permanently zero pressure behind the obstacle. Pressure inside the mask is not modeled.

- Confirm that the mask is symmetric about y=750 and that the fluid pressure/paired traces are symmetric under the same reflection (compare at nonzero field norm). The centers of the circle and the initial pulse lie on that axis; the sponge is symmetric too.
- Compare against scenario 01. The difference is the scattered field **only at points that are fluid in both cases**; do not subtract into the solid interior. At `behind_circle` (1650,750), the direct path is obstructed. Compare early amplitudes and delayed/diffracted arrivals with the unobstructed reference; avoid asserting an exact arrival time or permanent silence.
- **Verified:** `tests/test_rigid_circle.py` checks a normally incident 1D planar pulse at a flat zero-flux wall. The signed reflected-to-incident peak ratio is positive and equals +1 within 5% for both serial and parallel updates. This is a plane-wall benchmark, not an exact analytical solution for the circle.
- Run the circle case with h = 4, 2 and 1 m and dt = 0.0008, 0.0004 and 0.0002 s, respectively. Use common physical receiver coordinates, float64 and trace-only output if needed. Compare at the common coarse time samples over 0–0.8 s (or the full 1.2 s if affordable). Report relative L2 trace differences for adjacent resolutions using a nonzero reference norm. The fine-grid result is a numerical reference, not an exact solution. Seek decreasing differences for informative receivers; staircase geometry can yield irregular convergence. Do not impose a global second-order rate at the circle.

**Measured refinement:** `scripts/measure_receiver_studies.py` streamed float64 frames from the parallel backend (4 threads) into bilinear samples; it did not retain wavefield histories. At all four common receiver coordinates it compared 1001 samples from 0 to 0.8 s at 0.0008 s intervals. Relative L2 errors are normalized by the finer trace in each pair:

| Receiver            | h=4 m vs h=2 m | h=2 m vs h=1 m |
| ------------------- | -------------: | -------------: |
| `left_far`          |         3.353% |         0.808% |
| `circle_lower_side` |         5.071% |         0.677% |
| `circle_upper_side` |         5.071% |         0.677% |
| `behind_circle`     |        10.162% |         3.576% |

The paired side receivers agree to floating-point precision, and adjacent-grid differences decrease at each listed receiver. This is evidence for these traces and interval only, not a global convergence order or an exact-solution comparison. The reduced-grid symmetry and solid-sentinel tests are also implemented.

## 6. Scenario 04 - layered medium with one rigid circle

The production export uses the supplied 2 m grid, 0.4 ms step, 3000 intervals,
float32 compute/storage and four Numba threads. Each of the four runs in
`results/<scenario_id>/presentation/` includes 301 signed snapshots and all
3001 samples for each of eight receivers. At `behind_circle` (1650, 750 m),
the largest absolute pressure in the 0.42–0.64 s window occurs at 0.5684 s in
scenario 02 (signed value −0.10085 Pa) and 0.5792 s in scenario 04 (−0.08189 Pa).
These are peaks of the total field in the same window, which includes interference.

The interface lies at 600 m, 150 m below the pulse center. In scenario 04, watch
the returning upper-layer front and the faster transmitted front near 0.20 s.
The nearest disk surface is 400 m from the pulse center. Around 0.3–0.5 s the
field scatters from the illuminated side and wraps around the disk. Compare 02
and 03 at the same physical time to distinguish interface and obstacle effects.
Late fields attenuate in the outer sponge. The fixed ±0.10 Pa display limits
make weak fronts visible. In scenario 04, 0.244% of fluid cell values across
the 301 snapshots exceed the limits. Use the NPY data for quantitative peak amplitudes.

The [reproduction commands](../README.md#export-and-render-the-pressure-movies)
produce one H.264 MP4 per scenario in `media/videos/pressure/1080p30/`.
All four production MP4s were decoded on Windows. Each contained 301 frames at
1920 × 1080 with uniform 30 fps timestamps. Five decoded fields per scenario
were sampled against the exported data, and the geometry, legends and physical
clock were inspected visually. At 30 fps, physical times 0, 0.20, 0.40 and 1.20 s correspond to zero-based
video frames 0, 50, 100 and 300. Playback spans 10.033 s, including the final frame.

## 7. Performance experiments

The representative workload uses scenario 04, float32 arrays, 500 recurrence updates
after Taylor initialization and 1/2/4/8 parallel threads. Within a grid
all repeats start from identical buffers. Each repeat rotates the order of the
backend/thread settings. Both final pressure levels are compared with compiled serial
outside the timer. Each grid defines one strong-scaling comparison. Spacings
4/2/1 m give 500 × 375, 1000 × 750 and 2000 × 1500 cells with time steps of
0.8/0.4/0.2 ms. The same update count therefore covers different physical durations.

To reproduce the primary session in a fresh directory, run from the repository
root in Ubuntu-24.04 on WSL2. The default in `benchmark.toml` is five repeats,
as used in both controls. The primary session overrides only the repeat count.

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/parallel-acoustic-waves"
uv run --locked --extra visualization python benchmarks/benchmark.py --config configs/benchmark.toml --repeats 10 --output results/benchmarks/repro-repeat10
uv run --locked --extra visualization python benchmarks/plot_benchmark.py results/benchmarks/repro-repeat10
```

To redraw existing figures, pass `results/benchmarks/scaling-repeat10` to the
plotting command. The sibling directories `scaling`, `scaling-memory-check` and
`smoke` have the same layout. The plotter reads `environment.json` and the raw
repeats are in `timings.json`. Each run has four figure pairs in `<run>/figures/`.

| Basename (PNG and PDF) | Quantity                                                                                     |
| ---------------------- | -------------------------------------------------------------------------------------------- |
| `runtime`              | Median wall time for the recurrence loop, with minimum and maximum repeat times              |
| `speedup`              | Serial median divided by parallel median on the same grid, with the ideal reference $S(P)=P$ |
| `efficiency`           | $100 S(P)/P$ percent                                                                         |
| `throughput`           | $n_x n_y$ × updates / median seconds / $10^6$, including visits to solid cells               |

Each color identifies a grid. The isolated diamond is compiled serial, and the
first circle at one thread measures the cost of using the parallel kernel with
one worker. Normalized serial baselines coincide at 1× speedup and 100% efficiency.
When the runtime range exceeds one decade the time axis uses a labeled log scale.

### Ryzen 7 5700U measurements (15 December 2026)

All four reports recorded the same Ryzen 7 5700U, eight visible core IDs,
16 logical CPUs in the affinity mask, 3,747,487,744 bytes (3.49 GiB) of guest RAM,
Linux 6.18.58.1-microsoft-standard-WSL2, glibc 2.39, Python 3.12.16, NumPy 2.2.6,
Numba 0.64.0 and the OpenMP threading layer. The host had eight physical cores
and approximately 7.33 GiB of visible RAM. The runs used Ubuntu 24.04 with
the same WSL resource settings. All requested thread counts ran, and the runner
restored the original Numba count of 16. Worker placement was not recorded.
The optional 0.5 m grid and a 16-thread SMT experiment were outside this sweep.

The primary run, `scaling-repeat10`, has ten observations per setting, twice as
many as either control. The 150 primary timings and 75 from each control
give 300 representative measurements. The smoke run adds 15 separate workflow
checks (4 m, 20 updates, five repeats of serial and parallel at 1/2 threads).
All four runs completed. Every expected configuration and repeat had one timing
and one validation record. The maximum absolute difference across both final
pressure levels was zero in every record. Medians, extremes, speedups, efficiencies
and throughputs were independently recomputed from the raw records within each
session. All agreed with the saved summaries.

**Primary run.** Speedup uses the compiled serial median on the same grid.
The range gives the fastest and slowest of the ten repeats.

| Spacing (m) | Backend  | Threads | Median (s) |   Min to max (s) | Speedup | Efficiency (%) | Million visited cells/s |
| ----------: | -------- | ------: | ---------: | ---------------: | ------: | -------------: | ----------------------: |
|           4 | serial   |       1 |     0.2909 | 0.2791 to 0.3470 |   1.000 |          100.0 |                   322.3 |
|           4 | parallel |       1 |     0.3046 | 0.2865 to 0.4592 |   0.955 |           95.5 |                   307.8 |
|           4 | parallel |       2 |     0.1863 | 0.1657 to 0.2586 |   1.561 |           78.1 |                   503.1 |
|           4 | parallel |       4 |     0.1072 | 0.1016 to 0.2593 |   2.713 |           67.8 |                   874.3 |
|           4 | parallel |       8 |     0.1074 | 0.0764 to 0.1625 |   2.709 |           33.9 |                   873.0 |
|           2 | serial   |       1 |     1.1661 | 1.1173 to 1.2407 |   1.000 |          100.0 |                   321.6 |
|           2 | parallel |       1 |     1.1494 | 1.1239 to 1.2722 |   1.015 |          101.5 |                   326.3 |
|           2 | parallel |       2 |     0.8825 | 0.7440 to 0.9657 |   1.321 |           66.1 |                   425.0 |
|           2 | parallel |       4 |     0.7786 | 0.6875 to 0.9722 |   1.498 |           37.4 |                   481.6 |
|           2 | parallel |       8 |     0.8764 | 0.8159 to 1.1188 |   1.331 |           16.6 |                   427.9 |
|           1 | serial   |       1 |     4.8527 | 4.5606 to 5.2998 |   1.000 |          100.0 |                   309.1 |
|           1 | parallel |       1 |     4.9094 | 4.5615 to 5.6224 |   0.988 |           98.8 |                   305.5 |
|           1 | parallel |       2 |     3.2576 | 2.9533 to 4.5337 |   1.490 |           74.5 |                   460.5 |
|           1 | parallel |       4 |     3.5015 | 3.0144 to 4.2439 |   1.386 |           34.6 |                   428.4 |
|           1 | parallel |       8 |     3.9505 | 3.4519 to 4.3644 |   1.228 |           15.4 |                   379.7 |

**Five-repeat controls.** Each row gives the serial median and the four parallel
speedups relative to that median. Keeping the sessions separate exposes changes
in the serial baseline as well as in parallel performance.

| Run                    | Spacing (m) | Serial median (s) | 1 thread | 2 threads | 4 threads | 8 threads |
| ---------------------- | ----------: | ----------------: | -------: | --------: | --------: | --------: |
| `scaling`              |           4 |            0.2950 |    1.014 |     1.761 |     2.351 |     2.720 |
| `scaling`              |           2 |            1.2650 |    0.904 |     1.352 |     1.356 |     1.339 |
| `scaling`              |           1 |            4.4522 |    0.986 |     1.313 |     1.401 |     1.246 |
| `scaling-memory-check` |           4 |            0.2784 |    1.003 |     1.437 |     2.664 |     2.724 |
| `scaling-memory-check` |           2 |            1.2604 |    0.998 |     1.537 |     1.662 |     1.199 |
| `scaling-memory-check` |           1 |            5.6851 |    1.181 |     1.688 |     1.700 |     1.342 |

### Scaling and repeatability

- **4 m.** In the primary session, doubling from four to eight threads changed
  the median by only 0.15% (0.1072 to 0.1074 s). The ranges overlapped, and
  efficiency fell from 67.8% to 33.9%. Eight threads were faster than four in
  both controls. The repeatable result was the eight-thread speedup of 2.71–2.72×.
- **2 m.** Four threads had the lowest median in all three sessions. Its advantage
  over two was only 0.28% in the first control. Going from four to eight raised
  median time by 12.6% in the primary session and by 1.3% and 38.6% in the two controls.
- **1 m.** Two threads had the lowest primary median (3.258 s), followed by four
  (3.502 s) and eight (3.951 s). Both controls favored four over two. Eight was
  slower than both in every session, although it still beat compiled serial.
  The primary two-thread range (2.953–4.534 s) overlaps both other ranges.
  Min–max bars describe observed variability. They do not give confidence intervals.
- **One worker.** The primary parallel median was 4.7% slower than serial at 4 m,
  1.4% faster at 2 m and 1.2% slower at 1 m. Serial and one-thread ranges overlapped
  on all three grids. The largest reversal was at 1 m in the memory check
  (serial 5.685 s, parallel 4.813 s). The one-thread difference thus varies with
  the session. The 101.5% primary efficiency at 2 m reflects the lower median
  of the one-thread parallel backend. The timings include differences between
  the compiled kernels as well as repeat-to-repeat variability.

Across all three sessions, 2/4/8 threads gave sublinear speedups relative to
compiled serial, and the coarsest grid scaled best at eight threads. The three
pressure arrays, three coefficient arrays and Boolean mask occupy 25 bytes per
cell, or about 4.5, 17.9 and 71.5 MiB across the grids. As the grid grows, less of this working set may
be reused from CPU caches, increasing traffic to shared memory. Every recurrence
also incurs parallel dispatch and requires workers to finish before buffers
rotate. CPU frequency under load and scheduling by the guest and Windows host
could contribute to session variability. The runs did not collect cache, bandwidth,
clock, temperature or scheduling counters to distinguish these explanations.

### Memory diagnostics

During the primary run, the operator's `vmstat 1` samples showed 2.06–2.07 GiB
of free guest RAM, zero swap use or activity, and zero I/O wait. Sampled CPU use
was broadly consistent with the requested thread counts. For the five-repeat
memory check, the operator's `/usr/bin/time -v` report gave peak RSS of 512,744 KiB
(500.7 MiB), zero major page faults, 79,093 minor faults and zero swaps. The
whole command used 432.27 s of user CPU time and 1.56 s of system CPU time,
took 149.05 s of wall time and exited with status 0. These external observations
support adequate guest RAM capacity for the measured workload. Available memory
bandwidth, host-side paging, thermal behavior and scheduling remain unmeasured.

The historical 4 m run on the Ryzen 5 5600H is reported separately in section 9.

## 8. Acceptance and deliverables

Required: all four scenario configs, serial and Numba-parallel solvers, boundary, initial pulse, mask and receiver tests, numerical evidence from scenarios 01–03, an animation of scenario 04, reproducible benchmark data and clear instructions. Benchmark plotting runs independently of animation rendering. The numerical tolerance targets above are provisional until experiments are actually run: document any failure, investigate it, and report a justified adjustment rather than silently relaxing thresholds. A visually attractive animation alone is not numerical verification.

## 9. Engine validation and representative timing (2026-12-14)

This measurement extends local HEAD `f86bf64`; the pre-existing README WSL change
was preserved. The baseline suite passed 40 cases in 22.46 s and baseline Ruff
passed. After adding the parallel engine and execution tools, the complete suite
passed 83 cases in 8.22 s on the final rerun and Ruff passed. Suite durations include differing cache
states and are not solver performance comparisons. No dependencies were installed
or synchronized for these checks.

New parallel tests compare one and 75 recurrence steps with compiled serial and
the NumPy reference on asymmetric layered/damped masked grids in both dtypes.
They exercise 1/2/4 threads, fluid corners, flat solid faces, an isolated cell,
large/NaN solid input sentinels, input ownership, recurrence indexing, contiguity,
repeatability and thread validation/restoration after success and exceptions.
They also check reduced-circle backend agreement and the supplied layered-circle
case for float32/float64 agreement. Targets remain scaled maximum errors 1e-11
(float64) and 1e-5 (float32); no tolerance was relaxed.

Existing energy conservation/dissipation, smooth Neumann-mode convergence,
operational-CFL stability, circle symmetry/solid zeros and reduced scenario-01
travel/sponge tests run independently with both kernels (up to four threads for
parallel cases). The original planar interface test used absolute peak magnitudes;
sign-sensitive coefficient and flat-wall checks are now covered by
`tests/test_interface.py` and `tests/test_rigid_circle.py`. At this checkpoint, general receiver/output
indexing was still pending.

The latest run after strict unknown-key and receiver-cell validation passed 135
pytest cases using `python -m pytest`; Ruff also passed. The subsequent standalone
production receiver studies are reported in sections 3–5; the general receiver
history/output interface followed in section 6.

Actual commands used from PowerShell in the prepared environment:

```powershell
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python -m pytest -q'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/ruff check .'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && mkdir -p results/diagnostics && .venv/bin/python scripts/inspect_parallel.py --types > results/diagnostics/parallel.txt'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python scripts/simulate.py --config configs/04_layered_circle.toml --backend parallel --threads 4 --dtype float32 --steps 100'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python scripts/simulate.py --config configs/04_layered_circle.toml --backend serial --dtype float32 --steps 100'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python benchmarks/benchmark.py --config configs/benchmark.toml --h 4'
```

Both simulation CLI calls reported a 1000×750 grid, previous/final levels 100/101,
final time 0.0404 s, finite fields, zero solid values and maximum absolute final
pressure 0.285103291273 Pa. These were final-state checks, with no simulation
output files. Diagnostics for fresh float32/float64 specializations identified the
outer row `prange` as parallel (loop IDs 0/1) with an already optimal parallel
structure. Type inspection confirmed the serial baseline's mixed precision:
float32 differences and `a*curr+b*prev`, float64 flux accumulation and `d*flux`,
then an output cast. Both kernels retain `fastmath=False`.

The representative benchmark used scenario 04 with its 410 m sponge, h=4 m,
dt=0.0008 s, float32 arrays and 500 recurrences after p1 (final level 501,
time 0.4008 s). Each backend/count had five repeats, with measurement order
rotated each repeat. All 25 final previous/current pairs had maximum absolute
difference **0.0** from the compiled serial reference on this machine; fields were
finite and solid zeros exact. This observed equality is not a portable bitwise
guarantee.

Environment: AMD Ryzen 5 5600H, six physical cores / 12 logical processors
(also checked with Windows `Get-CimInstance Win32_Processor`), WSL Ubuntu on
Linux 6.18.58.1-microsoft-standard-WSL2, Python 3.12.16, NumPy 2.2.6, Numba 0.64.0,
OpenMP threading layer (`omp`). WSL exposed 12 affinity CPUs and six core IDs,
7,986,761,728 bytes RAM; Windows reported 16,487,870,464 bytes RAM. Numba maximum
and original count were 12; actual parallel counts were 1/2/4/8 with none skipped,
and the original count was restored. Eight threads are a logical-thread extension
beyond the six physical cores. Affinity was not pinned and this was an ordinary
desktop/WSL session, so timing variation and host scheduling remain relevant.

| Backend  | Threads | Median s |         Min–max s | Speedup vs serial | Efficiency | Million visited cells/s |
| -------- | ------: | -------: | ----------------: | ----------------: | ---------: | ----------------------: |
| Serial   |       1 | 0.517701 | 0.508600–0.594703 |             1.000 |      1.000 |                  181.09 |
| Parallel |       1 | 0.533696 | 0.520327–0.536975 |             0.970 |      0.970 |                  175.66 |
| Parallel |       2 | 0.299293 | 0.284195–0.381371 |             1.730 |      0.865 |                  313.24 |
| Parallel |       4 | 0.235261 | 0.201572–0.255309 |             2.201 |      0.550 |                  398.49 |
| Parallel |       8 | 0.199717 | 0.156304–0.341762 |             2.592 |      0.324 |                  469.41 |

The parallel one-thread median is about 3% slower than serial. Scaling is
sublinear and the eight-thread spread is large. Per-step parallel dispatch and
synchronization, memory traffic and host scheduling are possible limits; this
run does not isolate their individual costs. No counters or bandwidth experiment
was performed, and these results imply no speedup guarantee on another grid or
machine.

The original 5600H raw CSV, environment JSON and diagnostics were local artifacts
of the earlier runner. The retained source for this machine is the rounded
table above. The four historical figure pairs in
`results/benchmarks/historical-5600h-h4/figures/` were drawn from that table.
Section 7 uses the 5700U's own raw JSON and baselines for all three newer sweeps.

The same timed function performs synchronous kernel calls and buffer rotation
for both backends. Setup, JIT, allocation/reset, Taylor initialization, spare-buffer
cleanup, diagnostics, validation and I/O are excluded. Both include normal Python
per-step dispatch. Throughput counts all visited cells, including solids. The
runner supports the configured h=4/2/1 m sweep and optional 0.5 m grid, but only
h=4 m was measured here. Fixed recurrence counts across h are neither weak scaling
nor equal physical duration. Streamed general output, the complete
scenario-04 animation and full-grid sponge reruns were outside this timing experiment. Production
scenario-01/02/03 receiver traces are reported in sections 3–5. The older 21.71 dB
sponge result in section 3 was not rerun.

## 10. Runnable benchmark checks and frame interface

After the user's follow-up, benchmarks became console-only by default. Scenario,
grid spacing, thread counts, update count, repeat count and compute dtype can be
overridden at execution without changing physical configs. An optional explicit
`--output` saves raw JSON timings and environment/validation/summaries. The
standalone plotter consumes these summaries as described in section 7. The numerical kernels
and fair timed region are unchanged from section 9.

`configs/benchmark_smoke.toml` provides a short serial/parallel pipeline example.
Automated checks run each of the four physical scenarios on a reduced grid and
verify paired timing records, numerical agreement, resolved settings, skipped
counts and thread restoration. A deliberately broken parallel update is rejected
and cannot mark a report complete. Another check runs the console-only path and
asserts that it creates no run files. These are functionality tests, not newly
measured speedup results.

`iter_frames` exposes `(step,time_s,pressure)` copies for a teammate's preprocessing
or exporter code. It uses the same initialization, coefficients and kernels, with
initial/final frames included even when the last step misses the requested stride.
All four configs work with the runnable `examples/iterate_frames.py`; that example
checks frames without saving or rendering. Frame tests cover both backends and
dtypes, exact requested time levels, full-duration defaults, independent buffers,
zero solids and thread restoration while paused/closed or after errors. Section 6 uses this interface in the full streamed exporter.

At the engine-integration checkpoint, 123 pytest cases passed in 10.28 s and Ruff
passed using the existing WSL environment without installing or synchronizing
packages. After adding strict config and receiver-cell validation, the latest run
passed 135 cases with Ruff passing. Purpose docstrings are included for the tests.
Reproduce the benchmark checks and try the frame interface from PowerShell:

```powershell
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python -m pytest -q tests/test_execution.py -k benchmark'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python benchmarks/benchmark.py --config configs/benchmark_smoke.toml'
wsl -d Ubuntu --exec bash -lc 'cd /mnt/d/Skoltech/HighPerfPython/Project/parallel-acoustic-waves && .venv/bin/python examples/iterate_frames.py --config configs/04_layered_circle.toml --backend parallel --threads 4 --steps 100 --stride 10'
```

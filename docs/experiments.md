# Experiments and verification plan

## 1. Shared setup

All four scenarios start from the same compact initial pressure profile with zero pressure rate. The pulse is centered at (850, 750) m, has radius 80 m and continuous peak pressure 1 Pa. The box measures 2000 by 1500 m. At spacing 2 m the grid has 1000 by 750 cells. A time step of 0.0004 s gives 3000 steps to 1.2 s and 301 snapshots at stride 10. The quadratic sponge is 410 m wide with side-edge damping 180 per second.

Density is 1000 kg/m³ throughout the fluid. The homogeneous speed is 1500 m/s. Layered cases have the same speed above y = 600 m and 2500 m/s below it. The Courant numbers are 0.3 and 0.5, respectively. Scenarios 03 and 04 use the same rigid circle centered at (1350, 750) m, radius 100 m. Its lowest point is at y = 650 m. Comparing cases in pairs isolates the effect of each change.

| Scenario | Configuration | Purpose |
|---|---|---|
| 01 | `01_homogeneous.toml` | Verify propagation speed, symmetry, dispersion and sponge |
| 02 | `02_layered.toml` | Verify transmission/reflection at the material interface |
| 03 | `03_homogeneous_circle.toml` | Verify rigid boundary implementation and scattering |
| 04 | `04_layered_circle.toml` | Final scientific visualization and strong-scaling benchmark |

## Current verification status

- **Done:** operator and serial-kernel reference tests; float32/float64 comparison; smooth homogeneous eigenmode convergence; discrete energy identity; near-limit CFL stability; reduced-grid circle symmetry/solid sentinels; planar interface reflection/transmission coefficients.
- **Done:** scenario-01 first left-wall return attenuation is measured with the production grid and `left_far` receiver by `scripts/measure_sponge.py`.
- **TODO:** production receiver travel-time comparisons, scenario-03 trace refinement at $h=4,2,1$ m, output integration, parallel correctness/performance, and scenario-04 animation. Receiver-trace integration is the prerequisite for the receiver-based studies.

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

**Travel time:** receivers `left_near` (650,750) and `left_far` (450,750) lie 200 and 400 m from the pulse center. The predicted differential travel time is 200/1500 = 0.13333 s. Estimate the lag using cross-correlation of the first-arrival windows (not the whole reflected trace). A provisional tolerance is 5 ms; document the window and method, and report measured error. The absolute peak time depends on the pulse width and 2D spreading.

**Symmetry:** the initial pulse, domain in y and sponge are symmetric around y=750. Compare pressure with its vertical reflection over the complete box, using a normalized L2 error when the field is nonzero. The paired receiver traces `circle_lower_side` and `circle_upper_side` should agree within numerical roundoff. Radial symmetry in the physical interior is approximate on a Cartesian grid and before boundary effects arrive.

**Sponge:** run `uv run --locked python scripts/measure_sponge.py` to compare scenario 01 with damping disabled and with the configured sponge, using float64 and bilinear sampling at `left_far`. The first left-wall return is measured over 0.80–0.96 s. With a 200 m sponge, the measured peaks were 0.0510179 Pa undamped and 0.0137370 Pa damped (11.40 dB), below the provisional 20 dB objective. Sweeping the common width while keeping `sigma_max_s_inv = 180` gave 21.71 dB at 410 m; all four scenario configs now use that width. The updated measured damped peak was 0.00418847 Pa (21.71 dB reduction). This meets the tuning target for this window; it is not a claim of a reflectionless boundary. Compare discrete energy from the first half-step onward when reviewing other windows or settings.

## 4. Scenario 02 — two-layer medium

Expected observations: reflected wave in upper medium, transmitted wave moving faster in lower medium, refraction, and possibly critical-angle/head-wave phenomena. No rigid objects are present.

Use scenario 01 as a reference at upper-layer receivers. At `above_pulse` (850,850), subtract the homogeneous trace to isolate the interface-induced contribution before outer-boundary returns. Measured from the pulse center at time zero, the normal reflected path is 400 m, giving 0.26667 s. At `below_interface` (850,450), the center-based transmitted travel time is 150/1500 + 150/2500 = 0.160 s. The first possible continuum signal comes from the nearest edge of the 80 m support, at (400 - 80)/1500 = 0.21333 s for reflection and (150 - 80)/1500 + 150/2500 = 0.10667 s for transmission. The profile tapers to zero at that edge. Report which peak or onset is picked, its offset from the appropriate reference, and its change under refinement. Off-axis receivers may have refracted paths, so do not use straight-line distance with a single velocity. The separate planar-wave unit test currently verifies the normal-incidence amplitude coefficients within 5%; production radial-pulse receiver timing remains TODO.

For a quantitative interface-amplitude check, use a small auxiliary 1D planar-wave test of the same stencil (or a y-dependent field constant along x with reflecting side boundaries and no side damping). Use an incident traveling pulse and extract incident/reflected/transmitted signals before unrelated boundary returns. The expected normal-incidence pressure coefficients are +0.25 and +1.25. Use 5% relative error as an initial target for each coefficient; refine if necessary. Do not equate the raw reflected/direct amplitude ratio of the 2D radial-pulse traces to 0.25 because spreading differs.

## 5. Scenario 03 — homogeneous medium with rigid circle

Expected observations: reflection from the illuminated side, waves bending around both sides, a transient acoustic shadow, and interference behind the circle. A shadow does not imply permanently zero pressure behind the obstacle. Pressure inside the mask is not modeled.

- Confirm that the mask is symmetric about y=750 and that the fluid pressure/paired traces are symmetric under the same reflection (compare at nonzero field norm). The centers of the circle and the initial pulse lie on that axis; the sponge is symmetric too.
- Compare against scenario 01. The difference is the scattered field **only at points that are fluid in both cases**; do not subtract into the solid interior. At `behind_circle` (1650,750), the direct path is obstructed. Compare early amplitudes and delayed/diffracted arrivals with the unobstructed reference; avoid asserting an exact arrival time or permanent silence.
- Verify +1 pressure reflection in an auxiliary flat rigid-wall test with normal incidence and time-separated pulses, using the same zero-flux face rule. This is an exact plane-wall benchmark, not an exact analytical solution for the circle.
- Run the circle case with h = 4, 2 and 1 m and dt = 0.0008, 0.0004 and 0.0002 s, respectively. Use common physical receiver coordinates, float64 and trace-only output if needed. Compare at the common coarse time samples over 0–0.8 s (or the full 1.2 s if affordable). Report relative L2 trace differences for adjacent resolutions using a nonzero reference norm. The fine-grid result is a numerical reference, not an exact solution. Seek decreasing differences for informative receivers; staircase geometry can yield irregular convergence. Do not impose a global second-order rate at the circle.

The reduced-grid symmetry and solid-sentinel test is implemented. The multi-resolution receiver-trace comparison is still TODO and depends on receiver-history support.

## 6. Scenario 04 - layered medium with one rigid circle

Run the layered case with the same circle as in scenario 03. The pulse center is 150 m above the interface and 400 m from the nearest point of the circle. Show the early reflected and transmitted fronts, then scattering around the circle. Compare `behind_circle` with scenario 02 at the same receiver to isolate the obstacle's effect in the layered medium. Display signed pressure on a common fixed scale, with the circle mask, layer interface, initial pulse center and physical time.

If time permits, show short side-by-side clips of scenarios 01–04 using the same physical timeline and color scale. A useful final presentation also includes one validation figure per test mechanism and performance plots.

## 7. Performance experiments

Use `configs/benchmark.toml` as described in [parallelization.md](parallelization.md). For each grid spacing run the serial backend once per repeat and the parallel backend for all permitted thread counts. Use a fixed number of recurrence updates per timing sample and output disabled. Compare at identical grid/step/dtype within each strong-scaling curve. The common geometry is scenario 04; only grid spacing and proportional dt are overridden, and timing duration follows the benchmark update count. Do not use the configured visualization duration for these runs. The first Taylor step is excluded; recurrence step count is the configured count. Compare backend outputs outside the timer for a representative grid and thread sweep.

Plot median elapsed time, speedup, efficiency and visited-cell throughput against thread count, with one curve per grid size. Discuss memory bandwidth, synchronization, per-step overhead and the working-set size. The largest grid is optional and may be omitted on constrained hardware; report any omissions. Do not promise linear speedup. Report negative results if present.

## 8. Acceptance and deliverables

Required: all four scenario configs, serial and Numba-parallel solvers, boundary, initial pulse, mask and receiver tests, numerical evidence from scenarios 01–03, an animation of scenario 04, benchmark CSV and plots, and clear instructions to reproduce results. The numerical tolerance targets above are provisional until experiments are actually run: document any failure, investigate it, and report a justified adjustment rather than silently relaxing thresholds. A visually attractive animation alone is not numerical verification.

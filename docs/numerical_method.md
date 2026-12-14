# Numerical method

## 1. Grid and discrete geometry

Use a uniform cell-centered Cartesian grid with a single spacing $h$ in both directions, $N_x=L_x/h$, $N_y=L_y/h$. Both counts must be integers. Cell centers are $x_i=(i+1/2)h$, $y_j=(j+1/2)h$ for zero-based indices $i,j$. All arrays are C-contiguous with shape `(ny, nx)`; index `[j, i]` corresponds to $(x_i,y_j)$.

Create a boolean `fluid_mask` (true in acoustic fluid). A cell is solid if its center satisfies $(x_i-x_c)^2+(y_j-y_c)^2\le R^2$ in a scenario with a disk. Sample sound speed and sponge at fluid cell centers. Align the horizontal layer interface with a grid face: require $y_I/h$ to be an integer. The solid mask overrides the layer map, but no physical sound speed is defined inside solids. Set the stored speed there to zero; never divide by that value or include it in the CFL calculation.

## 2. Conservative masked five-point stencil

Let $q=(j,i)$ be a fluid cell, and $\mathcal N_f(q)$ its in-bounds, face-adjacent fluid neighbors. Define

$$
(L_hp)_q=\frac{1}{h^2}\sum_{r\in\mathcal N_f(q)}(p_r-p_q).
$$

For an ordinary interior cell this is the five-point Laplacian. For a face adjoining a solid or the exterior, omit that face contribution (equivalently, use a face ghost value equal to the current cell value). This is a zero-normal-flux condition at the face, not an instruction to read zero pressure in solid cells. Fluid-fluid faces across the layer interface use the same stencil: density is constant, so no speed averaging is required in the spatial operator. The local $c_q^2$ multiplies the result. The operator is symmetric and negative semidefinite on fluid cells, as each face flux appears with opposite signs in its two adjacent cells.

Curved obstacles are staircased. The smooth-region stencil is second-order accurate in space; do not claim global second-order convergence near curved masks or discontinuous coefficients. Geometry refinement is part of verification. Do not use cut cells, immersed interfaces or post-step copying of arbitrary solid cells in the baseline.

## 3. Explicit time discretization

Let $t_n=n\Delta t$. Center both time derivatives at $t_n$:

$$p_{tt}\approx\frac{p^{n+1}-2p^n+p^{n-1}}{\Delta t^2},\qquad p_t\approx\frac{p^{n+1}-p^{n-1}}{2\Delta t}.$$

For a fluid cell the resulting explicit update is

$$\boxed{p_q^{n+1}=\frac{2p_q^n-(1-\sigma_q\Delta t)p_q^{n-1}+\Delta t^2 c_q^2(L_hp^n)_q}{1+\sigma_q\Delta t}.}$$

No linear system is solved. Solid cells are assigned exactly zero in all output arrays solely as a storage convention. Compute the right-hand side from immutable previous/current buffers; never update the current field in place.

Sample the compact pressure profile from [mathematical_model.md](mathematical_model.md) at each fluid cell center to obtain $p^0$. Use the configured amplitude directly. A grid whose centers miss the pulse center can have a sampled peak slightly below $P_0$.

Since $p_t(0)=0$, the initial acceleration is $c_q^2(L_hp^0)_q$. Use the same masked operator as in the recurrence to initialize

$$p_q^1=p_q^0+\tfrac12\Delta t^2 c_q^2(L_hp^0)_q.$$

Store both initial levels according to the output schedule, then apply the recurrence for $n=1,\ldots,N_t-1$, with $N_t=T/\Delta t$ integral within floating-point tolerance. Receiver sampling includes both endpoints. Frame 0 contains the initial pulse.

For the actual update, optionally precompute the three scalar coefficient fields

$$a_q=\frac{2}{1+\sigma_q\Delta t},\quad b_q=-\frac{1-\sigma_q\Delta t}{1+\sigma_q\Delta t},\quad d_q=\frac{\Delta t^2c_q^2}{h^2(1+\sigma_q\Delta t)}.$$

Both backends evaluate $a_qp_q^n+b_qp_q^{n-1}+d_q\sum_r(p_r^n-p_q^n)$ and rotate the buffers after the spatial update completes.

## 4. Stability and resolution

For the uniform square grid the sufficient undamped CFL bound is

$$\nu=\frac{c_{\max}\Delta t}{h}<\frac{1}{\sqrt2}.$$

This follows from the symmetric masked graph Laplacian and positive fluid mass $c^{-2}$: missing faces do not increase the maximum degree, and the generalized stiffness eigenvalue is bounded by $8c_{\max}^2/h^2$. The centered nonnegative damping term does not add a stricter stability bound for this scheme (see the energy identity below). Enforce a conservative operational limit $\nu\le0.65$ in the baseline, even for verification runs. Reject invalid input; do not silently clamp the step. The supplied configurations have worst-case $\nu=0.5$ and homogeneous $\nu=0.3$.

Check spatial resolution separately. The pulse radius spans $a/h=40$ cells at $h=2$ m and 20 cells at $h=4$ m. The circle radius spans 50 and 25 cells, respectively. Keep both physical radii fixed and compare receiver traces as $h$ and $\Delta t$ decrease together to assess dispersion and the staircase approximation.

## 5. Discrete energy diagnostic

Define on fluid cells the mass matrix $M=\operatorname{diag}(c^{-2})$, the damping matrix $D=2M\operatorname{diag}(\sigma)$, and stiffness $K=-L_h$. With the inner product $\langle a,b\rangle_h=h^2\sum_q a_qb_q$, define the staggered energy

$$E^{n+1/2}=\tfrac12\left\langle\frac{p^{n+1}-p^n}{\Delta t}, M\frac{p^{n+1}-p^n}{\Delta t}\right\rangle_h+\tfrac12\langle p^{n+1},Kp^n\rangle_h.$$

For $v_c=(p^{n+1}-p^{n-1})/(2\Delta t)$ the exact-arithmetic identity is

$$E^{n+1/2}-E^{n-1/2}=-\Delta t\,\langle v_c,Dv_c\rangle_h.$$

The energy is nonnegative under a strict CFL bound and is conserved for unforced undamped steps. Evaluate the stiffness term using each unordered fluid-fluid face once, or the matrix-free stencil. Compute diagnostics in float64; tolerate roundoff. This identity also checks the rigid mask and sponge implementation. The diagnostic need not run during performance measurements.

## 6. Receivers and execution contract

Implementation status (2026-12-14): the model, coefficients, masked reference
operator, Taylor initialization, serial/parallel stepping and energy diagnostics
are implemented. Both runners return the previous/current levels after a requested
number of recurrences. The minimal CLI reports final states. `iter_frames` yields
owned pressure copies at the requested stride, including the initial/final levels,
with physical time and unchanged signed fields for preprocessing. It works with
either backend and any valid physical config. The receiver and streamed output
steps below remain the integration contract for later work;
`measure_sponge.py` has only an experiment-specific sampler.

Sample receivers by bilinear interpolation from the surrounding cell centers. Reject receiver coordinates outside the interpolation region or with any solid contributing cell (zero-weight corners need not contribute). Use fixed physical coordinates on all grids. Store one sample per receiver per time level in a visualization/verification run; benchmark runs omit receiver sampling.

1. Validate configuration and build grid, mask, speed, sponge and receiver interpolation weights.
2. Allocate three distinct pressure buffers, initialize the first two levels from the pulse, and precompute fixed coefficients.
3. Record requested initial states; run the explicit time loop, rotating the three buffers after each step.
4. Write snapshots on the configured stride (always include the final state), receiver traces and metadata only for output-enabled runs.
5. Reject nonfinite fields in verification runs. Exclude diagnostic scans, I/O and rendering from the core timing loop.

Complexity is $O(N_xN_y)$ per update and $O(N_xN_y)$ live solver memory, excluding saved histories. See [parallelization.md](parallelization.md) and [data_format.md](data_format.md).

### Implementation status

The grid, masked NumPy reference operator, coefficient builder, Taylor
initialization, compiled serial/parallel recurrences, buffer rotation and float64
staggered-energy diagnostics are implemented and covered by tests. Both runners
return the final two pressure levels, and `iter_frames` exposes independent
pressure snapshots for preprocessing. General receiver interpolation and
time-history/snapshot file writing remain to be integrated.

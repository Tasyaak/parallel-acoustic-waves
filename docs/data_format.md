# Configuration and output data contract

Both simulation backends support the complete result directory below through
`scripts/simulate.py --output NEW_DIRECTORY`. Without that flag the CLI reports
final states. Manim reads completed exports. [Export and render commands](../README.md#export-and-render-the-pressure-movies)

## 1. Configuration schema (TOML)

The target contract is for each of the four `configs/0*.toml` files to be a complete, standalone scenario. Use Python's standard-library `tomllib` to load it in binary mode. Reject unknown fields, missing required fields and invalid values rather than silently guessing. The physical scenario schema is version `2`. Coordinates and physical quantities use SI units.

| Section/key                                                        | Type            | Meaning                                                                          |
| ------------------------------------------------------------------ | --------------- | -------------------------------------------------------------------------------- |
| `schema_version`                                                   | int             | Must be 2                                                                        |
| `scenario_id`                                                      | str             | Stable scenario identifier                                                       |
| `grid.lx_m`, `grid.ly_m`, `grid.h_m`                               | positive number | Box dimensions and square cell spacing                                           |
| `time.dt_s`, `time.duration_s`                                     | positive number | Step and requested final time                                                    |
| `medium.density_kg_m3`                                             | positive number | Constant density (for interpretation; cancels from PDE)                          |
| `medium.kind`                                                      | str             | `homogeneous` or `layered`                                                       |
| `medium.c_m_s`                                                     | positive number | Required only for homogeneous medium                                             |
| `medium.interface_y_m`, `medium.c_lower_m_s`, `medium.c_upper_m_s` | numbers         | Required only for layered medium                                                 |
| `initial_pulse.x_m`, `initial_pulse.y_m`                           | numbers         | Center of the initial pressure profile                                           |
| `initial_pulse.radius_m`                                           | positive number | Outer support radius of the compact cosine-to-the-fourth profile                 |
| `initial_pulse.amplitude_pa`                                       | positive number | Peak continuous pressure in Pa at the center                                     |
| `boundary.sponge_width_m`, `boundary.sigma_max_s_inv`              | numbers         | Sponge thickness and side-edge damping (nonnegative damping, positive thickness) |
| `obstacles`                                                        | array of tables | Empty or one rigid disk                                                          |
| `obstacles[].id`                                                   | str             | Obstacle identifier                                                              |
| `obstacles[].center_m`                                             | pair of numbers | Disk center                                                                      |
| `obstacles[].radius_m`                                             | positive number | Disk radius                                                                      |
| `receivers`                                                        | array of tables | Fixed receiver positions                                                         |
| `receivers[].id`, `receivers[].position_m`                         | str, pair       | Unique name and position                                                         |
| `output.snapshot_stride`                                           | positive int    | Save every this many time steps and always final state                           |
| `output.dtype`                                                     | str             | Snapshot storage type, `float32` or `float64`                                    |

Empty obstacles use `obstacles = []` at top level (before tables). Nonempty obstacles use `[[obstacles]]`. All other fields are mandatory for their applicable case. The two medium variants are mutually exclusive. Solver backend, compute dtype and thread count are execution arguments, not physical scenario parameters. Default compute dtype is float32; use float64 explicitly for verification/reference runs. Snapshot storage precision is independent of compute precision.

Validate finite inputs, positive dimensions, integral grid and time-step counts, the operational CFL limit and an internal grid-aligned interface for layered media. Material speeds and density must be positive. The sponge width must be positive and smaller than half of each box dimension. Both the pulse support and any rigid disk must fit strictly inside the sponge-free rectangle. For a disk of radius $b$ centered at $(u,v)$ this requires $b+w<u<L_x-w-b$ and $b+w<v<L_y-w-b$. In a layered scene require $v-b>y_I$ for both the obstacle and the pulse. If a rigid circle is present, its center must be farther from the pulse center than the sum of their radii. Check receiver IDs for uniqueness and all contributing interpolation cells for fluid occupancy. All supplied receivers lie outside the sponge. `sigma_max_s_inv = 0` disables damping for controlled verification while leaving the geometric sponge region defined.

`configs/benchmark.toml` is a separate benchmark specification, not a physical scenario. Its independent schema version is `1`. It refers to the scenario file by a path relative to itself and lists grid spacing, step scaling, update count, compute dtype, repeats and thread counts. See [parallelization.md](parallelization.md) and [experiments.md](experiments.md). It must not be passed directly to the simulation configuration parser.

## 2. Result directory

For output-enabled runs, create a new directory under `results/<scenario_id>/<run_id>/` (or an explicitly provided output path). Do not silently overwrite an existing run. Store:

| File              | Shape / type                 | Contents                                                       |
| ----------------- | ---------------------------- | -------------------------------------------------------------- |
| `metadata.json`   | JSON object                  | Full resolved run metadata and input configuration             |
| `wavefield.npy`   | `(nf, ny, nx)`; output dtype | Pressure in Pa at stored time levels                           |
| `frame_steps.npy` | `(nf,)`; int64               | Strictly increasing stored step indices, including 0 and final |
| `times.npy`       | `(nf,)`; float64             | `frame_steps * dt_s`, seconds                                  |
| `velocity.npy`    | `(ny, nx)`; float32          | Sound speed in m/s; zero sentinel inside solids                |
| `fluid_mask.npy`  | `(ny, nx)`; bool             | True for fluid, false for solid                                |
| `receivers.npy`   | `(nt + 1, nr)`; float64      | Pressure traces, one column per configured receiver            |

Receiver time is implicit: `np.arange(nt + 1, dtype=np.float64) * dt_s`. If no receivers are configured, the shape is `(nt + 1, 0)`. All NPY arrays use C-order. Pressure inside solids is zero solely as a storage convention; plots and norms must mask it out. Velocity values inside solids have no physical meaning. No pickled objects. Store full box including the sponge; crop or shade it only in visualization. Never store the whole simulation history in RAM.

The metadata fields (required for completed output-enabled runs):

```json
{
  "schema_version": 2,
  "scenario_id": "04_layered_circle",
  "run_id": "example",
  "config": {},
  "backend": "parallel",
  "compute_dtype": "float32",
  "output_dtype": "float32",
  "threads": 4,
  "nx": 1000,
  "ny": 750,
  "nt": 3000,
  "nf": 301,
  "nr": 8,
  "axis_order": "time,y,x",
  "grid_location": "cell_centered",
  "y_direction": "up",
  "pressure_unit": "Pa",
  "receiver_ids": [],
  "snapshot_stride": 10,
  "cfl": 0.5,
  "software_versions": {},
  "status": "complete"
}
```

The empty objects/array above are placeholders: `config` must contain the full resolved TOML object, `receiver_ids` the configured IDs in column order, and `software_versions` at least Python, NumPy and Numba versions. `threads` is 1 for serial and the actual Numba count for parallel. Set metadata `status` to `complete` only after all files are successfully written and closed; a reader must reject incomplete runs or inconsistent array shapes. Optionally include Git revision if available.

Use `numpy.lib.format.open_memmap` to allocate and write snapshots incrementally. `np.load(path, mmap_mode="r", allow_pickle=False)` lets the renderer load one frame at a time. For the supplied scenarios, `(301,750,1000)` float32 pressure takes 903,000,000 bytes (about 861 MiB), before smaller auxiliary files. Four runs therefore require about 3.4 GiB just for wavefields. Use fewer snapshots or trace-only verification at finer grids if storage is limited; trace-only mode is a separate verification path and does not claim to produce the complete animation contract. Benchmark runs write no snapshots, receiver traces or per-step diagnostics.

`nt` is the actual final time index. With a CLI override `--steps k`, it is
`k + 1`; the embedded scenario retains its original requested duration. The exporter
samples the independent compute-precision field at every time level with precomputed
bilinear weights. It writes float64 receiver values and casts the selected snapshots
to `output.dtype`. A failed or interrupted export cannot publish a complete run.
Use a fresh run directory for a retry.

## 3. Manim rendering contract

Manim must consume completed result files; it must never call the time-stepping solver during rendering. Use the stored times for the animation clock. The scene displays exactly one snapshot per output video frame in stored order. For a final off-stride step, the clock advances by the actual shorter interval. At 30 fps, 301 saved frames correspond to about 10 seconds of video (the physical duration is 1.2 s). Use one image for the full raster, not one Manim object per cell.

- Convert signed pressure to an RGB/RGBA raster using a diverging colormap with a neutral zero. All four clips use the same explicit display limits of ±0.10 Pa (10% of the supplied pulse amplitude). Values beyond the limits saturate at the end colors, as indicated by the inequalities on the bar. The NPY values retain their original amplitudes.
- Array row 0 is the bottom physical row, whereas the first raster row is the top. Flip the raster vertically exactly once (e.g. `np.flipud`), and place overlays with the same physical coordinate transform.
- Draw obstacles from the actual discrete mask (dark neutral fill) and optionally overlay the analytic circle outline as a separate line. Never interpolate wavefield colors through the solid mask. Use the mask, not the pressure value, to distinguish a solid from zero-pressure fluid.
- Overlay the material interface, initial pulse center, receiver markers if useful, elapsed physical time, and a subtle indication of the sponge. Use the physical aspect ratio `lx_m / ly_m`; do not stretch the domain.
- Display signed pressure, not absolute pressure, by default so phase and interference remain visible. Optional envelope plots must be labeled separately.
- Implement a Manim `Scene` using `ImageMobject` with frame images from NumPy. A deterministic frame-index-to-time mapping is preferred to accumulating floating-point increments. Reuse image objects where supported, or replace one raster at a time; avoid storing all RGB frames in memory.

## 4. Performance results

The benchmark prints results to the console by default and creates no files.
With an explicit `--output NEW_DIRECTORY`, `timings.json` contains an array of
records with the following fields (one record per measured repeat):

`scenario_id,nx,ny,h_m,dt_s,updates,dtype,backend,threads,repeat,elapsed_s`

Adjacent `environment.json` stores the scenario configuration, resolved workload,
machine/software facts, validation errors and summaries (median/spread, speedup,
efficiency and visited-cell throughput). Raw repeats remain available separately
from summaries. The serial thread count is 1. Existing output directories are
refused and partial failures retain `status="incomplete"`. No snapshots or CSV
files are written. The CSV referenced by the earlier experiment record is a
historical artifact from the previous runner.

## References

- [NumPy open_memmap](https://numpy.org/doc/stable/reference/generated/numpy.lib.format.open_memmap.html)
- [NumPy load](https://numpy.org/doc/stable/reference/generated/numpy.load.html)
- [Manim ImageMobject](https://docs.manim.community/en/stable/reference/manim.mobject.types.image_mobject.ImageMobject.html)

import argparse
from pathlib import Path

import numpy as np
from numba import get_num_threads

from acoustic_waves.config import load_config
from acoustic_waves.export import export_result
from acoustic_waves.model import build_model
from acoustic_waves.solver import run_parallel, run_serial


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run a simulation and optionally stream results to a new directory."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=("serial", "parallel"), default="parallel")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--threads", type=int)
    parser.add_argument(
        "--steps", type=int, help="recurrences after p1; default: scenario intervals - 1"
    )
    parser.add_argument("--output", type=Path, help="new directory for NPY and JSON results")
    args = parser.parse_args(argv)
    if args.backend == "serial" and args.threads is not None:
        parser.error("--threads is only supported by the parallel backend")
    if args.steps is not None and args.steps < 0:
        parser.error("--steps must be nonnegative")

    try:
        if args.output is not None:
            export_result(args.config, args.output, args.backend, args.dtype, args.threads, args.steps)
            print(f"Completed result directory: {args.output}")
            return
        model = build_model(load_config(args.config))
        steps = model.n_steps - 1 if args.steps is None else args.steps
        if args.backend == "parallel":
            effective_threads = get_num_threads() if args.threads is None else args.threads
            prev, curr = run_parallel(model, steps, args.dtype, threads=args.threads)
        else:
            effective_threads = 1
            prev, curr = run_serial(model, steps, args.dtype)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    finite = bool(np.isfinite(prev).all() and np.isfinite(curr).all())
    solid_zero = bool(np.all(prev[~model.fluid_mask] == 0) and np.all(curr[~model.fluid_mask] == 0))
    print(f"backend={args.backend} dtype={args.dtype} threads={effective_threads}")
    print(f"grid_nx_ny={model.grid.nx}x{model.grid.ny} recurrence_steps={steps}")
    print(
        f"previous_step={steps} final_step={steps + 1} final_time_s={(steps + 1) * model.dt:.12g}"
    )
    print("counting: p0/p1 initialized before recurrence updates")
    print(
        f"finite={finite} solid_zero={solid_zero} max_abs_pressure_pa={np.max(np.abs(curr)):.12g}"
    )
    if not finite or not solid_zero:
        raise SystemExit("final-state validation failed")


if __name__ == "__main__":
    main()

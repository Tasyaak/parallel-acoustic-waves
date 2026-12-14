import argparse
from pathlib import Path

import numpy as np

from acoustic_waves import iter_frames
from acoustic_waves.config import load_config
from acoustic_waves.model import build_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Check scenario frames without rendering or saving."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--backend", choices=("serial", "parallel"), default="parallel")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--steps", type=int, help="recurrences after p1; default: full scenario")
    parser.add_argument("--stride", type=int, help="default: scenario snapshot_stride")
    args = parser.parse_args(argv)
    try:
        model = build_model(load_config(args.config))
        frames = iter_frames(
            model,
            args.steps,
            args.dtype,
            args.backend,
            args.threads,
            args.stride,
        )
        count = 0
        for step, time_s, pressure in frames:
            if not np.isfinite(pressure).all() or np.any(pressure[~model.fluid_mask] != 0):
                raise RuntimeError(f"invalid pressure at step {step}")
            count += 1
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"scenario={model.config.scenario_id} backend={args.backend} dtype={args.dtype}")
    print(f"frames={count} shape={pressure.shape} final_step={step} final_time_s={time_s:.12g}")
    print("finite=True solid_zero=True; frames are signed pressure arrays in [y,x] order")


if __name__ == "__main__":
    main()

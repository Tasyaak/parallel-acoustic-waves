"""Measure scenario-01 first-return attenuation with and without the sponge."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from acoustic_waves.config import load_config
from acoustic_waves.model import build_model
from acoustic_waves.solver import create_serial_state, serial_update

RETURN_WINDOW = (0.80, 0.96)
TARGET_ATTENUATION_DB = 20.0


def _sample_bilinear(field: np.ndarray, x: float, y: float, h: float) -> float:
    xi = x / h - 0.5
    yi = y / h - 0.5
    i0, j0 = int(np.floor(xi)), int(np.floor(yi))
    fx, fy = xi - i0, yi - j0
    return float(
        (1.0 - fx) * (1.0 - fy) * field[j0, i0]
        + fx * (1.0 - fy) * field[j0, i0 + 1]
        + (1.0 - fx) * fy * field[j0 + 1, i0]
        + fx * fy * field[j0 + 1, i0 + 1]
    )


def _receiver_trace(config, receiver_id: str, sigma_max: float) -> tuple[np.ndarray, float]:
    sponge = replace(config.sponge, sigma_max=sigma_max)
    model = build_model(replace(config, sponge=sponge))
    receiver = next(rc for rc in config.receivers if rc.id == receiver_id)
    state, coef = create_serial_state(model, dtype=np.float64)
    prev, curr, nxt = state.prev, state.curr, state.next

    trace = np.empty(model.n_steps + 1, dtype=np.float64)
    trace[0] = _sample_bilinear(model.p0, receiver.x, receiver.y, model.grid.h)
    trace[1] = _sample_bilinear(curr, receiver.x, receiver.y, model.grid.h)
    for step in range(1, model.n_steps):
        serial_update(
            prev,
            curr,
            nxt,
            model.fluid_mask,
            coef.a,
            coef.b,
            coef.d,
        )
        prev, curr, nxt = curr, nxt, prev
        trace[step + 1] = _sample_bilinear(curr, receiver.x, receiver.y, model.grid.h)

    return trace, model.dt


def main() -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "01_homogeneous.toml"
    config = load_config(config_path)
    undamped, dt = _receiver_trace(config, "left_far", sigma_max=0.0)
    damped, _ = _receiver_trace(
        config,
        "left_far",
        sigma_max=config.sponge.sigma_max,
    )

    times = np.arange(len(undamped), dtype=np.float64) * dt
    in_window = (times >= RETURN_WINDOW[0]) & (times <= RETURN_WINDOW[1])
    undamped_peak = float(np.max(np.abs(undamped[in_window])))
    damped_peak = float(np.max(np.abs(damped[in_window])))
    if undamped_peak <= 0.0 or damped_peak <= 0.0:
        raise RuntimeError("first-return window must contain nonzero pressure in both runs")

    attenuation_db = 20.0 * np.log10(undamped_peak / damped_peak)
    print(f"receiver=left_far, window_s={RETURN_WINDOW[0]:.2f}..{RETURN_WINDOW[1]:.2f}")
    print(f"undamped_peak_pa={undamped_peak:.12g}")
    print(f"damped_peak_pa={damped_peak:.12g}")
    print(f"attenuation_db={attenuation_db:.6f}")
    if attenuation_db < TARGET_ATTENUATION_DB:
        raise SystemExit(
            f"attenuation {attenuation_db:.2f} dB is below the "
            f"{TARGET_ATTENUATION_DB:.1f} dB target"
        )


if __name__ == "__main__":
    main()

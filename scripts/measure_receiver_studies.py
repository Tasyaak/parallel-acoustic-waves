"""Measure scenario-01/02/03 receiver-trace studies."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np

from acoustic_waves.config import ReceiverConfig, load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import Model, build_model
from acoustic_waves.solver import iter_frames

ROOT = Path(__file__).resolve().parents[1]
SCENARIO01 = ROOT / "configs" / "01_homogeneous.toml"
SCENARIO02 = ROOT / "configs" / "02_layered.toml"
SCENARIO03 = ROOT / "configs" / "03_homogeneous_circle.toml"
COMMON_TIME_STEP = 0.0008
SCENARIO02_DURATION = 0.4
REFINEMENT_DURATION = 0.8
REFINEMENT_SPACINGS = (4.0, 2.0, 1.0)
REFINEMENT_RECEIVERS = ("left_far", "circle_lower_side", "circle_upper_side", "behind_circle")


def _receiver_weights(model: Model, receiver: ReceiverConfig) -> tuple[tuple[int, int, float], ...]:
    grid = model.grid
    xi = receiver.x / grid.h - 0.5
    yi = receiver.y / grid.h - 0.5
    tolerance = 1e-12 * max(grid.nx, grid.ny)
    if not (
        -tolerance <= xi <= grid.nx - 1 + tolerance
        and -tolerance <= yi <= grid.ny - 1 + tolerance
    ):
        raise ValueError(f"receiver {receiver.id!r} is outside cell-center interpolation bounds")

    xi = min(max(xi, 0.0), grid.nx - 1.0)
    yi = min(max(yi, 0.0), grid.ny - 1.0)
    i_nearest, j_nearest = round(xi), round(yi)
    if abs(xi - i_nearest) <= tolerance:
        xi = float(i_nearest)
    if abs(yi - j_nearest) <= tolerance:
        yi = float(j_nearest)

    i0 = min(int(math.floor(xi)), grid.nx - 2)
    j0 = min(int(math.floor(yi)), grid.ny - 2)
    fx, fy = xi - i0, yi - j0
    corners = (
        (j0, i0, (1.0 - fx) * (1.0 - fy)),
        (j0, i0 + 1, fx * (1.0 - fy)),
        (j0 + 1, i0, (1.0 - fx) * fy),
        (j0 + 1, i0 + 1, fx * fy),
    )
    weights = tuple((j, i, weight) for j, i, weight in corners if weight > 0.0)
    if any(not model.fluid_mask[j, i] for j, i, _ in weights):
        raise ValueError(f"receiver {receiver.id!r} has a solid contributing cell")
    return weights


def _sample(field: np.ndarray, weights: tuple[tuple[int, int, float], ...]) -> float:
    return float(sum(field[j, i] * weight for j, i, weight in weights))


def _sample_traces(
    model: Model,
    receiver_ids: tuple[str, ...],
    *,
    threads: int,
    snapshot_stride: int,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    receivers = {receiver.id: receiver for receiver in model.config.receivers}
    weights = {receiver_id: _receiver_weights(model, receivers[receiver_id]) for receiver_id in receiver_ids}
    times = []
    samples = {receiver_id: [] for receiver_id in receiver_ids}
    for step, time_s, pressure in iter_frames(
        model,
        dtype=np.float64,
        backend="parallel",
        threads=threads,
        snapshot_stride=snapshot_stride,
    ):
        times.append(time_s)
        for receiver_id in receiver_ids:
            samples[receiver_id].append(_sample(pressure, weights[receiver_id]))

    trace_times = np.asarray(times, dtype=np.float64)
    trace_values = {key: np.asarray(value, dtype=np.float64) for key, value in samples.items()}
    if not all(np.isfinite(trace).all() for trace in trace_values.values()):
        raise RuntimeError(f"nonfinite receiver trace in scenario {model.config.scenario_id}")
    return trace_times, trace_values


def _absolute_peak(
    times: np.ndarray,
    trace: np.ndarray,
    window_s: tuple[float, float],
) -> dict[str, float]:
    indices = np.flatnonzero((times >= window_s[0]) & (times <= window_s[1]))
    if indices.size == 0:
        raise RuntimeError(f"no trace samples in window {window_s}")
    index = indices[int(np.argmax(np.abs(trace[indices])))]
    return {
        "time_s": float(times[index]),
        "pressure_pa": float(trace[index]),
        "absolute_pressure_pa": float(abs(trace[index])),
    }


def _scenario01_travel_time(threads: int) -> dict[str, float | int | list[float]]:
    config = load_config(SCENARIO01)
    model = build_model(config)
    sample_interval = 2.0 * model.dt
    times, traces = _sample_traces(
        model,
        ("left_near", "left_far"),
        threads=threads,
        snapshot_stride=2,
    )

    center_time_near = 200.0 / config.medium.c_upper
    center_time_far = 400.0 / config.medium.c_upper
    expected_difference = center_time_far - center_time_near
    half_width = config.pulse.radius / config.medium.c_upper + sample_interval
    half_samples = int(math.ceil(half_width / sample_interval))
    relative_times = np.arange(-half_samples, half_samples + 1) * sample_interval

    near_window = np.interp(
        center_time_near + relative_times,
        times,
        traces["left_near"],
    )
    far_window = np.interp(
        center_time_far + relative_times,
        times,
        traces["left_far"],
    )
    near_window -= near_window.mean()
    far_window -= far_window.mean()
    if np.linalg.norm(near_window) == 0.0 or np.linalg.norm(far_window) == 0.0:
        raise RuntimeError("first-arrival windows have zero signal")

    correlation = np.correlate(far_window, near_window, mode="full")
    lag_samples = np.arange(-len(near_window) + 1, len(far_window))
    residual_lag = int(lag_samples[int(np.argmax(correlation))])
    measured_difference = expected_difference + residual_lag * sample_interval
    return {
        "expected_differential_time_s": expected_difference,
        "measured_differential_time_s": measured_difference,
        "error_ms": (measured_difference - expected_difference) * 1000.0,
        "cross_correlation_residual_samples": residual_lag,
        "sample_interval_s": sample_interval,
        "near_window_s": [
            center_time_near - half_width,
            center_time_near + half_width,
        ],
        "far_window_s": [
            center_time_far - half_width,
            center_time_far + half_width,
        ],
    }


def _scenario02_arrival_refinement(threads: int) -> dict[str, object]:
    homogeneous_base = load_config(SCENARIO01)
    layered_base = load_config(SCENARIO02)
    interface_y = layered_base.medium.interface_y
    source_x, source_y = layered_base.pulse.x, layered_base.pulse.y
    upper_speed, lower_speed = layered_base.medium.c_upper, layered_base.medium.c_lower
    receiver_configs = {receiver.id: receiver for receiver in layered_base.receivers}
    above_receiver = receiver_configs["above_pulse"]
    below_receiver = receiver_configs["below_interface"]

    if not (
        math.isclose(above_receiver.x, source_x)
        and math.isclose(below_receiver.x, source_x)
        and source_y > interface_y > below_receiver.y
        and above_receiver.y > interface_y
    ):
        raise ValueError("scenario-02 arrival study requires aligned receivers across the interface")

    reflected_source_y = 2.0 * interface_y - source_y
    reflected_time = math.hypot(
        above_receiver.x - source_x,
        above_receiver.y - reflected_source_y,
    ) / upper_speed
    transmitted_time = (
        abs(source_y - interface_y) / upper_speed
        + abs(below_receiver.y - interface_y) / lower_speed
    )
    homogeneous_time = math.hypot(
        below_receiver.x - source_x,
        below_receiver.y - source_y,
    ) / homogeneous_base.medium.c_upper
    common_stride_interval = COMMON_TIME_STEP
    reflected_half_width = layered_base.pulse.radius / upper_speed + common_stride_interval
    transmitted_half_width = layered_base.pulse.radius / upper_speed + common_stride_interval
    homogeneous_half_width = (
        homogeneous_base.pulse.radius / homogeneous_base.medium.c_upper
        + common_stride_interval
    )
    reflected_window = (reflected_time - reflected_half_width, reflected_time + reflected_half_width)
    transmitted_window = (
        transmitted_time - transmitted_half_width,
        transmitted_time + transmitted_half_width,
    )
    homogeneous_window = (
        homogeneous_time - homogeneous_half_width,
        homogeneous_time + homogeneous_half_width,
    )

    records = []
    for spacing in REFINEMENT_SPACINGS:
        grid = Grid.from_size(layered_base.grid.lx, layered_base.grid.ly, spacing)
        dt = layered_base.dt * spacing / layered_base.grid.h
        homogeneous_config = replace(
            homogeneous_base,
            grid=grid,
            dt=dt,
            duration=SCENARIO02_DURATION,
        )
        layered_config = replace(
            layered_base,
            grid=grid,
            dt=dt,
            duration=SCENARIO02_DURATION,
        )
        homogeneous_model = build_model(homogeneous_config)
        layered_model = build_model(layered_config)
        stride = round(COMMON_TIME_STEP / dt)
        if not math.isclose(stride * dt, COMMON_TIME_STEP, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"h={spacing:g} m does not align with common sampling interval")

        receiver_ids = ("above_pulse", "below_interface")
        homogeneous_times, homogeneous_traces = _sample_traces(
            homogeneous_model,
            receiver_ids,
            threads=threads,
            snapshot_stride=stride,
        )
        layered_times, layered_traces = _sample_traces(
            layered_model,
            receiver_ids,
            threads=threads,
            snapshot_stride=stride,
        )
        if not np.array_equal(homogeneous_times, layered_times):
            raise RuntimeError(f"h={spacing:g} m scenario trace times do not match")
        if layered_times[-1] < reflected_window[1]:
            raise RuntimeError("scenario-02 run ends before the reflected-arrival window")

        reflected_difference = (
            layered_traces["above_pulse"] - homogeneous_traces["above_pulse"]
        )
        reflection_peak = _absolute_peak(layered_times, reflected_difference, reflected_window)
        transmission_peak = _absolute_peak(
            layered_times,
            layered_traces["below_interface"],
            transmitted_window,
        )
        homogeneous_peak = _absolute_peak(
            homogeneous_times,
            homogeneous_traces["below_interface"],
            homogeneous_window,
        )
        records.append(
            {
                "h_m": spacing,
                "dt_s": dt,
                "sample_interval_s": COMMON_TIME_STEP,
                "reflection_difference_peak": reflection_peak,
                "reflection_peak_offset_ms": (reflection_peak["time_s"] - reflected_time) * 1000.0,
                "transmission_peak": transmission_peak,
                "transmission_peak_offset_ms": (
                    transmission_peak["time_s"] - transmitted_time
                )
                * 1000.0,
                "homogeneous_below_peak": homogeneous_peak,
                "homogeneous_peak_offset_ms": (
                    homogeneous_peak["time_s"] - homogeneous_time
                )
                * 1000.0,
                "transmitted_vs_homogeneous_peak_shift_ms": (
                    transmission_peak["time_s"] - homogeneous_peak["time_s"]
                )
                * 1000.0,
            }
        )

    return {
        "duration_s": SCENARIO02_DURATION,
        "common_sample_interval_s": COMMON_TIME_STEP,
        "reflected_reference_time_s": reflected_time,
        "reflected_window_s": list(reflected_window),
        "transmitted_reference_time_s": transmitted_time,
        "transmitted_window_s": list(transmitted_window),
        "homogeneous_below_reference_time_s": homogeneous_time,
        "homogeneous_below_window_s": list(homogeneous_window),
        "peak_method": "largest absolute sample inside each support-based window",
        "refinement": records,
    }


def _scenario03_refinement(threads: int) -> dict[str, object]:
    base = load_config(SCENARIO03)
    traces_by_spacing: dict[float, dict[str, np.ndarray]] = {}
    common_times: np.ndarray | None = None

    for spacing in REFINEMENT_SPACINGS:
        config = replace(
            base,
            grid=Grid.from_size(base.grid.lx, base.grid.ly, spacing),
            dt=base.dt * spacing / base.grid.h,
            duration=REFINEMENT_DURATION,
        )
        model = build_model(config)
        stride = round(COMMON_TIME_STEP / model.dt)
        if not math.isclose(stride * model.dt, COMMON_TIME_STEP, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"h={spacing:g} m does not align with common sampling interval")
        times, traces = _sample_traces(
            model,
            REFINEMENT_RECEIVERS,
            threads=threads,
            snapshot_stride=stride,
        )
        if common_times is None:
            common_times = times
        elif not np.array_equal(times, common_times):
            raise RuntimeError(f"h={spacing:g} m trace times do not match the common grid")
        traces_by_spacing[spacing] = traces

    assert common_times is not None
    receiver_errors: dict[str, dict[str, float]] = {}
    for receiver_id in REFINEMENT_RECEIVERS:
        trace_h4 = traces_by_spacing[4.0][receiver_id]
        trace_h2 = traces_by_spacing[2.0][receiver_id]
        trace_h1 = traces_by_spacing[1.0][receiver_id]
        norm_h2 = float(np.linalg.norm(trace_h2))
        norm_h1 = float(np.linalg.norm(trace_h1))
        if norm_h2 == 0.0 or norm_h1 == 0.0:
            raise RuntimeError(f"receiver {receiver_id!r} has zero reference norm")
        receiver_errors[receiver_id] = {
            "relative_l2_h4_vs_h2": float(np.linalg.norm(trace_h4 - trace_h2) / norm_h2),
            "relative_l2_h2_vs_h1": float(np.linalg.norm(trace_h2 - trace_h1) / norm_h1),
        }

    return {
        "duration_s": REFINEMENT_DURATION,
        "common_sample_interval_s": COMMON_TIME_STEP,
        "sample_count": len(common_times),
        "relative_l2_errors": receiver_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    report = {
        "backend": "parallel",
        "threads": args.threads,
        "scenario01_travel_time": _scenario01_travel_time(args.threads),
        "scenario02_arrival_refinement": _scenario02_arrival_refinement(args.threads),
        "scenario03_refinement": _scenario03_refinement(args.threads),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

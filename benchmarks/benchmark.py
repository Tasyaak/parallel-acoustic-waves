import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import tomllib
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numba
import numpy as np
from numba import config as numba_config
from numba import get_num_threads, set_num_threads

from acoustic_waves.config import load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from acoustic_waves.solver import SerialState, create_serial_state, parallel_update, serial_update

PRECISION_NOTE = (
    "float32 describes array storage. Both kernels start flux at 0.0 (float64); "
    "neighbor differences and a*curr+b*prev use float32 for float32 arrays, "
    "then flux accumulation and d*flux promote to float64 before the output cast. "
    "fastmath=False for both backends."
)


@dataclass(frozen=True)
class BenchmarkConfig:
    scenario: Path
    spacings: tuple[float, ...]
    optional_spacings: tuple[float, ...]
    updates: int
    dtype: str
    repeats: int
    threads: tuple[int, ...]


def load_benchmark(path: Path) -> BenchmarkConfig:
    with path.open("rb") as file:
        data = tomllib.load(file)
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise ValueError("benchmark schema_version must be 1")
    try:
        sweep, timing = data["sweep"], data["timing"]
        spacings = sweep["h_m"]
        optional = sweep["optional_h_m"]
        threads = timing["parallel_threads"]
        updates, repeats = sweep["updates"], timing["repeats"]
        dtype = sweep["compute_dtype"]
        scenario = data["scenario"]
        policy = sweep["dt_policy"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"missing benchmark setting: {error}") from error
    if not isinstance(scenario, str) or not scenario:
        raise ValueError("benchmark scenario must be a nonempty relative path")
    if policy != "scale_with_h":
        raise ValueError("dt_policy must be scale_with_h")
    if dtype not in ("float32", "float64"):
        raise ValueError("compute_dtype must be float32 or float64")
    if (
        not isinstance(spacings, list)
        or not spacings
        or any(type(h) not in (int, float) or not np.isfinite(h) or h <= 0 for h in spacings)
        or len(set(spacings)) != len(spacings)
    ):
        raise ValueError("h_m must contain distinct positive finite spacings")
    if not isinstance(optional, list) or any(h not in spacings for h in optional):
        raise ValueError("optional_h_m must be a subset of h_m")
    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    if type(repeats) is not int or repeats < 5:
        raise ValueError("repeats must be an integer >= 5")
    if (
        not isinstance(threads, list)
        or not threads
        or any(type(count) is not int or count < 1 for count in threads)
        or len(set(threads)) != len(threads)
    ):
        raise ValueError("parallel_threads must contain distinct positive integers")
    return BenchmarkConfig(
        (path.parent / scenario).resolve(),
        tuple(spacings),
        tuple(optional),
        updates,
        dtype,
        repeats,
        tuple(threads),
    )


def time_updates(state, coef, fluid, updates, update):
    prev, curr, nxt = state.prev, state.curr, state.next
    a, b, d = coef.a, coef.b, coef.d
    start = time.perf_counter()
    for _ in range(updates):
        update(prev, curr, nxt, fluid, a, b, d)
        prev, curr, nxt = curr, nxt, prev
    elapsed = time.perf_counter() - start
    return elapsed, (prev, curr)


def check_agreement(actual, reference, fluid, dtype):
    tolerance = 1e-5 if dtype == "float32" else 1e-11
    max_error = 0.0
    for field, expected in zip(actual, reference, strict=True):
        if not np.isfinite(field).all() or np.any(field[~fluid] != 0):
            raise RuntimeError("benchmark produced nonfinite pressure or nonzero solids")
        error = float(np.max(np.abs(field.astype(np.float64) - expected)))
        scale = max(1.0, float(np.max(np.abs(expected))))
        if error > tolerance * scale:
            raise RuntimeError(f"backend agreement failed: error={error}, scale={scale}")
        max_error = max(max_error, error)
    return max_error


def environment_info():
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cpu_info = None
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu_info = line.split(":", 1)[1].strip()
                break
    try:
        topology = subprocess.check_output(["lscpu", "-p=CPU,CORE,SOCKET"], text=True, timeout=5)
        cores = set()
        for line in topology.splitlines():
            if line.startswith("#"):
                continue
            cpu, core, socket = map(int, line.split(","))
            if affinity is None or cpu in affinity:
                cores.add((socket, core))
        visible_cores = len(cores) or None
    except (OSError, ValueError, subprocess.SubprocessError):
        topology, visible_cores = None, None
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        ram = None
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "numba": numba.__version__,
        "platform": platform.platform(),
        "wsl": "microsoft" in platform.release().lower(),
        "cpu_model": cpu_info or platform.processor() or None,
        "logical_cpus": os.cpu_count(),
        "affinity": affinity,
        "visible_core_ids_count": visible_cores,
        "lscpu_topology": topology,
        "topology_note": "Guest-visible core IDs; WSL may not expose host physical-core topology.",
        "ram_bytes": ram,
        "numba_max_threads": numba_config.NUMBA_NUM_THREADS,
        "original_threads": get_num_threads(),
        "scalar_precision": PRECISION_NOTE,
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "NUMBA_NUM_THREADS",
                "NUMBA_THREADING_LAYER",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
    }


def summarize(rows):
    keys = list(dict.fromkeys((row["h_m"], row["backend"], row["threads"]) for row in rows))
    summaries = []
    for h, backend, threads in keys:
        group = [
            row
            for row in rows
            if (row["h_m"], row["backend"], row["threads"]) == (h, backend, threads)
        ]
        times = [row["elapsed_s"] for row in group]
        baseline = statistics.median(
            [row["elapsed_s"] for row in rows if row["h_m"] == h and row["backend"] == "serial"]
        )
        median = statistics.median(times)
        speedup = baseline / median
        summaries.append(
            {
                "scenario_id": group[0]["scenario_id"],
                "nx": group[0]["nx"],
                "ny": group[0]["ny"],
                "h_m": h,
                "dt_s": group[0]["dt_s"],
                "updates": group[0]["updates"],
                "dtype": group[0]["dtype"],
                "backend": backend,
                "threads": threads,
                "repeats": len(times),
                "median_s": median,
                "min_s": min(times),
                "max_s": max(times),
                "speedup": speedup,
                "efficiency": speedup / threads,
                "million_visited_cells_s": group[0]["nx"]
                * group[0]["ny"]
                * group[0]["updates"]
                / median
                / 1e6,
            }
        )
    return summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare equivalent warmed Numba recurrence loops."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--scenario", type=Path, help="physical config; overrides the benchmark file"
    )
    parser.add_argument("--h", type=float, nargs="+", help="override grid spacings in meters")
    parser.add_argument("--threads", type=int, nargs="+", help="override parallel thread counts")
    parser.add_argument("--updates", type=int, help="override recurrence count after p1")
    parser.add_argument("--repeats", type=int, help="override repeat count (at least five)")
    parser.add_argument("--dtype", choices=("float32", "float64"), help="override compute dtype")
    parser.add_argument("--include-optional", action="store_true")
    parser.add_argument(
        "--output", type=Path, help="optional new directory for JSON timing records"
    )
    args = parser.parse_args(argv)
    try:
        settings = load_benchmark(args.config)
        if args.scenario is not None:
            settings = replace(settings, scenario=args.scenario.resolve())
        if args.updates is not None:
            settings = replace(settings, updates=args.updates)
        if args.repeats is not None:
            settings = replace(settings, repeats=args.repeats)
        if args.dtype is not None:
            settings = replace(settings, dtype=args.dtype)
        base = load_config(settings.scenario)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    spacings = (
        args.h
        if args.h is not None
        else [
            h
            for h in settings.spacings
            if args.include_optional or h not in settings.optional_spacings
        ]
    )
    requested = args.threads if args.threads is not None else list(settings.threads)
    if any(not np.isfinite(h) or h <= 0 for h in spacings) or len(set(spacings)) != len(spacings):
        parser.error("--h must contain distinct positive finite spacings")
    if any(p < 1 for p in requested) or len(set(requested)) != len(requested):
        parser.error("--threads must contain distinct positive integers")
    if settings.updates < 1:
        parser.error("--updates must be positive")
    if settings.repeats < 5:
        parser.error("--repeats must be at least five")
    info = environment_info()
    hardware_limit = len(info["affinity"]) if info["affinity"] is not None else os.cpu_count()
    limit = min(numba_config.NUMBA_NUM_THREADS, hardware_limit or numba_config.NUMBA_NUM_THREADS)
    available = [p for p in requested if p <= limit]
    info.update(
        {
            "config_path": str(args.config.resolve()),
            "scenario_path": str(settings.scenario),
            "scenario_id": base.scenario_id,
            "scenario_config": asdict(base),
            "arguments": list(argv) if argv is not None else sys.argv[1:],
            "dtype": settings.dtype,
            "updates": settings.updates,
            "repeats": settings.repeats,
            "requested_threads": requested,
            "effective_parallel_threads": available,
            "skipped_threads": [
                {"threads": p, "reason": f"runtime/affinity limit is {limit}"}
                for p in requested
                if p > limit
            ],
            "configured_spacings_m": settings.spacings,
            "requested_spacings_m": spacings,
            "measured_grids": [],
            "unmeasured_spacings_m": [h for h in settings.spacings if h not in spacings],
            "measurement_order": "rotate backend/thread settings by repeat index",
            "validation": [],
            "status": "incomplete",
        }
    )
    if args.output is not None:
        try:
            args.output.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            parser.error(f"output must be a new directory: {error}")
        (args.output / "environment.json").write_text(
            json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    print(
        f"scenario={base.scenario_id} dtype={settings.dtype} "
        f"updates={settings.updates} repeats={settings.repeats}",
        flush=True,
    )
    for skipped in info["skipped_threads"]:
        print(f"skipped threads={skipped['threads']}: {skipped['reason']}")
    rows = []
    original = get_num_threads()
    try:
        for h in spacings:
            grid = Grid.from_size(base.grid.lx, base.grid.ly, h)
            model = build_model(replace(base, grid=grid, dt=base.dt * h / base.grid.h))
            initial, coef = create_serial_state(model, settings.dtype)
            fluid = model.fluid_mask
            info["measured_grids"].append(
                {
                    "nx": grid.nx,
                    "ny": grid.ny,
                    "h_m": h,
                    "dt_s": model.dt,
                }
            )
            warm = SerialState(initial.prev.copy(), initial.curr.copy(), initial.next.copy())
            serial_update(warm.prev, warm.curr, warm.next, fluid, coef.a, coef.b, coef.d)
            _, reference = time_updates(warm, coef, fluid, settings.updates, serial_update)
            reference = tuple(field.copy() for field in reference)
            for threads in available:
                set_num_threads(threads)
                parallel_update(warm.prev, warm.curr, warm.next, fluid, coef.a, coef.b, coef.d)
            backends = [("serial", 1, serial_update)] + [
                ("parallel", p, parallel_update) for p in available
            ]
            for repeat in range(settings.repeats):
                offset = repeat % len(backends)
                for backend, threads, update in backends[offset:] + backends[:offset]:
                    set_num_threads(threads)
                    actual_threads = get_num_threads()
                    state = SerialState(
                        initial.prev.copy(), initial.curr.copy(), initial.next.copy()
                    )
                    elapsed, fields = time_updates(state, coef, fluid, settings.updates, update)
                    error = check_agreement(fields, reference, fluid, settings.dtype)
                    rows.append(
                        {
                            "scenario_id": base.scenario_id,
                            "nx": grid.nx,
                            "ny": grid.ny,
                            "h_m": h,
                            "dt_s": model.dt,
                            "updates": settings.updates,
                            "dtype": settings.dtype,
                            "backend": backend,
                            "threads": actual_threads,
                            "repeat": repeat + 1,
                            "elapsed_s": elapsed,
                        }
                    )
                    info["validation"].append(
                        {
                            "h_m": h,
                            "backend": backend,
                            "threads": actual_threads,
                            "repeat": repeat + 1,
                            "max_abs_error": error,
                        }
                    )
                    print(
                        f"h={h:g} {backend} threads={actual_threads} "
                        f"repeat={repeat + 1} elapsed_s={elapsed:.6f}",
                        flush=True,
                    )
            if available:
                info["threading_layer"] = numba.threading_layer()
        info["summary"] = summarize(rows)
        info["status"] = "complete"
    finally:
        set_num_threads(original)
        info["restored_threads"] = get_num_threads()
        if args.output is not None:
            (args.output / "timings.json").write_text(
                json.dumps(rows, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
            (args.output / "environment.json").write_text(
                json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n"
            )
    print("\nbackend threads h_m median_s min_s max_s speedup efficiency Mvisited_cells/s")
    for row in info["summary"]:
        print(
            f"{row['backend']} {row['threads']} {row['h_m']:g} "
            f"{row['median_s']:.6f} {row['min_s']:.6f} {row['max_s']:.6f} "
            f"{row['speedup']:.3f} {row['efficiency']:.3f} "
            f"{row['million_visited_cells_s']:.2f}"
        )


if __name__ == "__main__":
    main()

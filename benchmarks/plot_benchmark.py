"""Plot the summary saved by benchmark.py without loading the solver."""

import argparse
import json
import math
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, PercentFormatter

PLOTS = {
    "median_s": ("runtime", "Median execution time", "Elapsed time (s)"),
    "speedup": ("speedup", "Speedup relative to compiled serial", "Speedup (×)"),
    "efficiency": ("efficiency", "Parallel efficiency", "Efficiency"),
    "million_visited_cells_s": ("throughput", "Visited-cell throughput", "Million visited cells/s"),
}


def load_summary(run_dir: Path) -> dict:
    """Group a completed summary by spacing and by position on the thread axis."""
    report = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("status") != "complete":
        raise ValueError("expected a complete benchmark run")
    if not isinstance(report.get("summary"), list) or not report["summary"]:
        raise ValueError("benchmark summary is empty or missing")

    grids = {}
    for row in report["summary"]:
        h, backend, threads = row["h_m"], row["backend"], row["threads"]
        if backend not in ("serial", "parallel") or type(threads) is not int or threads < 1:
            raise ValueError("invalid backend or thread count")
        if backend == "serial" and threads != 1:
            raise ValueError("compiled serial must have one thread")
        values = [h, row["nx"], row["ny"], row["min_s"], row["max_s"], *(row[k] for k in PLOTS)]
        if not all(math.isfinite(value) and value > 0 for value in values):
            raise ValueError(
                "grid sizes, times and performance metrics must be finite and positive"
            )
        if not row["min_s"] <= row["median_s"] <= row["max_s"]:
            raise ValueError("median time must lie within the measured range")
        # Zero is an axis position reserved for the separate compiled serial category.
        position = 0 if backend == "serial" else threads
        points = grids.setdefault(h, {})
        if position in points:
            raise ValueError(f"duplicate {backend} measurement for h={h}, threads={threads}")
        points[position] = row
    if any(0 not in points for points in grids.values()):
        raise ValueError("each grid needs a compiled serial baseline")
    return grids


def make_figure(grids: dict, metric: str) -> Figure:
    """Draw one series per grid, keeping the serial marker outside the parallel curve."""
    _, title, ylabel = PLOTS[metric]
    fig = Figure(figsize=(8.8, 4.8), layout="constrained")
    ax = fig.subplots()
    positions = sorted(set().union(*grids.values()))
    for index, (h, points) in enumerate(sorted(grids.items(), reverse=True)):
        color = f"C{index % 10}"
        serial = points[0]
        label = f"{serial['nx']} × {serial['ny']} ({h:g} m)"
        threads = sorted(p for p in points if p > 0)
        ax.plot(0, serial[metric], "D", color=color, label=None if threads else label)
        if threads:
            ax.plot(threads, [points[p][metric] for p in threads], "o-", color=color, label=label)
        if metric == "median_s":
            ax.errorbar(
                list(points),
                [r[metric] for r in points.values()],
                yerr=[
                    [r[metric] - r["min_s"] for r in points.values()],
                    [r["max_s"] - r[metric] for r in points.values()],
                ],
                fmt="none",
                ecolor=color,
                capsize=4,
            )

    if metric == "speedup" and positions[-1] >= 1:
        ideal = sorted({1, positions[-1]})
        ax.plot(ideal, ideal, "+--", color="0.4", label="Ideal linear speedup", zorder=1)
    if metric == "efficiency":
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    rows = [row for points in grids.values() for row in points.values()]
    if metric == "median_s" and max(r["max_s"] for r in rows) > 10 * min(r["min_s"] for r in rows):
        ax.set_yscale("log", base=2)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda seconds, _: f"{seconds:g}"))
        ylabel = "Elapsed time (s, log scale)"
    else:
        ax.set_ylim(bottom=0)

    run = rows[0]
    subtitle = f"{run['scenario_id']}   ·   {run['dtype']}   ·   {run['updates']} updates"
    if metric == "median_s":
        subtitle += f"   ·   bars: min–max of {run['repeats']} repeats"
    ax.set_title(title, loc="left", fontsize=16, fontweight="bold", pad=25)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9, color="0.3")
    ax.set_xticks(positions, ["Compiled\nserial", *map(str, positions[1:])])
    ax.set_xlabel("Backend / parallel thread count")
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False)
    return fig


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir", type=Path, help="benchmark directory containing environment.json"
    )
    args = parser.parse_args(argv)
    try:
        grids = load_summary(args.run_dir)
        output = args.run_dir / "figures"
        output.mkdir(exist_ok=True)
        for metric, (name, _, _) in PLOTS.items():
            figure = make_figure(grids, metric)
            for extension in ("png", "pdf"):
                figure.savefig(output / f"{name}.{extension}", dpi=180)
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.error(str(error))
    print(f"Saved four PNG and four PDF figures to {output}")


if __name__ == "__main__":
    main()

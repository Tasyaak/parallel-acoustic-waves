import json
import os
from pathlib import Path

import pytest
from numba import get_num_threads

import benchmarks.benchmark as benchmark
from benchmarks.benchmark import load_benchmark
from benchmarks.benchmark import main as benchmark_main
from scripts.simulate import main as simulate_main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("backend", ["serial", "parallel"])
def test_simulation_cli_reports_levels_and_validation(backend, capsys):
    """Check backend selection, recurrence-to-time reporting and final-field validation."""
    args = [
        "--config",
        str(CONFIG_DIR / "04_layered_circle.toml"),
        "--backend",
        backend,
        "--steps",
        "2",
    ]
    if backend == "parallel":
        args += ["--threads", "1"]
    original = get_num_threads()
    simulate_main(args)
    output = capsys.readouterr().out
    assert f"backend={backend} dtype=float32 threads=1" in output
    assert "previous_step=2 final_step=3 final_time_s=0.0012" in output
    assert "finite=True solid_zero=True" in output
    assert get_num_threads() == original


@pytest.mark.parametrize(
    "args",
    [
        ["--backend", "serial", "--threads", "1"],
        ["--steps", "-1"],
        ["--threads", "0"],
        ["--output", "ignored"],
    ],
)
def test_simulation_cli_rejects_invalid_requests(args):
    """Reject unsupported output and invalid thread/backend or recurrence options."""
    with pytest.raises(SystemExit) as error:
        simulate_main(["--config", str(CONFIG_DIR / "04_layered_circle.toml"), *args])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "scenario_name",
    [
        "01_homogeneous",
        "02_layered",
        "03_homogeneous_circle",
        "04_layered_circle",
    ],
)
def test_benchmark_writes_raw_repeats_validates_and_preserves_threads(
    tmp_path,
    capsys,
    scenario_name,
):
    """Check real benchmark output, backend agreement, thread restoration and overwrite refusal."""
    scenario = Path(os.path.relpath(CONFIG_DIR / "04_layered_circle.toml", tmp_path)).as_posix()
    specification = tmp_path / "benchmark.toml"
    specification.write_text(
        f'schema_version = 1\nscenario = "{scenario}"\n'
        '[sweep]\nh_m = [20.0]\noptional_h_m = []\ndt_policy = "scale_with_h"\n'
        'updates = 3\ncompute_dtype = "float32"\n'
        "[timing]\nrepeats = 5\nparallel_threads = [1]\n"
    )
    output = tmp_path / "results"
    original = get_num_threads()
    args = ["--config", str(specification), "--output", str(output)]
    if scenario_name != "04_layered_circle":
        args += ["--scenario", str(CONFIG_DIR / f"{scenario_name}.toml")]
    benchmark_main(args)
    assert get_num_threads() == original
    for name in ("timings.json", "environment.json"):
        assert b"\r\n" not in (output / name).read_bytes()
    rows = json.loads((output / "timings.json").read_text())
    assert len(rows) == 10
    assert {row["backend"] for row in rows} == {"serial", "parallel"}
    assert {row["scenario_id"] for row in rows} == {scenario_name}
    assert {row["repeat"] for row in rows} == {1, 2, 3, 4, 5}
    assert all(row["threads"] == 1 and row["updates"] == 3 for row in rows)
    assert all(float(row["elapsed_s"]) > 0 for row in rows)
    info = json.loads((output / "environment.json").read_text())
    assert info["status"] == "complete"
    assert len(info["validation"]) == 10
    assert all(row["max_abs_error"] <= 1e-5 for row in info["validation"])
    assert info["measured_grids"][0]["nx"] == 100
    assert info["measured_grids"][0]["ny"] == 75
    assert info["measured_grids"][0]["dt_s"] == pytest.approx(0.004)
    assert len(info["summary"]) == 2
    assert info["scenario_id"] == scenario_name
    assert info["scenario_config"]["sponge"]["width"] == 410.0
    summary = info["summary"]
    assert len(summary) == 2
    serial = next(row for row in summary if row["backend"] == "serial")
    assert float(serial["speedup"]) == 1.0
    assert all(int(row["repeats"]) == 5 for row in summary)
    assert "Mvisited_cells/s" in capsys.readouterr().out
    assert not list(output.glob("*.csv"))
    before = (output / "timings.json").read_bytes()
    with pytest.raises(SystemExit):
        benchmark_main(args)
    assert (output / "timings.json").read_bytes() == before


def test_benchmark_schema_is_separate_from_physical_schema():
    """Prevent a physical scenario config from being interpreted as a benchmark specification."""
    with pytest.raises(ValueError, match="schema_version"):
        load_benchmark(CONFIG_DIR / "04_layered_circle.toml")


def test_benchmark_overrides_and_unavailable_threads_are_recorded(tmp_path, capsys):
    """Check custom workload settings and explicit reporting of unavailable thread counts."""
    output = tmp_path / "custom"
    unavailable = benchmark.numba_config.NUMBA_NUM_THREADS + 1
    benchmark_main(
        [
            "--config",
            str(CONFIG_DIR / "benchmark.toml"),
            "--output",
            str(output),
            "--scenario",
            str(CONFIG_DIR / "01_homogeneous.toml"),
            "--h",
            "20",
            "--updates",
            "2",
            "--repeats",
            "6",
            "--dtype",
            "float64",
            "--threads",
            "1",
            str(unavailable),
        ]
    )
    info = json.loads((output / "environment.json").read_text())
    assert info["status"] == "complete"
    assert info["scenario_id"] == "01_homogeneous"
    assert info["dtype"] == "float64"
    assert info["updates"] == 2
    assert info["repeats"] == 6
    assert info["requested_spacings_m"] == [20.0]
    assert info["measured_grids"][0]["nx"] == 100
    assert info["effective_parallel_threads"] == [1]
    assert info["skipped_threads"][0]["threads"] == unavailable
    rows = json.loads((output / "timings.json").read_text())
    assert len(rows) == 12
    assert all(row["dtype"] == "float64" and row["updates"] == 2 for row in rows)


def test_benchmark_detects_wrong_parallel_results_and_restores_threads(tmp_path, monkeypatch):
    """Ensure a broken parallel update cannot produce a completed benchmark report."""

    def broken_update(prev, curr, nxt, fluid, a, b, d):
        nxt[:] = 0

    monkeypatch.setattr(benchmark, "parallel_update", broken_update)
    original = get_num_threads()
    output = tmp_path / "broken"
    with pytest.raises(RuntimeError, match="backend agreement failed"):
        benchmark_main(
            [
                "--config",
                str(CONFIG_DIR / "benchmark_smoke.toml"),
                "--h",
                "20",
                "--updates",
                "3",
                "--threads",
                "1",
                "--output",
                str(output),
            ]
        )
    assert get_num_threads() == original
    info = json.loads((output / "environment.json").read_text())
    assert info["status"] == "incomplete"
    assert info["restored_threads"] == original
    assert "summary" not in info


@pytest.mark.parametrize(
    "args",
    [
        ["--updates", "0"],
        ["--repeats", "4"],
        ["--h", "nan"],
        ["--h", "0"],
        ["--threads", "0"],
        ["--threads", "1", "1"],
    ],
)
def test_benchmark_rejects_invalid_overrides_before_creating_output(tmp_path, args):
    """Reject invalid workload overrides without leaving a benchmark output directory."""
    output = tmp_path / "invalid"
    with pytest.raises(SystemExit) as error:
        benchmark_main(
            [
                "--config",
                str(CONFIG_DIR / "benchmark_smoke.toml"),
                "--output",
                str(output),
                *args,
            ]
        )
    assert error.value.code == 2
    assert not output.exists()


def test_benchmark_default_prints_results_without_creating_files(tmp_path, monkeypatch, capsys):
    """Provide a runnable serial/parallel comparison that leaves no collected run files."""
    monkeypatch.chdir(tmp_path)
    benchmark_main(
        [
            "--config",
            str(CONFIG_DIR / "benchmark_smoke.toml"),
            "--h",
            "20",
            "--updates",
            "3",
        ]
    )
    output = capsys.readouterr().out
    assert "serial threads=1 repeat=5" in output
    assert "parallel threads=1 repeat=5" in output
    assert "parallel threads=2 repeat=5" in output or "skipped threads=2" in output
    assert "Mvisited_cells/s" in output
    assert list(tmp_path.iterdir()) == []

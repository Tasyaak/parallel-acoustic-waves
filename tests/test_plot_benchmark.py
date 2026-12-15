import json

import numpy as np
import pytest

from benchmarks.benchmark import summarize
from benchmarks.plot_benchmark import load_summary, main, make_figure


@pytest.fixture
def report():
    """Use the runner's summaries for two grids with distinct serial and parallel medians."""
    rows = []
    for h in (2, 4):
        for backend, threads, seconds in (("parallel", 4, 1), ("parallel", 1, 3), ("serial", 1, 2)):
            for repeat in range(5):
                rows.append(
                    {
                        "h_m": h,
                        "nx": 2000 // h,
                        "ny": 1500 // h,
                        "updates": 500,
                        "dtype": "float32",
                        "dt_s": 0.0002 * h,
                        "scenario_id": "04_layered_circle",
                        "backend": backend,
                        "threads": threads,
                        "elapsed_s": (seconds + repeat) / h,
                    }
                )
    return {"status": "complete", "summary": summarize(rows)}


def test_plot_completed_summary(tmp_path, report):
    """Use saved medians and ranges, distinguish the baselines and export both formats."""
    (tmp_path / "environment.json").write_text(json.dumps(report))
    grids = load_summary(tmp_path)
    ax = make_figure(grids, "median_s").axes[0]
    serial, parallel = ax.lines[:2]
    np.testing.assert_array_equal(serial.get_xdata(), [0])
    np.testing.assert_array_equal(serial.get_ydata(), [1])
    np.testing.assert_array_equal(parallel.get_xdata(), [1, 4])
    np.testing.assert_array_equal(parallel.get_ydata(), [1.25, 0.75])
    segments = ax.collections[0].get_segments()
    ranges = {segment[0, 0]: segment[:, 1].tolist() for segment in segments}
    assert ranges == {0: [0.5, 1.5], 1: [0.75, 1.75], 4: [0.25, 1.25]}
    speedup = make_figure(grids, "speedup").axes[0]
    np.testing.assert_allclose(speedup.lines[1].get_ydata(), [0.8, 4 / 3])
    ideal = speedup.lines[-1]
    np.testing.assert_array_equal(ideal.get_xdata(), [1, 4])
    np.testing.assert_array_equal(ideal.get_xdata(), ideal.get_ydata())

    main([str(tmp_path)])
    names = ["runtime", "speedup", "efficiency", "throughput"]
    for name in names:
        assert (tmp_path / "figures" / f"{name}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        assert (tmp_path / "figures" / f"{name}.pdf").read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("problem", ["incomplete", "missing serial", "invalid spread"])
def test_plot_rejects_unusable_reports(tmp_path, report, problem):
    """Reject failed runs and unusable summary data before creating figures."""
    if problem == "incomplete":
        report["status"] = "incomplete"
    elif problem == "missing serial":
        report["summary"] = [r for r in report["summary"] if r["backend"] == "parallel"]
    else:
        report["summary"][0]["max_s"] = 0.1
    (tmp_path / "environment.json").write_text(json.dumps(report))
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path)])
    assert error.value.code == 2
    assert not (tmp_path / "figures").exists()

import subprocess
import sys
import csv


def test_synthetic_smoke_script_runs():
    result = subprocess.run(
        [sys.executable, "experiments/run_synthetic.py", "--smoke", "--task", "delayed_copy"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "M_Theta" in result.stdout


def test_benchmark_smoke_writes_csv(tmp_path):
    output = tmp_path / "benchmark.csv"
    result = subprocess.run(
        [
            sys.executable,
            "experiments/run_benchmark.py",
            "--smoke",
            "--dataset",
            "synthetic",
            "--synthetic-task",
            "delayed_copy",
            "--epochs",
            "1",
            "--batch-size",
            "4",
            "--models",
            "scd,ablations",
            "--output",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Wrote" in result.stdout
    with output.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {row["model"] for row in rows} == {
        "SCD",
        "FrozenSubstrate",
        "FrozenFeedback",
        "NoProjection",
        "NoDiffusion",
        "NoNonlocal",
        "NoStructuredCorrection",
        "RandomSubstrateUpdate",
        "FixedLearnedSubstrate",
    }
    assert all(row["mse"] for row in rows)
    assert {row["split"] for row in rows} == {"val", "test"}
    assert all(row["seed"] for row in rows)


def test_aggregate_results_script(tmp_path):
    result_csv = tmp_path / "benchmark.csv"
    aggregate_csv = tmp_path / "aggregate.csv"
    aggregate_md = tmp_path / "aggregate.md"
    subprocess.run(
        [
            sys.executable,
            "experiments/run_benchmark.py",
            "--smoke",
            "--dataset",
            "synthetic",
            "--epochs",
            "1",
            "--models",
            "scd",
            "--output",
            str(result_csv),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            "experiments/aggregate_results.py",
            str(result_csv),
            "--output",
            str(aggregate_csv),
            "--markdown",
            str(aggregate_md),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert aggregate_csv.exists()
    assert aggregate_md.exists()


def test_plot_results_script(tmp_path):
    result_csv = tmp_path / "benchmark.csv"
    plot_path = tmp_path / "plot.png"
    subprocess.run(
        [
            sys.executable,
            "experiments/run_benchmark.py",
            "--smoke",
            "--dataset",
            "synthetic",
            "--epochs",
            "1",
            "--models",
            "scd",
            "--output",
            str(result_csv),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            sys.executable,
            "experiments/plot_results.py",
            "--input",
            str(result_csv),
            "--metric",
            "mse",
            "--split",
            "test",
            "--output",
            str(plot_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert plot_path.exists()

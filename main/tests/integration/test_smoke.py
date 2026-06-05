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
    assert {row["model"] for row in rows} == {"SCD", "FrozenSubstrate", "FrozenFeedback", "NoProjection"}
    assert all(row["mse"] for row in rows)

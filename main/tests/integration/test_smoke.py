import subprocess
import sys


def test_synthetic_smoke_script_runs():
    result = subprocess.run(
        [sys.executable, "experiments/run_synthetic.py", "--smoke", "--task", "delayed_copy"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "M_Theta" in result.stdout


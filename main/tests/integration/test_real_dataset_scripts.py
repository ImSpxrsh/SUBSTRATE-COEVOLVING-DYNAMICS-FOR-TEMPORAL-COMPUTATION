import subprocess
import sys

import numpy as np


def test_run_traffic_script_with_mock_npz(tmp_path):
    data_path = tmp_path / "traffic.npz"
    np.savez(data_path, data=np.random.randn(18, 4, 1).astype("float32"))
    result = subprocess.run(
        [
            sys.executable,
            "experiments/run_traffic.py",
            "--dataset",
            "metr-la",
            "--data",
            str(data_path),
            "--history-len",
            "5",
            "--horizon",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "MSE=" in result.stdout


def test_run_physionet_script_with_mock_records(tmp_path):
    record_dir = tmp_path / "set-a"
    record_dir.mkdir()
    for record_id, label in [("100001", 0), ("100002", 1)]:
        (record_dir / f"{record_id}.txt").write_text(
            "Time,Parameter,Value\n"
            "00:00,Age,67\n"
            "00:20,HR,80\n"
            "01:10,HR,84\n"
            "02:00,Temp,37.2\n"
        )
    (tmp_path / "Outcomes-a.txt").write_text(
        "RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death\n"
        "100001,10,2,5,1,0\n"
        "100002,12,3,4,0,1\n"
    )
    result = subprocess.run(
        [sys.executable, "experiments/run_physionet.py", "--root", str(tmp_path), "--batch-size", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "MSE=" in result.stdout
    assert "ACC=" in result.stdout


def test_run_pathfinder_script_with_mock_npz(tmp_path):
    path = tmp_path / "pathfinder.npz"
    images = np.random.randint(0, 255, size=(4, 4, 4, 1), dtype="uint8")
    labels = np.array([0, 1, 0, 1], dtype="int64")
    np.savez(path, images=images, labels=labels)
    result = subprocess.run(
        [sys.executable, "experiments/run_pathfinder.py", "--root", str(path), "--batch-size", "2"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "MSE=" in result.stdout
    assert "ACC=" in result.stdout


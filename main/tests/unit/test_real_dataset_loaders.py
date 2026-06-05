import csv

import numpy as np
import torch

from src.data import METRLADataset, PEMSBAYDataset, PathfinderDataset, PhysioNet2012Dataset


def test_physionet_2012_loader_reads_records(tmp_path):
    record_dir = tmp_path / "set-a"
    record_dir.mkdir()
    (record_dir / "100001.txt").write_text(
        "Time,Parameter,Value\n"
        "00:00,Age,67\n"
        "00:20,HR,80\n"
        "01:10,HR,84\n"
        "02:00,Temp,37.2\n"
    )
    (tmp_path / "Outcomes-a.txt").write_text(
        "RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death\n"
        "100001,10,2,5,1,0\n"
    )
    dataset = PhysioNet2012Dataset(tmp_path, split="a", variables=["Age", "HR", "Temp"], max_hours=4)
    u, timestamps, y = dataset[0]
    assert u.shape == (4, 6)
    assert timestamps.shape == (4,)
    assert y.shape == (4, 1)
    assert torch.allclose(y, torch.zeros_like(y))


def test_traffic_loader_reads_npz(tmp_path):
    path = tmp_path / "traffic.npz"
    data = np.random.randn(20, 5, 1).astype("float32")
    np.savez(path, data=data)
    dataset = METRLADataset(path, history_len=6, horizon=2)
    u, timestamps, y = dataset[0]
    assert dataset.input_dim == 5
    assert u.shape == (6, 5)
    assert timestamps.shape == (6,)
    assert y.shape == (6, 5)


def test_pems_bay_alias_reads_npz(tmp_path):
    path = tmp_path / "pems.npz"
    data = np.random.randn(16, 4, 2).astype("float32")
    np.savez(path, data=data)
    dataset = PEMSBAYDataset(path, history_len=5, horizon=1, channel=None)
    u, _, y = dataset[0]
    assert u.shape == (5, 8)
    assert y.shape == (5, 8)


def test_pathfinder_loader_reads_npz(tmp_path):
    path = tmp_path / "pathfinder.npz"
    images = np.random.randint(0, 255, size=(3, 4, 4, 1), dtype="uint8")
    labels = np.array([0, 1, 0], dtype="int64")
    np.savez(path, images=images, labels=labels)
    dataset = PathfinderDataset(path, num_classes=2)
    u, timestamps, y = dataset[1]
    assert u.shape == (16, 1)
    assert timestamps.shape == (16,)
    assert y.shape == (16, 2)
    assert torch.allclose(y[0], torch.tensor([0.0, 1.0]))


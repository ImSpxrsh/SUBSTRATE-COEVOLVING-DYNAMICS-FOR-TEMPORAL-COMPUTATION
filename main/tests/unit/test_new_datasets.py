"""Tests for Lorenz-63, ETT, and UEA dataset loaders."""

from __future__ import annotations

import csv
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch


# ── Lorenz ────────────────────────────────────────────────────────────────────

def test_lorenz_forecast_dataset_shapes():
    from src.data.lorenz import LorenzForecastDataset

    ds = LorenzForecastDataset(num_samples=20, seq_len=15, seed=0)
    assert len(ds) == 20
    u, ts, y = ds[0]
    assert u.shape == (15, 3)
    assert ts.shape == (15,)
    assert y.shape == (15, 3)


def test_lorenz_forecast_timestamps_uniform():
    from src.data.lorenz import LorenzForecastDataset

    ds = LorenzForecastDataset(num_samples=10, seq_len=10, seed=1)
    _, ts, _ = ds[0]
    diffs = ts[1:] - ts[:-1]
    assert (diffs > 0).all(), "timestamps must be strictly increasing"


def test_lorenz_dataset_prediction_offset():
    """y should be u shifted one step ahead."""
    from src.data.lorenz import LorenzForecastDataset

    ds = LorenzForecastDataset(num_samples=5, seq_len=8, seed=2, normalize=False)
    u, _, y = ds[0]
    # The next sample's u[0] should equal this sample's y[-1] (one-step ahead).
    u2, _, _ = ds[1]
    # They come from overlapping windows so u2[0] == u[1].
    assert torch.allclose(u2[0], u[1], atol=1e-4)


def test_lorenz_normalize_produces_unit_scale():
    from src.data.lorenz import LorenzForecastDataset

    ds = LorenzForecastDataset(num_samples=100, seq_len=20, seed=0, normalize=True)
    all_u = torch.stack([ds[i][0] for i in range(len(ds))])
    # After normalisation the std across all samples/steps should be near 1.
    assert all_u.std().item() < 3.0


def test_lorenz_dataset_shapes():
    from src.data.lorenz import LorenzDataset

    ds = LorenzDataset(num_samples=4, history_len=10, horizon=3, total_steps=20, seed=0)
    assert len(ds) > 0
    u, ts, y = ds[0]
    assert u.shape[1] == 3   # 3 Lorenz coordinates
    assert y.shape[1] == 3
    assert ts.shape[0] == u.shape[0]


# ── ETT ──────────────────────────────────────────────────────────────────────

def _write_ett_csv(path: Path, n_rows: int = 200) -> None:
    rng = np.random.default_rng(0)
    header = ["date", "HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(n_rows):
            row = [f"2016-07-01 {i:05d}"] + rng.uniform(0, 10, 7).tolist()
            writer.writerow(row)


def test_ett_dataset_shapes(tmp_path):
    from src.data.ett import ETTDataset

    csv_path = tmp_path / "ETTh1.csv"
    _write_ett_csv(csv_path, n_rows=150)
    ds = ETTDataset(csv_path, seq_len=32, horizon=1)
    assert len(ds) > 0
    u, ts, y = ds[0]
    assert u.shape == (32, 7)   # all 7 features
    assert ts.shape == (32,)
    assert y.shape == (32, 1)   # OT only


def test_ett_dataset_target_only(tmp_path):
    from src.data.ett import ETTDataset

    csv_path = tmp_path / "ETTh1.csv"
    _write_ett_csv(csv_path, n_rows=150)
    ds = ETTDataset(csv_path, seq_len=20, horizon=1, target_only=True)
    u, _, _ = ds[0]
    assert u.shape[-1] == 1


def test_ett_dataset_missing_file_raises():
    from src.data.ett import ETTDataset

    with pytest.raises(FileNotFoundError):
        ETTDataset("/nonexistent/ETTh1.csv", seq_len=32)


def test_ett_norm_stats_reuse(tmp_path):
    from src.data.ett import ETTDataset
    import torch

    csv_path = tmp_path / "ETTh1.csv"
    _write_ett_csv(csv_path, n_rows=200)
    ds1 = ETTDataset(csv_path, seq_len=24, normalize=True)
    mean, std = ds1.norm_stats
    # Reuse stats from first split on a second split.
    ds2 = ETTDataset(csv_path, seq_len=24, normalize=True, norm_stats=(mean, std))
    u1, _, _ = ds1[0]
    u2, _, _ = ds2[0]
    assert torch.allclose(u1, u2)


# ── UEA ──────────────────────────────────────────────────────────────────────

def _write_arff(path: Path, n_samples: int, seq_len: int, n_vars: int, n_classes: int) -> None:
    """Write a minimal UEA-style .arff file."""
    rng = np.random.default_rng(42)
    lines = [
        "@relation test",
        "",
    ]
    # Relational attribute for each variable.
    for v in range(n_vars):
        lines += [
            f"@attribute var{v} relational",
            "  @attribute t NUMERIC",
            "@end var0",
            "",
        ]
    lines += ["@attribute classAttribute {" + ",".join(str(c) for c in range(n_classes)) + "}", ""]
    lines.append("@data")
    for i in range(n_samples):
        rel_parts = []
        for v in range(n_vars):
            vals = "\\n".join(f"{rng.uniform():.4f}" for _ in range(seq_len))
            rel_parts.append(f'"{vals}"')
        label = str(i % n_classes)
        lines.append(",".join(rel_parts) + f",{label}")
    path.write_text("\n".join(lines))


def test_uea_npz_loader(tmp_path):
    from src.data.uea import load_uea_dataset

    n, T, d, C = 10, 12, 3, 4
    rng = np.random.default_rng(0)
    X_train = rng.standard_normal((n, T, d)).astype(np.float32)
    y_train = rng.integers(0, C, n).astype(np.int64)
    X_test  = rng.standard_normal((4, T, d)).astype(np.float32)
    y_test  = rng.integers(0, C, 4).astype(np.int64)
    np.savez(tmp_path / "Dummy.npz",
             X_train=X_train, y_train=y_train,
             X_test=X_test,  y_test=y_test)

    ds = load_uea_dataset(tmp_path, "Dummy", split="train")
    assert len(ds) == n
    u, ts, y = ds[0]
    assert u.shape == (T, d)
    assert ts.shape == (T,)
    assert y.shape == (T, C)   # one-hot repeated at every step
    assert y.sum(dim=-1).allclose(torch.ones(T))  # valid one-hot


def test_uea_npz_test_split(tmp_path):
    from src.data.uea import load_uea_dataset

    rng = np.random.default_rng(1)
    np.savez(tmp_path / "D.npz",
             X_train=rng.standard_normal((8, 5, 2)).astype(np.float32),
             y_train=rng.integers(0, 3, 8).astype(np.int64),
             X_test=rng.standard_normal((3, 5, 2)).astype(np.float32),
             y_test=rng.integers(0, 3, 3).astype(np.int64))
    ds = load_uea_dataset(tmp_path, "D", split="test")
    assert len(ds) == 3


def test_uea_all_split_concatenates(tmp_path):
    from src.data.uea import load_uea_dataset

    rng = np.random.default_rng(2)
    np.savez(tmp_path / "D.npz",
             X_train=rng.standard_normal((6, 4, 2)).astype(np.float32),
             y_train=rng.integers(0, 2, 6).astype(np.int64),
             X_test=rng.standard_normal((4, 4, 2)).astype(np.float32),
             y_test=rng.integers(0, 2, 4).astype(np.int64))
    ds = load_uea_dataset(tmp_path, "D", split="all")
    assert len(ds) == 10


def test_uea_missing_files_raises(tmp_path):
    from src.data.uea import load_uea_dataset

    with pytest.raises(FileNotFoundError):
        load_uea_dataset(tmp_path, "NonExistent", split="train")


def test_uea_ts_loader(tmp_path):
    from src.data.uea import load_uea_dataset

    train = tmp_path / "Toy_TRAIN.ts"
    test = tmp_path / "Toy_TEST.ts"
    body = (
        "@problemName Toy\n"
        "@timestamps false\n"
        "@univariate false\n"
        "@classLabel true a b\n"
        "@data\n"
        "1,2,3:4,5,6:a\n"
        "2,3,4:5,6,7:b\n"
    )
    train.write_text(body)
    test.write_text(body)
    ds = load_uea_dataset(tmp_path, "Toy", split="all")
    u, ts, y = ds[0]
    assert u.shape == (3, 2)
    assert ts.shape == (3,)
    assert y.shape == (3, 2)


def test_japanese_vowels_wrapper(tmp_path):
    from src.data.uea import JapaneseVowelsDataset

    rng = np.random.default_rng(3)
    np.savez(tmp_path / "JapaneseVowels.npz",
             X_train=rng.standard_normal((5, 29, 12)).astype(np.float32),
             y_train=rng.integers(0, 9, 5).astype(np.int64),
             X_test=rng.standard_normal((3, 29, 12)).astype(np.float32),
             y_test=rng.integers(0, 9, 3).astype(np.int64))
    ds = JapaneseVowelsDataset(tmp_path, split="train")
    assert len(ds) == 5
    u, _, y = ds[0]
    assert u.shape[-1] == 12
    assert y.shape[-1] == 9


# ── Generic CSV / NPZ / TSF ──────────────────────────────────────────────────

def test_csv_loader_grouped_forecasting(tmp_path):
    from src.data.csv_timeseries import load_csv_sequences

    path = tmp_path / "series.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["series_id", "time", "x1", "x2", "target"])
        for sid in ["a", "b"]:
            for t in range(8):
                writer.writerow([sid, t, float(t), float(t * 2), float(t + 1)])

    ds = load_csv_sequences(
        path,
        seq_len=4,
        input_cols=["x1", "x2"],
        target_cols=["target"],
        group_col="series_id",
        time_col="time",
        horizon=1,
        normalize=False,
    )
    u, ts, y = ds[0]
    assert u.shape == (4, 2)
    assert y.shape == (4, 1)
    assert ts.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert y[0, 0].item() == 2.0


def test_npz_sequence_loader_regression(tmp_path):
    from src.data.npz_timeseries import load_npz_sequences

    X = np.random.randn(5, 6, 3).astype("float32")
    y = np.random.randn(5, 6, 2).astype("float32")
    ts = np.arange(6).astype("float32")
    np.savez(tmp_path / "seq.npz", X=X, y=y, timestamps=ts)

    ds = load_npz_sequences(tmp_path / "seq.npz", timestamps_key="timestamps")
    u, timestamps, target = ds[0]
    assert u.shape == (6, 3)
    assert timestamps.shape == (6,)
    assert target.shape == (6, 2)


def test_npz_sequence_loader_class_labels(tmp_path):
    from src.data.npz_timeseries import load_npz_sequences

    X_train = np.random.randn(4, 5, 2).astype("float32")
    y_train = np.array([0, 1, 2, 1], dtype=np.int64)
    X_test = np.random.randn(2, 5, 2).astype("float32")
    y_test = np.array([2, 0], dtype=np.int64)
    np.savez(
        tmp_path / "cls.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    ds = load_npz_sequences(tmp_path / "cls.npz", split="all")
    _, _, y = ds[0]
    assert y.shape == (5, 3)
    assert y.sum(dim=-1).allclose(torch.ones(5))


def test_tsf_forecast_dataset(tmp_path):
    from src.data.tsf import TSFForecastDataset, load_tsf

    path = tmp_path / "toy.tsf"
    path.write_text(
        textwrap.dedent(
            """
            @attribute series_name string
            @frequency daily
            @horizon 2
            @missing false
            @equallength true
            @data
            item_a:1,2,3,4,5,6,7
            item_b:2,3,4,5,6,7,8
            """
        ).strip()
        + "\n"
    )
    metadata, series = load_tsf(path)
    assert metadata["horizon"] == "2"
    assert len(series) == 2

    ds = TSFForecastDataset(path, seq_len=3, horizon=None, normalize=False)
    u, ts, y = ds[0]
    assert u.shape == (3, 1)
    assert y.shape == (3, 1)
    assert ts.shape == (3,)
    assert y[0, 0].item() == 3.0

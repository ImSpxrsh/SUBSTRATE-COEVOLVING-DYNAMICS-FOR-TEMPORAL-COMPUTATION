# Substrate Coevolving Dynamics for Temporal Computation

Research code for a coupled dynamical system where a latent state **x(t)** and a
computational substrate **Θ(t)** co-evolve. The substrate is not a fixed parameter —
it is encoded from the input at t=0 and updated through differentiable equations at
every forward pass.

## Install

```bash
pip install -r requirements.txt
```

## Quick Checks

```bash
pytest tests/unit/test_projection.py -v
pytest tests/integration/test_gradients.py -v
python experiments/run_synthetic.py --smoke --task delayed_copy
python experiments/run_ablations.py --smoke --task delayed_copy
python experiments/run_benchmark.py --smoke --dataset synthetic --epochs 1 --output outputs/smoke.csv
```

## Paper Experiments

### Multi-seed synthetic comparison (produces LaTeX table + significance stars)

```bash
# Smoke test (~2 min on M-series Mac)
python experiments/run_full_comparison.py --smoke

# Paper-quality (3 seeds × 4 tasks × expanded model zoo, ~1–2 hrs)
python experiments/run_full_comparison.py --epochs 150 --seeds 3 \
  --output-dir outputs/full_comparison
```

Output: `outputs/full_comparison/table_synthetic.tex` — drop directly into the paper.
Includes paired t-tests (SCD vs each baseline) with `*`/`**`/`***` significance stars.
Also trains **SCD-small** (~3.4K params, matched to VanillaRNN) for fairness.
The comparison suite includes GRU, LSTM, NLinear, DLinear, causal Transformer,
PatchTST-style, Informer-style, TimesNet-style, TCN, S4D, gated SSM, LTC,
Neural ODE, Neural CDE, reservoir, plastic-network, and EvolveGCN baselines.

### Single-dataset benchmark with all figures

```bash
python experiments/run_benchmark.py \
  --dataset synthetic --synthetic-task regime_switch \
  --num-samples 512 --seq-len 80 --epochs 100 \
  --models scd,ablations,baselines \
  --output outputs/regime_switch.csv

python experiments/visualize_results.py \
  --input outputs/regime_switch.csv --show
```

`--models baselines` runs the full baseline zoo. You can also target individual
models, for example `--models scd,tcn,gatedssm,transformer`.

The ablation suite includes frozen substrate, frozen feedback, no projection,
no diffusion, no nonlocal interaction, no structured correction, random
substrate updates, and a separately trained fixed learned substrate model.

Each benchmark run saves four sidecar files alongside the CSV:
- `.history.json` — per-epoch train loss + val MSE for every model
- `.substrates.npz` — SCD substrate trajectory for one test sample (used for heatmaps)
- `.params.json` — parameter counts for all models
- `.config.json` — full hyperparameter config for exact reproducibility

The visualizer produces 11 figures automatically:
1. **Dashboard** — 2×2 paper-ready grid (MSE bar, motion bar, scatter, loss curves)
2. MSE bar chart with best highlighted
3. MSE vs Substrate Motion scatter
4. Multi-metric grouped bars (MSE / MAE / RMSE)
5. **Metric score heatmap** — normalized score matrix across all available metrics
6. Substrate motion bar
7. Learning curves (train loss + val MSE per epoch)
8. **Substrate heatmaps** — Θ snapshots at t=0, T/4, T/2, 3T/4, T−1
9. **Substrate motion over time** — ||ΔΘ||_F per step
10. **Parameter efficiency** — log-scale params vs MSE scatter
11. **Runtime-quality tradeoff** — seconds vs MSE with parameter-scaled markers

### Multi-task summary figure

```bash
python experiments/visualize_results.py \
  --input outputs/delayed_copy.csv \
  --compare outputs/regime_switch.csv outputs/lorenz_results.csv \
  --show
```

## Datasets

### Synthetic (no download needed)

| Task | Description |
|------|-------------|
| `delayed_copy` | y_t = u_{t−delay} |
| `delayed_sum` | y_t = Σ u_{t−delay,d} |
| `regime_switch` | Random-switch identity→negation dynamics |
| `irregular_delayed_copy` | Delayed copy with non-uniform timestamps |

```bash
python experiments/run_benchmark.py --dataset synthetic --synthetic-task regime_switch \
  --num-samples 512 --seq-len 80 --epochs 100
```

### Lorenz-63 (no download needed)

Chaotic attractor — generated on the fly with RK4 integration.

```bash
python experiments/run_benchmark.py --dataset lorenz \
  --num-samples 1000 --seq-len 50 --epochs 100 \
  --output outputs/lorenz_results.csv
```

### ETT (Electricity Transformer Temperature)

Download from https://github.com/zhouhaoyi/ETDataset and place under `data/ett/`.

```bash
python experiments/run_benchmark.py --dataset ett-h1 \
  --data data/ett/ETTh1.csv --seq-len 96 --epochs 50 \
  --output outputs/eth1_results.csv
```

Variants: `ett-h1`, `ett-h2`, `ett-m1`, `ett-m2`

### UCR / UEA Time-Series Classification

Download any dataset from https://www.timeseriesclassification.com and place under
`data/uea/<DatasetName>/` as `<Name>_TRAIN.ts` + `<Name>_TEST.ts`,
`<Name>_TRAIN.arff` + `<Name>_TEST.arff`, or a preconverted `<Name>.npz`.

```bash
python experiments/run_benchmark.py --dataset japanese-vowels \
  --root data/uea/JapaneseVowels --epochs 50 \
  --output outputs/japanese_vowels_results.csv

# Any UEA dataset:
python experiments/run_benchmark.py --dataset uea \
  --root data/uea/CharacterTrajectories --uea-name CharacterTrajectories \
  --epochs 50 --output outputs/char_traj_results.csv
```

### PhysioNet 2012

```bash
python experiments/run_benchmark.py --dataset physionet2012 \
  --root data/physionet2012 --split a --epochs 30 \
  --output outputs/physionet_results.csv
```

### METR-LA / PEMS-BAY

```bash
python experiments/run_benchmark.py --dataset metr-la \
  --data data/traffic/metr-la.h5 --epochs 20 \
  --output outputs/metr_la_results.csv
```

### Generic CSV / NPZ / Monash TSF

Use these loaders for new datasets without writing a custom class.

```bash
# Long CSV table, optionally with multiple grouped series.
python experiments/run_benchmark.py --dataset csv \
  --data data/custom/panel.csv \
  --input-cols load,temp,humidity --target-cols load \
  --group-col meter_id --time-col timestamp \
  --seq-len 96 --forecast-horizon 1 --stride 4 \
  --epochs 50 --output outputs/custom_csv.csv

# Generic NPZ arrays: X/y, u/y, or X_train/y_train + X_test/y_test.
python experiments/run_benchmark.py --dataset npz \
  --data data/custom/sequences.npz --npz-split all \
  --epochs 50 --output outputs/custom_npz.csv

# Monash Time Series Forecasting Repository .tsf files.
python experiments/run_benchmark.py --dataset tsf \
  --data data/monash/electricity_weekly.tsf \
  --seq-len 96 --stride 8 --epochs 50 \
  --output outputs/monash_tsf.csv
```

Useful research controls:

```bash
python experiments/run_benchmark.py --dataset synthetic \
  --projection-mode spd --update-mode combined \
  --readout-mode state_and_substrate --substrate-init-mode full \
  --num-workers 4 --deterministic --save-models
```

See `docs/literature_positioning.md` for the related-work map and the empirical
claims the ablation suite is designed to support.

## Memory & Hardware

Designed to run on a 16 GB MacBook (M-series). Key flags:

| Flag | Effect |
|------|--------|
| `--low-memory` | Caps num_nodes=16, state_dim=16, hidden_dim=32, batch_size=4 |
| `--device mps` | Force Apple Silicon GPU (auto-detected by default) |
| `--patience 10` | Tighter early stopping to reduce wall time |

Mixed precision (bfloat16 on MPS, float16 on CUDA) and gradient checkpointing
(auto-enabled for sequences > 20 steps) are on by default.

## Reproducibility

Every `run_benchmark.py` run saves a `.config.json` sidecar with all hyperparameters,
a `.history.json` with per-epoch loss curves, and a `outputs/splits/<dataset>_seed<N>.json`
with the exact train/val/test indices. To reproduce a run exactly:

```bash
python experiments/run_benchmark.py \
  --split-file outputs/splits/synthetic_delayed_copy_seed0.json \
  --seed 0 --epochs 100 ...
```

## Code Layout

```
src/
├── model/          SCD model (encoder, state_flow, substrate_update, projection, readout)
├── baselines/      GRU/LSTM, linear TS, PatchTST/Informer/TimesNet, TCN/S4D/SSM, ODE/CDE, reservoir, plastic, EvolveGCN
├── data/           synthetic, lorenz, ett, uea, physionet, traffic, pathfinder, csv/npz/tsf
├── training/       Trainer (mixed precision, cosine LR, early stopping, grad accumulation)
├── evaluation/     metrics, ablations (FrozenSubstrate, FrozenFeedback, NoProjection)
└── utils/          math_utils (spd_project, normalized_laplacian, substrate_motion)

experiments/
├── run_full_comparison.py   Multi-seed paper table with significance tests
├── run_benchmark.py         Universal harness for any dataset
├── visualize_results.py     11-figure suite from any benchmark CSV
├── run_synthetic.py         Quick single-task SCD run
├── run_ablations.py         Ablation study on trained SCD
├── plot_substrate_motion.py Per-step ||ΔΘ||_F across tasks
└── aggregate_results.py     Combine multi-seed CSVs → mean ± std
```

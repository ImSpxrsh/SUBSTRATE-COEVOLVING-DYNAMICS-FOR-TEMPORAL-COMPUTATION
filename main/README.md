# Substrate Coevolution

Research code for a coupled dynamical system in which a latent state `x(t)` and a computational substrate `Theta(t)` co-evolve.

The substrate is not a fixed parameter. It is encoded into `Theta(0)` and recomputed through differentiable update equations at every forward pass.

## Quick Checks

```bash
pytest tests/unit/test_projection.py -v
pytest tests/integration/test_gradients.py -v
python experiments/run_synthetic.py --smoke --task delayed_copy
python experiments/run_synthetic.py --smoke --task delayed_copy --irregular
python experiments/run_ablations.py --smoke --task delayed_copy
python experiments/run_baselines.py --smoke --task delayed_copy
python experiments/run_benchmark.py --smoke --dataset synthetic --epochs 1 --output outputs/synthetic_smoke.csv
```

## Real Dataset Loaders

PhysioNet 2012:

```bash
python experiments/run_physionet.py --root /path/to/challenge-2012 --split a
```

Expected layout is `set-a/*.txt` plus `Outcomes-a.txt`. Records are parsed from
`Time,Parameter,Value`, binned into hourly sequences, forward-filled, and paired
with repeated mortality targets.

METR-LA / PEMS-BAY:

```bash
python experiments/run_metr_la.py --data /path/to/metr-la.npz
python experiments/run_pems_bay.py --data /path/to/pems-bay.npz
python experiments/run_traffic.py --dataset metr-la --data /path/to/metr-la.h5
```

Traffic files may be `.npz`, numeric `.csv`, or DCRNN-style `.h5` when
`pandas`/`tables` are installed. The loader creates sliding windows for
forecasting with `--history-len` and `--horizon`.

Benchmark CSV:

```bash
python experiments/run_benchmark.py --dataset metr-la --data data/traffic/metr-la.h5 --epochs 5 --output outputs/metr_la_results.csv
python experiments/run_benchmark.py --dataset pems-bay --data data/traffic/pems-bay.h5 --epochs 5 --output outputs/pems_bay_results.csv
python experiments/run_benchmark.py --dataset physionet2012 --root data/physionet2012 --split a --epochs 5 --output outputs/physionet_a_results.csv
```

The benchmark runner trains SCD and baselines, evaluates frozen-substrate,
frozen-feedback, and no-projection ablations using the trained SCD weights, and
writes a table with MSE/MAE/RMSE, task-specific classification metrics, and
substrate motion.

For paper-style runs, use fixed split files and multiple seeds:

```bash
for seed in 0 1 2; do
  python experiments/run_benchmark.py \
    --dataset metr-la \
    --data data/traffic/metr-la.h5 \
    --epochs 20 \
    --seed $seed \
    --split-file outputs/splits/metr_la_seed${seed}.json \
    --output outputs/metr_la_seed${seed}.csv
done

python experiments/aggregate_results.py outputs/metr_la_seed*.csv \
  --output outputs/metr_la_aggregate.csv \
  --markdown outputs/metr_la_aggregate.md

python experiments/plot_results.py \
  --input outputs/metr_la_seed0.csv \
  --metric mse \
  --split test \
  --output outputs/plots/metr_la_mse.png
```

Pathfinder / LRA-style:

```bash
python experiments/run_pathfinder.py --root /path/to/pathfinder.npz
python experiments/run_pathfinder.py --root /path/to/images --manifest metadata.csv
```

The `.npz` form expects `images`/`labels` or `x`/`y`. Manifest mode expects CSV
columns `path,label`; image loading uses Pillow.

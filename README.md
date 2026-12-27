<h1 align="center">Substrate-Coevolving Dynamics for Temporal Computation</h1>

<p align="center">A Coupled Flow-Geometry Framework</p>

<p align="center">Sparsh Roy and Ryan Gomez</p>

<p align="center">
  <a href="https://imspxrsh.github.io/SUBSTRATE-COEVOLVING-DYNAMICS-FOR-TEMPORAL-COMPUTATION/">Website and interactive playground</a>,
  <a href="main/README.md">Full documentation</a>
</p>

In most sequence models, the weights that route information are fixed after training. Substrate-Coevolving Dynamics (SCD)
makes that routing medium part of the state. A latent state *x(t)* flows over a substrate *Θ(t)*, a matrix encoded from
the input at the start of the sequence, and the two update each other at every step.

| Component | Role |
|---|---|
| Encoder | A GRU over the first inputs produces *x(0)* and *Θ(0)* |
| State flow | Local drive, interaction between nodes weighted by *Θ*, and diffusion on a graph built from *Θ* |
| Substrate update | Reinforcement from the current state, decay, and a learned correction |
| Projection | Returns *Θ* to a chosen space: symmetric, positive definite, row-stochastic or sparse |
| Readout | Predicts the output from the state and a summary of *Θ* |

## Status

This is research code in progress. The one stored result, in [`main/paper_table.md`](main/paper_table.md), is a single
run on one synthetic regression task (seed 23, 60 epochs). It shows no benefit from the moving substrate.

| Model | Test MSE |
|---|---|
| Vanilla RNN | 0.789 |
| Neural ODE | 0.844 |
| SCD, frozen substrate | 0.852 |
| SCD | 0.853 |
| EvolveGCN | 0.862 |
| Neural CDE | 0.864 |
| Plastic network | 0.869 |
| Reservoir | 0.873 |

The multi-seed comparison across four tasks and 18 baselines is implemented in `run_full_comparison.py`. Its results are
not in the repository yet.

## Quick start

Requires Python 3.10 or later. All commands run from `main/`.

```bash
git clone https://github.com/ImSpxrsh/SUBSTRATE-COEVOLVING-DYNAMICS-FOR-TEMPORAL-COMPUTATION.git
cd SUBSTRATE-COEVOLVING-DYNAMICS-FOR-TEMPORAL-COMPUTATION/main
pip install -r requirements.txt
pytest
python experiments/run_synthetic.py --smoke --task delayed_copy
```

The full comparison uses 3 seeds and takes about one to two hours:

```bash
python experiments/run_full_comparison.py --epochs 150 --seeds 3 --output-dir outputs/full_comparison
```

## What is included

- **Baselines.** Recurrent, linear, attention, convolutional, state-space, continuous-time and adaptive-weight models.
- **Ablations.** Frozen substrate, frozen feedback, no projection, no diffusion, no interaction between nodes, no learned
  correction, random updates, and a fixed learned substrate.
- **Data.** Synthetic delay and regime-switching tasks and Lorenz-63 need no download. Loaders are provided for ETT,
  UCR/UEA, PhysioNet 2012, METR-LA, PEMS-BAY, Pathfinder, and generic CSV, NPZ and TSF files.

## Repository

```
main/
  src/model/        encoder, state flow, substrate update, projection and readout
  src/baselines/    comparison models
  src/data/         synthetic tasks and dataset loaders
  src/training/     training loop, losses and regularizers
  src/evaluation/   metrics, ablations and substrate analysis
  experiments/      benchmark, comparison and figure scripts
  configs/          experiment configurations
  docs/             related work
  tests/            unit and integration tests
site/               project website
```

[`main/README.md`](main/README.md) documents every dataset, option and figure.
[`main/docs/literature_positioning.md`](main/docs/literature_positioning.md) covers related work.

## Citation

No paper is available yet. To cite the code:

```bibtex
@misc{roy2026substrate,
  title = {Substrate-Coevolving Dynamics for Temporal Computation: A Coupled Flow-Geometry Framework},
  author = {Roy, Sparsh and Gomez, Ryan},
  year = {2026},
  howpublished = {\url{https://github.com/ImSpxrsh/SUBSTRATE-COEVOLVING-DYNAMICS-FOR-TEMPORAL-COMPUTATION}}
}
```

## License

Code is released under the [MIT License](LICENSE).

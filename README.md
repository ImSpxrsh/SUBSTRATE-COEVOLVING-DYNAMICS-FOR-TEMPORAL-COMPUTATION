<p align="center">
  <a href="https://ssrn.com/abstract=6892259"><img src="https://cdn.ssrn.com/ssrn-global-header/11589acb53bc518aa22929bf19add113.svg" alt="SSRN" height="64"></a>
</p>

<h1 align="center">Substrate-Coevolving Neural Dynamics: A Diagnostic Study of Self-Modifying Computation</h1>

<p align="center">Sparsh Roy, Ryan Gomez and Sanjay Roy</p>

<p align="center">
  <a href="https://ssrn.com/abstract=6892259">Preprint on SSRN</a>,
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

## Findings

The paper studies how the model behaves on synthetic memory tasks. It does not aim for the lowest error.

- **Motion can help.** The default smoothness penalties nearly freeze the substrate. Removing them lets it move and lowers
  the error on a delayed-copy task from 0.554 to 0.012 (one seed).
- **Motion is not enough.** On a task that requires detecting a trigger and holding the new regime, SCD stays close to
  always predicting zero, while a GRU learns the task. The trigger reaches the substrate, but the update does not learn to
  write, keep and reset the regime.
- **Comparison.** SCD improves on reservoirs, plastic networks and EvolveGCN. Neural ODE, GRU, LSTM, Transformer and TCN
  reach much lower error on the same tasks.

These results point to gated or latch-like substrate updates as the next step.

[`main/paper_table.md`](main/paper_table.md) stores a separate early run on one synthetic regression task (seed 23, 60
epochs). SCD reaches a test error of 0.853 there, against 0.789 for a vanilla RNN and 0.852 with the substrate frozen.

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

```bibtex
@misc{roy2026substrate,
  title = {Substrate-Coevolving Neural Dynamics: A Diagnostic Study of Self-Modifying Computation},
  author = {Roy, Sparsh and Gomez, Ryan and Roy, Sanjay},
  year = {2026},
  howpublished = {SSRN preprint 6892259},
  doi = {10.2139/ssrn.6892259},
  url = {https://ssrn.com/abstract=6892259}
}
```

## License

Code is released under the [MIT License](LICENSE).

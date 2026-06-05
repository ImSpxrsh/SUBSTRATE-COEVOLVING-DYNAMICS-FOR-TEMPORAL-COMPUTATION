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
```

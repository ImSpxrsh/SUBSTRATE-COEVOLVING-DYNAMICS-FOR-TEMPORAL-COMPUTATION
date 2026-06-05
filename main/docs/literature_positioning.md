# Literature Positioning

This project studies a coupled system where latent state `x(t)` and an explicit
computational substrate `Theta(t)` co-evolve. The closest prior work can be
grouped into six areas.

## Continuous-Time Sequence Models

Neural ODEs and Neural CDEs model hidden trajectories in continuous time. They
are important baselines for irregularly sampled data, but the interaction medium
is usually fixed in model parameters rather than represented as a constrained
state variable that evolves during each forward pass.

Representative references:
- Neural ODEs: https://arxiv.org/abs/1806.07366
- Neural CDEs: https://arxiv.org/abs/2005.08926

SCD comparison point: keep NeuralODE/NeuralCDE baselines, then show that
co-evolving `Theta(t)` improves tasks where the effective computation graph
changes over time.

## Liquid and Adaptive Continuous-Time Networks

Liquid Time-Constant networks adapt the state dynamics continuously and are a
strong reference for stable continuous-time sequence processing.

Representative reference:
- Liquid Time-Constant Networks: https://arxiv.org/abs/2006.04439

SCD comparison point: LTC adapts hidden dynamics; SCD separately evolves a
projected substrate and exposes motion/structure diagnostics for that substrate.

## Fast Weights, Plasticity, and Hypernetworks

Fast-weight and plastic networks dynamically update weights or memory-like
quantities during sequence processing. Hypernetworks generate weights from
another network.

Representative references:
- Fast Weights: https://www.cs.toronto.edu/~hinton/absps/FastWeights.pdf
- Using Fast Weights to Attend to the Recent Past: https://arxiv.org/abs/1610.06258
- Differentiable Plasticity: https://arxiv.org/abs/1804.02464
- HyperNetworks: https://arxiv.org/abs/1609.09106
- Linear Transformers as Fast Weight Programmers: https://arxiv.org/abs/2102.11174

SCD comparison point: `Theta(t)` is not just a generated parameter tensor; it is
a stateful substrate governed by a differentiable update equation and projected
onto admissible spaces such as symmetric, SPD, normalized, or sparse matrices.

## Dynamic Graph Neural Networks

Dynamic graph methods learn or update graph structure over time, especially for
traffic forecasting and temporal relational data.

Representative references:
- EvolveGCN: https://arxiv.org/abs/1902.10191
- Graph WaveNet: https://arxiv.org/abs/1906.00121
- Dynamic Graph Learning Neural Networks: https://arxiv.org/abs/2112.03273
- TimeGNN: https://arxiv.org/abs/2307.14680

SCD comparison point: dynamic graph models typically evolve graphs over observed
variables. SCD evolves a latent computational substrate that mediates state flow
inside the model, and this substrate can be analyzed independently.

## State-Space and Forecasting Baselines

Modern time-series papers often require comparison to simple linear baselines,
patch Transformers, efficient Transformers, period-discovery models, and
structured state-space models.

Representative references:
- DLinear/NLinear: https://arxiv.org/abs/2205.13504
- PatchTST: https://arxiv.org/abs/2211.14730
- Informer: https://arxiv.org/abs/2012.07436
- TimesNet: https://arxiv.org/abs/2210.02186
- S4: https://arxiv.org/abs/2111.00396
- Mamba: https://arxiv.org/abs/2312.00752

SCD comparison point: these models are strong sequence processors, but they do
not expose an explicit co-evolving substrate with projection and substrate-motion
diagnostics. The benchmark suite includes DLinear, NLinear, PatchTST-style,
Informer-style, TimesNet-style, S4D, and gated SSM baselines.

## Ablation Claims To Support

The central empirical claim should not be only "SCD has low MSE." It should be:

1. Input-conditioned initial substrate helps.
2. Online substrate updates help beyond the initial substrate.
3. Projection matters for stable substrate evolution.
4. Diffusion, nonlocal interaction, and structured correction each contribute.
5. Random substrate motion is not enough; learned coupled motion matters.
6. SCD is competitive with strong forecasting baselines at comparable parameter
   and runtime budgets.

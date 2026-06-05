import torch

from src.baselines import (
    EvolveGCNBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    VanillaRNNBaseline,
)


def test_baselines_forward_shapes():
    u = torch.randn(2, 6, 4)
    timestamps = torch.arange(6).float().unsqueeze(0).expand(2, -1)
    baselines = [
        VanillaRNNBaseline(4, 3, hidden_dim=8),
        NeuralODEBaseline(4, 3, hidden_dim=8),
        NeuralCDEBaseline(4, 3, hidden_dim=8),
        ReservoirBaseline(4, 3, hidden_dim=8),
        PlasticNetworkBaseline(4, 3, hidden_dim=8),
        EvolveGCNBaseline(4, 3, num_nodes=5, hidden_dim=8),
    ]
    for model in baselines:
        out = model(u, timestamps)
        assert out["predictions"].shape == (2, 6, 3)


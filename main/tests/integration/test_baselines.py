import torch

from src.baselines import (
    EvolveGCNBaseline,
    GatedSSMBaseline,
    NeuralCDEBaseline,
    NeuralODEBaseline,
    PlasticNetworkBaseline,
    ReservoirBaseline,
    TemporalConvNetBaseline,
    VanillaRNNBaseline,
)


def test_baselines_forward_shapes():
    u = torch.randn(2, 6, 4)
    timestamps = torch.arange(6).float().unsqueeze(0).expand(2, -1)
    baselines = [
        VanillaRNNBaseline(4, 3, hidden_dim=8),
        NeuralODEBaseline(4, 3, hidden_dim=8),
        NeuralCDEBaseline(4, 3, hidden_dim=8),
        TemporalConvNetBaseline(4, 3, hidden_dim=8, num_layers=2),
        GatedSSMBaseline(4, 3, hidden_dim=8, num_layers=2),
        ReservoirBaseline(4, 3, hidden_dim=8),
        PlasticNetworkBaseline(4, 3, hidden_dim=8),
        EvolveGCNBaseline(4, 3, num_nodes=5, hidden_dim=8),
    ]
    for model in baselines:
        out = model(u, timestamps)
        assert out["predictions"].shape == (2, 6, 3)


def test_causal_baselines_ignore_future_inputs():
    torch.manual_seed(0)
    timestamps = torch.arange(8).float().unsqueeze(0)
    u_a = torch.randn(1, 8, 4)
    u_b = u_a.clone()
    u_b[:, 5:] = torch.randn_like(u_b[:, 5:]) * 10.0
    baselines = [
        TemporalConvNetBaseline(4, 3, hidden_dim=8, num_layers=3, dropout=0.0),
        GatedSSMBaseline(4, 3, hidden_dim=8, num_layers=2, dropout=0.0),
    ]
    for model in baselines:
        model.eval()
        out_a = model(u_a, timestamps)["predictions"]
        out_b = model(u_b, timestamps)["predictions"]
        assert torch.allclose(out_a[:, :5], out_b[:, :5], atol=1.0e-6)

"""Small EvolveGCN-style baseline."""

from __future__ import annotations

import torch
from torch import Tensor, nn


class EvolveGCNBaseline(nn.Module):
    """Dynamic adjacency baseline with recurrently evolving graph weights."""

    def __init__(self, input_dim: int, output_dim: int, num_nodes: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_nodes = num_nodes
        self.node_encoder = nn.Linear(input_dim, hidden_dim)
        self.adj_gru = nn.GRUCell(hidden_dim, num_nodes * num_nodes)
        self.readout = nn.Linear(hidden_dim, output_dim)

    def forward(self, u: Tensor, timestamps: Tensor | None = None) -> dict[str, Tensor]:
        assert u.ndim == 3, f"Expected u shape (B,T,d_u), got {u.shape}"
        batch_size, num_steps, input_dim = u.shape
        assert input_dim == self.input_dim
        adj_state = torch.zeros(batch_size, self.num_nodes * self.num_nodes, device=u.device, dtype=u.dtype)
        node_state = torch.zeros(batch_size, self.num_nodes, self.node_encoder.out_features, device=u.device, dtype=u.dtype)
        states = []
        substrates = []
        predictions = []
        for step in range(num_steps):
            encoded = torch.tanh(self.node_encoder(u[:, step])).unsqueeze(1).expand(
                batch_size, self.num_nodes, -1
            )  # (B,n,H)
            graph_summary = encoded.mean(dim=1)  # (B,H)
            adj_state = self.adj_gru(graph_summary, adj_state)  # (B,n*n)
            adjacency = torch.softmax(adj_state.reshape(batch_size, self.num_nodes, self.num_nodes), dim=-1)
            node_state = torch.tanh(encoded + torch.einsum("bij,bjh->bih", adjacency, node_state))
            states.append(node_state)
            substrates.append(adjacency)
            predictions.append(self.readout(node_state.mean(dim=1)))
        return {
            "states": torch.stack(states, dim=1),
            "substrates": torch.stack(substrates, dim=1),
            "predictions": torch.stack(predictions, dim=1),
        }

"""Baseline models."""

from .evolve_gcn import EvolveGCNBaseline
from .neural_cde import NeuralCDEBaseline
from .neural_ode import NeuralODEBaseline
from .plastic_network import PlasticNetworkBaseline
from .reservoir import ReservoirBaseline
from .vanilla_rnn import VanillaRNNBaseline

__all__ = [
    "EvolveGCNBaseline",
    "NeuralCDEBaseline",
    "NeuralODEBaseline",
    "PlasticNetworkBaseline",
    "ReservoirBaseline",
    "VanillaRNNBaseline",
]

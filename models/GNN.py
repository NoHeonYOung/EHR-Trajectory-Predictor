"""
General GNN Module
"""

import torch
from torch import nn


class GNN(nn.Module):
    def __init__(self,
                 in_dim,
                 hidden_dim,
                 n_layers,
                 activation,
                 dropout,
                 tasks,
                 temporal_dim: int = 0):
        super().__init__()

        self.n_layers = n_layers
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.activation = activation
        self.dor = dropout
        self.dropout = nn.Dropout(p=dropout)

        self.tasks = tasks
        self.temporal_dim = temporal_dim

        self.layers = self.get_layers()

        self.out = nn.ModuleDict()
        for t in tasks:
            if t in ("task_a", "task_b"):
                self.out[t] = nn.Linear(hidden_dim + temporal_dim, 2)
            else:
                raise ValueError(f"Unknown task: {t}")

        self.embeddings = None

    def get_layers(self):
        raise NotImplementedError

    def get_logit(self, g, h=None):
        raise NotImplementedError

    def set_embeddings(self, emb):
        self.embeddings = emb

"""Factorization-machine supported neural network (Zhang et al., ECIR 2016)."""

import torch
from torch import nn

from ...basic.layers import MLP, EmbeddingLayer


class FNN(nn.Module):
    """Score concatenated feature embeddings and dense values with an MLP.

    Args:
        features (list): Input feature definitions. To start from a trained FM,
            give each sparse feature a Pretrained initializer with freeze=False.
        mlp_params (dict): Hidden dimensions, activation and dropout for the MLP.
    """

    def __init__(self, features, mlp_params):
        super().__init__()
        self.features = features
        self.embedding = EmbeddingLayer(features)
        input_dim = sum(feature.embed_dim for feature in features)
        self.mlp = MLP(input_dim, **mlp_params)

    def forward(self, x):
        inputs = self.embedding(x, self.features, squeeze_dim=True)
        return torch.sigmoid(self.mlp(inputs).squeeze(1))

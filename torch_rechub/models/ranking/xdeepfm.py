"""xDeepFM: Combining Explicit and Implicit Feature Interactions (KDD 2018)."""

import torch
from torch import nn

from ...basic.layers import CIN, MLP, EmbeddingLayer, FeatureLinear


class xDeepFM(nn.Module):
    """Combine a compressed interaction network, a deep network and a linear term.

    Args:
        sparse_features (list): Categorical fields with the same embedding dimension.
        dense_features (list): Numeric fields. Pass an empty list for sparse-only inputs.
        mlp_params (dict): Parameters for the deep network.
        cin_size (list or tuple): CIN channel widths. Use even widths before the last layer.
    """

    def __init__(self, sparse_features, dense_features, mlp_params, cin_size=(16, 16)):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        features = sparse_features + dense_features
        self.embedding = EmbeddingLayer(features)
        self.linear = FeatureLinear(features)
        self.cin = CIN(len(sparse_features), cin_size)
        self.mlp = MLP(sum(f.embed_dim for f in features), **mlp_params)

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features)
        deep_input = sparse_emb.flatten(start_dim=1)
        if self.dense_features:
            dense = self.embedding(x, self.dense_features, squeeze_dim=True)
            deep_input = torch.cat([deep_input, dense], dim=1)
        logit = self.linear(x) + self.cin(sparse_emb) + self.mlp(deep_input)
        return torch.sigmoid(logit.squeeze(1))

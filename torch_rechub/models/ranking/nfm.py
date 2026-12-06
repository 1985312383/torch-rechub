"""Neural Factorization Machines for Sparse Predictive Analytics (SIGIR 2017)."""

import torch
from torch import nn

from ...basic.layers import FM, MLP, EmbeddingLayer, FeatureLinear


class NFM(nn.Module):
    """Neural Factorization Machine for CTR prediction.

    Args:
        sparse_features (list): Categorical fields with the same embedding dimension.
        dense_features (list): Numeric fields. Pass an empty list for sparse-only inputs.
        mlp_params (dict): Parameters for the MLP on the bi-interaction vector.
    """

    def __init__(self, sparse_features, dense_features, mlp_params):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        features = sparse_features + dense_features
        self.embedding = EmbeddingLayer(features)
        self.linear = FeatureLinear(features)
        self.fm = FM(reduce_sum=False)
        self.mlp = MLP(sparse_features[0].embed_dim + sum(f.embed_dim for f in dense_features), **mlp_params)

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features)
        interaction = self.fm(sparse_emb)  # [batch_size, embed_dim]
        if self.dense_features:
            dense = self.embedding(x, self.dense_features, squeeze_dim=True)
            interaction = torch.cat([interaction, dense], dim=1)
        return torch.sigmoid((self.linear(x) + self.mlp(interaction)).squeeze(1))

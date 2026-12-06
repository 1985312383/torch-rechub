"""Product-based Neural Networks for User Response Prediction (ICDM 2016)."""

import torch
from torch import nn

from ...basic.layers import MLP, EmbeddingLayer


class PNN(nn.Module):
    """Inner-product PNN for CTR prediction.

    Args:
        sparse_features (list): Categorical fields with the same embedding dimension.
        dense_features (list): Numeric fields. Pass an empty list for sparse-only inputs.
        mlp_params (dict): Parameters for the network on embeddings and field products.
    """

    def __init__(self, sparse_features, dense_features, mlp_params):
        super().__init__()
        self.sparse_features = sparse_features
        self.dense_features = dense_features
        features = sparse_features + dense_features
        self.embedding = EmbeddingLayer(features)
        num_fields = len(sparse_features)
        self.register_buffer("field_pairs", torch.triu_indices(num_fields, num_fields, offset=1), persistent=False)
        self.mlp = MLP(sum(f.embed_dim for f in features) + self.field_pairs.shape[1], **mlp_params)

    def forward(self, x):
        sparse_emb = self.embedding(x, self.sparse_features)
        inner_products = torch.bmm(sparse_emb, sparse_emb.transpose(1, 2))
        # Keep one score per distinct field pair in the upper triangle.
        pair_scores = inner_products[:, self.field_pairs[0], self.field_pairs[1]]
        inputs = [sparse_emb.flatten(start_dim=1), pair_scores]
        if self.dense_features:
            inputs.append(self.embedding(x, self.dense_features, squeeze_dim=True))
        return torch.sigmoid(self.mlp(torch.cat(inputs, dim=1)).squeeze(1))

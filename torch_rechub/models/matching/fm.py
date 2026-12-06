"""Two-tower FM for retrieval, following the DeepMatch implementation.

Reference: https://github.com/shenweichen/DeepMatch/blob/master/deepmatch/models/fm.py
"""
import torch
import torch.nn.functional as F

from ...basic.features import DenseFeature, SequenceFeature
from ...basic.layers import EmbeddingLayer


class FM(torch.nn.Module):
    """Sum field embeddings in each tower and score the pair by cosine similarity.

    Args:
        user_features: User sparse features and mean- or sum-pooled sequences.
        item_features: Item features with the same embedding dimension as the user fields.
        temperature: Positive divisor for point-wise and in-batch logits.
    """

    def __init__(self, user_features, item_features, temperature=1.0):
        super().__init__()
        features = user_features + item_features
        if not user_features or not item_features or len({feature.embed_dim for feature in features}) != 1:
            raise ValueError("FM needs at least one feature per tower, all with the same embed_dim.")
        for feature in features:
            if isinstance(feature, DenseFeature) or (isinstance(feature, SequenceFeature) and feature.pooling == "concat"):
                raise ValueError("FM supports sparse features and mean- or sum-pooled sequences.")
        if not 0 < temperature < float("inf"):
            raise ValueError("temperature must be finite and greater than zero.")
        self.user_features = user_features
        self.item_features = item_features
        self.embedding = EmbeddingLayer(features)
        self.temperature = temperature
        self.mode = None

    def forward(self, x):
        if self.mode == "user":
            return self.user_tower(x)
        if self.mode == "item":
            return self.item_tower(x)
        user_embedding = self.user_tower(x)
        item_embedding = self.item_tower(x)
        if self.mode == "in_batch":
            return user_embedding, item_embedding
        score = (user_embedding * item_embedding).sum(dim=1)
        return torch.sigmoid(score / self.temperature)

    def user_tower(self, x):
        return F.normalize(self.embedding(x, self.user_features).sum(dim=1), dim=1)

    def item_tower(self, x):
        return F.normalize(self.embedding(x, self.item_features).sum(dim=1), dim=1)

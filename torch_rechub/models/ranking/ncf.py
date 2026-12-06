"""Neural collaborative filtering (He et al., WWW 2017)."""

from copy import copy

import torch
from torch import nn

from ...basic.layers import MLP, EmbeddingLayer


class NCF(nn.Module):
    """Score user-item pairs with the GMF and MLP branches of NeuMF.

    Args:
        user_features (list): User features, typically a user ID.
        item_features (list): Item features, typically an item ID. Their combined
            embedding width must match the user width for elementwise multiplication.
        mlp_params (dict): Hidden dimensions, activation and dropout for the MLP branch.
    """

    def __init__(self, user_features, item_features, mlp_params):
        super().__init__()
        self.user_features = user_features
        self.item_features = item_features
        user_dim = sum(feature.embed_dim for feature in user_features)
        item_dim = sum(feature.embed_dim for feature in item_features)
        if user_dim != item_dim:
            raise ValueError("NCF needs the same total embedding width for user and item features.")

        features = user_features + item_features
        # Feature objects cache their embeddings. Give GMF fresh tables even when
        # the caller has already used these features in another model.
        gmf_features = [copy(feature) for feature in features]
        for feature in gmf_features:
            if hasattr(feature, "embed"):
                del feature.embed
        self.gmf_embedding = EmbeddingLayer(gmf_features)
        self.mlp_embedding = EmbeddingLayer(features)

        input_dim = user_dim + item_dim
        self.mlp = MLP(input_dim, **dict(mlp_params, output_layer=False))
        hidden_dims = mlp_params.get("dims") or [input_dim]
        self.output = nn.Linear(user_dim + hidden_dims[-1], 1)

    def forward(self, x):
        user_gmf = self.gmf_embedding(x, self.user_features, squeeze_dim=True)
        item_gmf = self.gmf_embedding(x, self.item_features, squeeze_dim=True)
        gmf_out = user_gmf * item_gmf

        user_mlp = self.mlp_embedding(x, self.user_features, squeeze_dim=True)
        item_mlp = self.mlp_embedding(x, self.item_features, squeeze_dim=True)
        mlp_out = self.mlp(torch.cat([user_mlp, item_mlp], dim=1))

        logits = self.output(torch.cat([gmf_out, mlp_out], dim=1))
        return torch.sigmoid(logits.squeeze(1))

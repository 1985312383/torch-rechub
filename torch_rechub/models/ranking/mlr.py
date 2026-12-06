"""Mixed logistic regression (Gai et al., 2017)."""

import torch
from torch import nn

from ...basic.layers import FeatureLinear


class MLR(nn.Module):
    """Mix the CTR predictions of linear experts using a learned region gate.

    Args:
        features (list): Feature definitions used by the gate and the experts.
        region_num (int): Number of regions, each with its own logistic model.
    """

    def __init__(self, features, region_num=4):
        super().__init__()
        if region_num < 2:
            raise ValueError("MLR needs at least two regions.")
        self.features = features
        self.region = FeatureLinear(features, output_dim=region_num)
        self.expert = FeatureLinear(features, output_dim=region_num)

    def forward(self, x):
        region_weights = torch.softmax(self.region(x), dim=1)
        expert_scores = torch.sigmoid(self.expert(x))
        return (region_weights * expert_scores).sum(dim=1)

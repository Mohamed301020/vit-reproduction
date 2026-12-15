"""Baseline encoder built from PyTorch's TransformerEncoder."""

from torch import nn


class TorchEncoder(nn.TransformerEncoder):
    def __init__(
        self, dim: int, depth: int, heads: int, mlp_dim: int, dropout: float
    ) -> None:
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            layer_norm_eps=1e-6,
        )
        super().__init__(layer, num_layers=depth, enable_nested_tensor=False)

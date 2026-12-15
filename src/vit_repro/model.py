"""Shared ViT stem and classifier for the two encoder implementations."""

from dataclasses import dataclass

import torch
from torch import nn

from vit_repro.encoders.custom_encoder import CustomEncoder
from vit_repro.encoders.torch_encoder import TorchEncoder


VARIANTS = {
    "b16": {"patch_size": 16, "embed_dim": 768, "depth": 12, "heads": 12, "mlp_dim": 3072},
    "b32": {"patch_size": 32, "embed_dim": 768, "depth": 12, "heads": 12, "mlp_dim": 3072},
    "l16": {"patch_size": 16, "embed_dim": 1024, "depth": 24, "heads": 16, "mlp_dim": 4096},
}


@dataclass(frozen=True)
class ViTConfig:
    image_size: int
    patch_size: int
    embed_dim: int
    depth: int
    heads: int
    mlp_dim: int
    num_classes: int
    encoder_type: str = "torch"
    dropout: float = 0.0

    @classmethod
    def from_dict(cls, data: dict) -> "ViTConfig":
        data = data.copy()
        variant = data.pop("variant", None)
        if variant is not None:
            if variant not in VARIANTS:
                raise ValueError(f"Unknown variant: {variant}")
            data = {**VARIANTS[variant], **data}
        return cls(**data)


class VisionTransformer(nn.Module):
    def __init__(self, config: ViTConfig) -> None:
        super().__init__()
        if config.image_size % config.patch_size:
            raise ValueError("Image size must be divisible by patch size")
        if config.encoder_type not in {"torch", "custom"}:
            raise ValueError("encoder_type must be 'torch' or 'custom'")
        self.config = config
        self.patch_embed = nn.Conv2d(
            3,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        grid = config.image_size // config.patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, grid * grid + 1, config.embed_dim))
        nn.init.normal_(self.pos_embed, std=0.02)
        self.pos_drop = nn.Dropout(config.dropout)

        encoder_class = TorchEncoder if config.encoder_type == "torch" else CustomEncoder
        self.encoder = encoder_class(
            config.embed_dim,
            config.depth,
            config.heads,
            config.mlp_dim,
            config.dropout,
        )
        self.norm = nn.LayerNorm(config.embed_dim, eps=1e-6)
        self.head = nn.Linear(config.embed_dim, config.num_classes)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward_features(self, images: torch.Tensor) -> torch.Tensor:
        size = self.config.image_size
        if images.ndim != 4 or images.shape[1:] != (3, size, size):
            raise ValueError(f"Expected images of shape (batch, 3, {size}, {size})")
        patches = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        tokens = self.pos_drop(torch.cat((cls, patches), dim=1) + self.pos_embed)
        return self.norm(self.encoder(tokens))[:, 0]

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.forward_features(images))

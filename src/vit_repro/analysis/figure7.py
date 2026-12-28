"""The three representation analyses shown in Figure 7 of the ViT paper.

The functions work with this project's trained custom encoder. They analyze
its weights and validation images; they do not reproduce the original ViT-L
weights or JFT/ImageNet data used in the paper.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import isqrt
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vit_repro.encoders.custom_encoder import CustomEncoder
from vit_repro.model import VisionTransformer


@torch.inference_mode()
def patch_embedding_components(
    model: VisionTransformer, count: int = 28
) -> torch.Tensor:
    """Top right principal directions of the centered patch-embedding filters.

    Each returned (3, patch, patch) tensor is a direction in RGB patch space.
    Component signs are arbitrary, as in any PCA.
    """
    weight = model.patch_embed.weight.detach().float()
    filters = weight.flatten(1)
    if not 1 <= count < filters.shape[0]:
        raise ValueError("count must be between 1 and embed_dim - 1")
    centered = filters - filters.mean(dim=0, keepdim=True)
    # The row Gram matrix is much smaller than the RGB patch space for B/32.
    gram = centered @ centered.T
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    values = eigenvalues[-count:].flip(0).clamp_min(1e-12)
    vectors = eigenvectors[:, -count:].flip(1)
    components = (vectors.T @ centered) / values.sqrt().unsqueeze(1)
    return components.reshape(count, *weight.shape[1:]).cpu()


@torch.inference_mode()
def position_embedding_similarity(model: VisionTransformer) -> torch.Tensor:
    """Cosine similarity of all spatial position embeddings (excluding CLS)."""
    positions = model.pos_embed.detach()[0, 1:].float()
    grid = isqrt(positions.shape[0])
    if grid * grid != positions.shape[0]:
        raise ValueError("Position embeddings do not form a square patch grid")
    unit = F.normalize(positions, dim=-1)
    return (unit @ unit.T).cpu()


def mean_distance_from_attention(
    attention: torch.Tensor, patch_distances: torch.Tensor
) -> torch.Tensor:
    """Mean attended pixel distance per image and head, shape (batch, heads).

    CLS has no image coordinates, so it is removed from both the query and key
    axes. The remaining patch-to-patch probabilities are renormalized.
    """
    patches = patch_distances.shape[0]
    if (
        attention.ndim != 4
        or patch_distances.shape != (patches, patches)
        or attention.shape[-2:] != (patches + 1, patches + 1)
    ):
        raise ValueError("Expected attention (B, H, 1+P, 1+P) and distances (P, P)")
    patch_attention = attention[..., 1:, 1:].float()
    patch_attention = patch_attention / patch_attention.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return (patch_attention * patch_distances).sum(dim=-1).mean(dim=-1)


@torch.inference_mode()
def mean_attention_distance(
    model: VisionTransformer,
    batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
    max_images: int = 128,
) -> torch.Tensor:
    """Average attention distance in pixels for each layer and head.

    Images are streamed through the model. QKV hooks recompute the attention
    probabilities and accumulate only (layer, head) sums, not full maps.
    Returns a CPU tensor of shape (depth, heads).
    """
    if model.training:
        raise ValueError("Call model.eval() before measuring attention distance")
    if not isinstance(model.encoder, CustomEncoder):
        raise TypeError("Attention capture requires encoder_type='custom'")
    if max_images < 1:
        raise ValueError("max_images must be positive")

    grid = model.config.image_size // model.config.patch_size
    side = torch.arange(grid, dtype=torch.float32, device=model.pos_embed.device)
    row, col = torch.meshgrid(side, side, indexing="ij")
    coordinates = torch.stack((row.flatten(), col.flatten()), dim=1)
    distances = torch.cdist(coordinates, coordinates) * model.config.patch_size

    blocks = model.encoder.blocks
    sums = torch.zeros(
        len(blocks), model.config.heads, dtype=torch.float64, device=distances.device
    )
    handles = []
    total = 0
    try:
        for layer_number, block in enumerate(blocks):
            attention = block.attn

            def capture_qkv(module: nn.Module, inputs, output, *, index=layer_number, attn=attention):
                batch, tokens, _ = output.shape
                qkv = output.reshape(batch, tokens, 3, attn.heads, attn.head_dim)
                q, k, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                probabilities = ((q @ k.transpose(-2, -1)) * attn.scale).softmax(dim=-1)
                sums[index] += mean_distance_from_attention(probabilities, distances).sum(dim=0).double()

            handles.append(attention.qkv.register_forward_hook(capture_qkv))

        for images, _ in batches:
            remaining = max_images - total
            if remaining <= 0:
                break
            images = images[:remaining].to(distances.device, non_blocking=True)
            if images.shape[0] == 0:
                continue
            model(images)
            total += images.shape[0]
        if total == 0:
            raise ValueError("No images were supplied")
        return (sums / total).float().cpu()
    finally:
        for handle in handles:
            handle.remove()


def plot_figure7(
    components: torch.Tensor,
    similarity: torch.Tensor,
    attention_distances: torch.Tensor,
    *,
    save_path: str | Path,
    model_label: str,
):
    """Save and return a three-panel Figure 7 analogue."""
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import Normalize

    if components.ndim != 4 or components.shape[1] != 3:
        raise ValueError("components must have shape (count, 3, patch, patch)")
    if components.shape[0] != 28:
        raise ValueError("The left panel expects 28 principal components")
    grid = isqrt(similarity.shape[0])
    if similarity.shape != (grid * grid, grid * grid):
        raise ValueError("similarity must describe a square patch grid")
    if attention_distances.ndim != 2:
        raise ValueError("attention_distances must have shape (layers, heads)")

    patch = components.shape[-1]
    gutter = 2
    rgb_tiles = np.ones((4 * patch + 3 * gutter, 7 * patch + 6 * gutter, 3), dtype=np.float32)
    for index, direction in enumerate(components.detach().float().cpu()):
        direction = direction.permute(1, 2, 0).numpy()
        direction = direction / max(np.abs(direction).max(), 1e-12)
        rgb = np.clip(0.5 + 0.5 * direction, 0, 1)
        top = (index // 7) * (patch + gutter)
        left = (index % 7) * (patch + gutter)
        rgb_tiles[top : top + patch, left : left + patch] = rgb

    similarity = similarity.detach().float().cpu().numpy()
    mosaic = similarity.reshape(grid, grid, grid, grid).transpose(0, 2, 1, 3).reshape(
        grid * grid, grid * grid
    )
    distances = attention_distances.detach().float().cpu().numpy()
    depth, heads = distances.shape

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), layout="constrained")
    fig.suptitle(f"Figure 7 analogue: {model_label}", fontsize=15)

    axes[0].imshow(rgb_tiles, interpolation="nearest")
    axes[0].set_title("A. Patch embedding: top 28 RGB components")
    axes[0].axis("off")

    im = axes[1].imshow(mosaic, cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
    for boundary in range(grid, grid * grid, grid):
        axes[1].axhline(boundary - 0.5, color="white", linewidth=0.35, alpha=0.7)
        axes[1].axvline(boundary - 0.5, color="white", linewidth=0.35, alpha=0.7)
    ticks = (np.arange(grid) + 0.5) * grid - 0.5
    axes[1].set_xticks(ticks, labels=np.arange(1, grid + 1))
    axes[1].set_yticks(ticks, labels=np.arange(1, grid + 1))
    axes[1].tick_params(labelsize=7, length=0)
    axes[1].set_xlabel("Query patch column")
    axes[1].set_ylabel("Query patch row")
    axes[1].set_title("B. Position embedding cosine similarity")
    fig.colorbar(im, ax=axes[1], shrink=0.78, label="Cosine similarity")

    layers = np.repeat(np.arange(1, depth + 1), heads)
    head_ids = np.tile(np.arange(heads), depth)
    points = axes[2].scatter(
        layers, distances.reshape(-1), c=head_ids, cmap="tab20",
        norm=Normalize(vmin=-0.5, vmax=max(heads - 0.5, 0.5)), s=21,
        linewidths=0.25, edgecolors="black", alpha=0.85,
    )
    axes[2].set_xticks(np.arange(1, depth + 1))
    axes[2].set_xlabel("Encoder layer")
    axes[2].set_ylabel("Mean attention distance (pixels)")
    axes[2].set_title("C. Distance by layer and head")
    axes[2].grid(alpha=0.25)
    fig.colorbar(points, ax=axes[2], shrink=0.78, label="Head (0-based)")

    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    return fig

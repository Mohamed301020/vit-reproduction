"""Class-token attention rollout for the explicit (custom) ViT encoder.

This is a visualization of attention flow, not a causal explanation of a
prediction. Temporary QKV hooks leave the model and checkpoint unchanged.
The plotting function rescales each heatmap for visibility.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import torch
from torch.nn import functional as F

from vit_repro.encoders.custom_encoder import CustomEncoder
from vit_repro.model import VisionTransformer


def rollout_from_attentions(
    attentions: Sequence[torch.Tensor], patch_grid: int
) -> torch.Tensor:
    """Return raw class-to-patch rollout as (batch, grid, grid).

    Each attention tensor has shape (batch, heads, tokens, tokens). Attention
    heads are averaged, the identity is added for the residual path, and rows
    are normalized. Earlier layers are on the right of the matrix product.
    """
    if not attentions:
        raise ValueError("At least one attention layer is required")
    if patch_grid < 1:
        raise ValueError("patch_grid must be positive")

    joint = None
    expected_tokens = patch_grid * patch_grid + 1
    for layer_number, weights in enumerate(attentions):
        if weights.ndim != 4 or weights.shape[-2:] != (expected_tokens, expected_tokens):
            raise ValueError(f"Invalid attention shape at layer {layer_number}: {tuple(weights.shape)}")
        if joint is not None and weights.shape[0] != joint.shape[0]:
            raise ValueError("All attention layers must have the same batch size")
        mean_attention = weights.float().mean(dim=1)
        identity = torch.eye(expected_tokens, device=weights.device, dtype=mean_attention.dtype)
        transition = mean_attention + identity
        transition = transition / transition.sum(dim=-1, keepdim=True)
        joint = transition if joint is None else transition @ joint

    return joint[:, 0, 1:].reshape(joint.shape[0], patch_grid, patch_grid)


@torch.inference_mode()
def attention_rollout(
    model: VisionTransformer, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run an eval-mode custom ViT and return (class logits, raw patch rollout)."""
    if model.training:
        raise ValueError("Call model.eval() before computing attention rollout")
    if not isinstance(model.encoder, CustomEncoder):
        raise TypeError("Attention capture currently supports encoder_type='custom' only")

    blocks = model.encoder.blocks
    attentions: list[torch.Tensor | None] = [None] * len(blocks)
    handles = []
    try:
        for layer_number, block in enumerate(blocks):
            attention = block.attn

            def capture_qkv(module, inputs, output, *, index=layer_number, attn=attention):
                batch, tokens, _ = output.shape
                qkv = output.reshape(batch, tokens, 3, attn.heads, attn.head_dim)
                q, k, _ = qkv.permute(2, 0, 3, 1, 4).unbind(0)
                weights = (q @ k.transpose(-2, -1)) * attn.scale
                attentions[index] = weights.softmax(dim=-1).detach()

            handles.append(attention.qkv.register_forward_hook(capture_qkv))
        logits = model(images)
        if any(weights is None for weights in attentions):
            raise RuntimeError("An encoder layer did not provide attention weights")
        patch_grid = model.config.image_size // model.config.patch_size
        rollout = rollout_from_attentions(attentions, patch_grid)
        return logits, rollout
    finally:
        for handle in handles:
            handle.remove()


def plot_attention_rollout(
    images: torch.Tensor,
    rollout: torch.Tensor,
    logits: torch.Tensor,
    labels: torch.Tensor,
    class_names: Sequence[str],
    save_path: str | Path,
):
    """Plot input, relative rollout heatmap, and overlay; save a PNG."""
    import matplotlib.pyplot as plt

    count = images.shape[0]
    if not (count == rollout.shape[0] == logits.shape[0] == labels.shape[0]):
        raise ValueError("Images, rollout, logits, and labels must have the same batch size")
    if count < 1:
        raise ValueError("At least one image is required")

    # data.py normalizes CIFAR images from [0, 1] to [-1, 1].
    display_images = (images.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1)
    upsampled = F.interpolate(
        rollout.detach().float().cpu().unsqueeze(1),
        size=tuple(images.shape[-2:]),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)
    predictions = logits.detach().argmax(dim=1).cpu()
    labels = labels.detach().cpu()

    figure, axes = plt.subplots(count, 3, figsize=(10, 3 * count), squeeze=False)
    for row in range(count):
        image = display_images[row].permute(1, 2, 0).numpy()
        heat = upsampled[row]
        heat = ((heat - heat.min()) / (heat.max() - heat.min()).clamp_min(1e-12)).numpy()
        true_name = class_names[int(labels[row])]
        predicted_name = class_names[int(predictions[row])]

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"True: {true_name}; predicted: {predicted_name}")
        axes[row, 1].imshow(heat, cmap="magma", vmin=0, vmax=1)
        axes[row, 1].set_title("Attention rollout (relative)")
        axes[row, 2].imshow(image)
        axes[row, 2].imshow(heat, cmap="magma", alpha=0.5, vmin=0, vmax=1)
        axes[row, 2].set_title("Overlay")
        for axis in axes[row]:
            axis.axis("off")

    figure.tight_layout()
    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    return figure

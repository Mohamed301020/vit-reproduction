"""Map original ViT weights from timm into either independent encoder."""

import math

import torch
from torch.nn import functional as F

from vit_repro.model import VisionTransformer


def resize_position_embeddings(positions: torch.Tensor, target_tokens: int) -> torch.Tensor:
    """Keep the class position and linearly interpolate the patch grid."""
    if positions.shape[1] == target_tokens:
        return positions
    old_grid = math.isqrt(positions.shape[1] - 1)
    new_grid = math.isqrt(target_tokens - 1)
    if old_grid * old_grid != positions.shape[1] - 1:
        raise ValueError("Source position embeddings do not form a square grid")
    if new_grid * new_grid != target_tokens - 1:
        raise ValueError("Target position embeddings do not form a square grid")
    class_position, patch_positions = positions[:, :1], positions[:, 1:]
    patch_positions = patch_positions.reshape(1, old_grid, old_grid, -1)
    patch_positions = patch_positions.permute(0, 3, 1, 2)
    patch_positions = F.interpolate(
        patch_positions, size=(new_grid, new_grid), mode="bilinear", align_corners=True
    )
    patch_positions = patch_positions.permute(0, 2, 3, 1).reshape(1, -1, positions.shape[-1])
    return torch.cat((class_position, patch_positions), dim=1)


def map_timm_state(source: dict[str, torch.Tensor], model: VisionTransformer) -> dict:
    """Create a complete backbone mapping; raise on missing or mismatched tensors."""
    config = model.config
    target = {
        "patch_embed.weight": source["patch_embed.proj.weight"],
        "patch_embed.bias": source["patch_embed.proj.bias"],
        "cls_token": source["cls_token"],
        "pos_embed": resize_position_embeddings(source["pos_embed"], model.pos_embed.shape[1]),
        "norm.weight": source["norm.weight"],
        "norm.bias": source["norm.bias"],
    }
    for i in range(config.depth):
        src = f"blocks.{i}."
        dst = f"encoder.{('layers' if config.encoder_type == 'torch' else 'blocks')}.{i}."
        for norm_name in ("norm1", "norm2"):
            for parameter in ("weight", "bias"):
                target[dst + norm_name + "." + parameter] = source[
                    src + norm_name + "." + parameter
                ]
        if config.encoder_type == "torch":
            pairs = {
                "self_attn.in_proj_weight": "attn.qkv.weight",
                "self_attn.in_proj_bias": "attn.qkv.bias",
                "self_attn.out_proj.weight": "attn.proj.weight",
                "self_attn.out_proj.bias": "attn.proj.bias",
                "linear1.weight": "mlp.fc1.weight",
                "linear1.bias": "mlp.fc1.bias",
                "linear2.weight": "mlp.fc2.weight",
                "linear2.bias": "mlp.fc2.bias",
            }
        else:
            pairs = {
                "attn.qkv.weight": "attn.qkv.weight",
                "attn.qkv.bias": "attn.qkv.bias",
                "attn.proj.weight": "attn.proj.weight",
                "attn.proj.bias": "attn.proj.bias",
                "mlp.fc1.weight": "mlp.fc1.weight",
                "mlp.fc1.bias": "mlp.fc1.bias",
                "mlp.fc2.weight": "mlp.fc2.weight",
                "mlp.fc2.bias": "mlp.fc2.bias",
            }
        for target_name, source_name in pairs.items():
            target[dst + target_name] = source[src + source_name]

    model_state = model.state_dict()
    expected = set(model_state) - {"head.weight", "head.bias"}
    if set(target) != expected:
        missing = sorted(expected - set(target))
        extra = sorted(set(target) - expected)
        raise ValueError(f"Incomplete checkpoint mapping: missing={missing}, extra={extra}")
    wrong_shapes = [
        key for key, tensor in target.items() if tensor.shape != model_state[key].shape
    ]
    if wrong_shapes:
        raise ValueError(f"Checkpoint shape mismatch: {wrong_shapes}")
    return target


def load_pretrained(model: VisionTransformer, model_name: str) -> None:
    """Download a paper-era ImageNet-21k backbone and retain the new zero head."""
    import timm

    source = timm.create_model(model_name, pretrained=True, num_classes=0)
    mapped = map_timm_state(source.state_dict(), model)
    result = model.load_state_dict(mapped, strict=False)
    if set(result.missing_keys) != {"head.weight", "head.bias"} or result.unexpected_keys:
        raise RuntimeError(f"Unexpected checkpoint load result: {result}")

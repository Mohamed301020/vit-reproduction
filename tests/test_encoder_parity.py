"""Check that both encoder paths can represent the same pretrained backbone."""

import unittest

import torch

from vit_repro.model import ViTConfig, VisionTransformer
from vit_repro.weights import map_timm_state, resize_position_embeddings


def as_timm_state(model: VisionTransformer) -> dict:
    """Represent a small built-in model using the timm ViT checkpoint key layout."""
    state = model.state_dict()
    source = {
        "patch_embed.proj.weight": state["patch_embed.weight"],
        "patch_embed.proj.bias": state["patch_embed.bias"],
        "cls_token": state["cls_token"],
        "pos_embed": state["pos_embed"],
        "norm.weight": state["norm.weight"],
        "norm.bias": state["norm.bias"],
    }
    names = {
        "self_attn.in_proj_weight": "attn.qkv.weight",
        "self_attn.in_proj_bias": "attn.qkv.bias",
        "self_attn.out_proj.weight": "attn.proj.weight",
        "self_attn.out_proj.bias": "attn.proj.bias",
        "linear1.weight": "mlp.fc1.weight",
        "linear1.bias": "mlp.fc1.bias",
        "linear2.weight": "mlp.fc2.weight",
        "linear2.bias": "mlp.fc2.bias",
        "norm1.weight": "norm1.weight",
        "norm1.bias": "norm1.bias",
        "norm2.weight": "norm2.weight",
        "norm2.bias": "norm2.bias",
    }
    for i in range(model.config.depth):
        for our_name, timm_name in names.items():
            source[f"blocks.{i}.{timm_name}"] = state[f"encoder.layers.{i}.{our_name}"]
    return source


class EncoderParityTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.settings = dict(
            image_size=32,
            patch_size=16,
            embed_dim=32,
            depth=2,
            heads=4,
            mlp_dim=64,
            num_classes=3,
            dropout=0.0,
        )

    def test_feature_parity_after_checkpoint_mapping(self):
        original = VisionTransformer(ViTConfig(**self.settings, encoder_type="torch"))
        source = as_timm_state(original)
        built_in = VisionTransformer(ViTConfig(**self.settings, encoder_type="torch"))
        custom = VisionTransformer(ViTConfig(**self.settings, encoder_type="custom"))
        for model in (built_in, custom):
            result = model.load_state_dict(map_timm_state(source, model), strict=False)
            self.assertEqual(set(result.missing_keys), {"head.weight", "head.bias"})
            model.eval()
        images = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            expected = original.eval().forward_features(images)
            torch.testing.assert_close(built_in.forward_features(images), expected)
            torch.testing.assert_close(
                custom.forward_features(images), expected, rtol=1e-5, atol=1e-6
            )

    def test_position_interpolation_preserves_class_token(self):
        positions = torch.randn(1, 5, 32)
        resized = resize_position_embeddings(positions, 10)
        self.assertEqual(resized.shape, (1, 10, 32))
        torch.testing.assert_close(resized[:, 0], positions[:, 0])


if __name__ == "__main__":
    unittest.main()

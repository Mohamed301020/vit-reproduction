"""Check rollout order and that analysis leaves the model unchanged."""

import unittest

import torch

from vit_repro.analysis.attention_rollout import attention_rollout, rollout_from_attentions
from vit_repro.model import ViTConfig, VisionTransformer


class AttentionRolloutTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_rollout_multiplies_layers_in_forward_order(self):
        first = torch.eye(5).reshape(1, 1, 5, 5)
        second = first.clone()
        first[0, 0, 0] = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
        second[0, 0, 0] = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0])
        expected = (((second[0, 0] + torch.eye(5)) / 2) @
                    ((first[0, 0] + torch.eye(5)) / 2))[0, 1:].reshape(1, 2, 2)
        actual = rollout_from_attentions([first, second], patch_grid=2)
        torch.testing.assert_close(actual, expected)

    def test_capture_preserves_logits_and_checkpoint_keys(self):
        config = ViTConfig(
            image_size=32, patch_size=16, embed_dim=32, depth=2,
            heads=4, mlp_dim=64, num_classes=3, encoder_type="custom",
        )
        model = VisionTransformer(config).eval()
        images = torch.randn(2, 3, 32, 32)
        keys_before = set(model.state_dict())
        with torch.inference_mode():
            expected_logits = model(images)
        logits, rollout = attention_rollout(model, images)
        torch.testing.assert_close(logits, expected_logits)
        self.assertEqual(rollout.shape, (2, 2, 2))
        self.assertTrue(torch.isfinite(rollout).all())
        self.assertEqual(set(model.state_dict()), keys_before)
        self.assertTrue(all(not block.attn.qkv._forward_hooks for block in model.encoder.blocks))


if __name__ == "__main__":
    unittest.main()

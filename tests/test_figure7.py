"""Checks for the Figure 7 measurements on a small custom ViT."""

import torch

from vit_repro.analysis.figure7 import (
    mean_attention_distance,
    mean_distance_from_attention,
    patch_embedding_components,
    position_embedding_similarity,
)
from vit_repro.model import ViTConfig, VisionTransformer


def small_model():
    config = ViTConfig(
        image_size=8, patch_size=4, embed_dim=8, depth=2,
        heads=2, mlp_dim=16, num_classes=3, encoder_type="custom",
    )
    return VisionTransformer(config).eval()


def test_weight_and_position_analysis():
    torch.set_num_threads(1)
    model = small_model()
    components = patch_embedding_components(model, count=3)
    assert components.shape == (3, 3, 4, 4)
    gram = components.flatten(1) @ components.flatten(1).T
    torch.testing.assert_close(gram, torch.eye(3), atol=1e-4, rtol=1e-4)

    similarity = position_embedding_similarity(model)
    assert similarity.shape == (4, 4)
    torch.testing.assert_close(similarity, similarity.T)
    torch.testing.assert_close(similarity.diag(), torch.ones(4))


def test_distance_excludes_class_token_and_uses_pixel_coordinates():
    coords = torch.tensor([[0., 0.], [0., 4.], [4., 0.], [4., 4.]])
    distances = torch.cdist(coords, coords)
    attention = torch.zeros(1, 1, 5, 5)
    attention[..., 1:, 0] = 0.9  # CLS has no spatial distance.
    attention[..., 1:, 1] = 0.1  # Every query attends to patch 0.
    actual = mean_distance_from_attention(attention, distances)
    expected = distances[:, 0].mean().reshape(1, 1)
    torch.testing.assert_close(actual, expected)


def test_streaming_capture_preserves_model_and_removes_hooks():
    torch.set_num_threads(1)
    model = small_model()
    images = torch.randn(3, 3, 8, 8)
    with torch.inference_mode():
        before = model(images)
    measurements = mean_attention_distance(
        model, [(images[:2], torch.zeros(2)), (images[2:], torch.zeros(1))],
        max_images=3,
    )
    with torch.inference_mode():
        after = model(images)
    assert measurements.shape == (2, 2)
    assert torch.isfinite(measurements).all()
    assert (measurements >= 0).all()
    assert (measurements <= 4 * 2**0.5).all()
    torch.testing.assert_close(before, after)
    assert all(not block.attn.qkv._forward_hooks for block in model.encoder.blocks)

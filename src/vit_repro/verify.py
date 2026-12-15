"""Check real pretrained feature parity with the timm reference at 224 pixels."""

import argparse

import torch

from vit_repro.model import ViTConfig, VisionTransformer
from vit_repro.weights import map_timm_state


MODELS = {
    "b32": "vit_base_patch32_224.orig_in21k",
    "b16": "vit_base_patch16_224.orig_in21k",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Check feature parity with timm")
    parser.add_argument("--variant", choices=MODELS, default="b32")
    parser.add_argument("--encoder", choices=["torch", "custom"], default="torch")
    args = parser.parse_args()
    import timm

    source = timm.create_model(MODELS[args.variant], pretrained=True, num_classes=0).eval()
    config = ViTConfig.from_dict(
        {
            "variant": args.variant,
            "image_size": 224,
            "num_classes": 100,
            "encoder_type": args.encoder,
        }
    )
    target = VisionTransformer(config).eval()
    result = target.load_state_dict(map_timm_state(source.state_dict(), target), strict=False)
    if set(result.missing_keys) != {"head.weight", "head.bias"}:
        raise RuntimeError(f"Unexpected missing weights: {result.missing_keys}")
    torch.manual_seed(0)
    images = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        # Compare the post-encoder class token, before any pretrained head.
        expected = source.forward_features(images)[:, 0]
        actual = target.forward_features(images)
    max_difference = (expected - actual).abs().max().item()
    print(f"Maximum feature difference: {max_difference:.7g}")
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    print("Pretrained feature parity passed")


if __name__ == "__main__":
    main()

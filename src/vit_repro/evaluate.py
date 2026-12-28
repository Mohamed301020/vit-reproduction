"""Evaluate a saved model on the untouched dataset test split."""

import argparse
import csv
import json
from pathlib import Path

import torch

from vit_repro.data import make_test_loader
from vit_repro.model import ViTConfig, VisionTransformer


@torch.inference_mode()
def accuracy(model: VisionTransformer, loader, device: torch.device) -> float:
    was_training = model.training
    model.eval()
    correct = total = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(images)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.numel()
    model.train(was_training)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved ViT checkpoint")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--results", default="results/experiments.csv", type=Path)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    experiment = checkpoint["config"]
    model_config = ViTConfig.from_dict(experiment["model"])
    model = VisionTransformer(model_config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    loader = make_test_loader(
        experiment["data"], model_config.image_size, experiment["training"]["batch_size"]
    )
    score = accuracy(model, loader, device)
    record = {
        "run_name": experiment["run_name"],
        "dataset": experiment["data"]["dataset"],
        "encoder": model_config.encoder_type,
        "patch_size": model_config.patch_size,
        "image_size": model_config.image_size,
        "pretrained_model": experiment.get("pretrained_model") or "none",
        "step": checkpoint["step"],
        "test_top1": round(100 * score, 4),
    }
    print(json.dumps(record, indent=2))
    args.results.parent.mkdir(parents=True, exist_ok=True)
    is_new = not args.results.exists() or args.results.stat().st_size == 0
    with args.results.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=record.keys())
        if is_new:
            writer.writeheader()
        writer.writerow(record)


if __name__ == "__main__":
    main()

"""Compare two ViT checkpoints on the same ordered CIFAR test images."""

import argparse
import csv
import json
from itertools import zip_longest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch

from vit_repro.data import make_test_loader
from vit_repro.model import ViTConfig, VisionTransformer


@torch.inference_mode()
def predict(checkpoint: dict, loader, device: torch.device) -> tuple[list[int], list[int]]:
    config = ViTConfig.from_dict(checkpoint["config"]["model"])
    model = VisionTransformer(config)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    predictions: list[int] = []
    labels: list[int] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
            output = model(images)
        predictions.extend(output.argmax(dim=1).cpu().tolist())
        labels.extend(targets.tolist())
    del model
    return predictions, labels


def save_example_sheet(
    path: Path,
    dataset,
    indices: list[int],
    labels: list[int],
    first: list[int],
    second: list[int],
) -> None:
    if not indices:
        return
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    columns, width, height = 4, 280, 220
    rows = (len(indices) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    draw = ImageDraw.Draw(sheet)
    for position, index in enumerate(indices):
        x = (position % columns) * width
        y = (position // columns) * height
        image = Image.fromarray(dataset.data[index]).resize(
            (128, 128), Image.Resampling.NEAREST
        )
        sheet.paste(image, (x + 76, y + 6))
        names = dataset.classes
        draw.text((x + 8, y + 140), f"#{index} true: {names[labels[index]]}", fill="black", font=font)
        draw.text(
            (x + 8, y + 161),
            f"best: {names[first[index]]} {'OK' if first[index] == labels[index] else 'WRONG'}",
            fill="black",
            font=font,
        )
        draw.text(
            (x + 8, y + 182),
            f"last: {names[second[index]]} {'OK' if second[index] == labels[index] else 'WRONG'}",
            fill="black",
            font=font,
        )
        draw.rectangle((x, y, x + width - 1, y + height - 1), outline="#cccccc")
    sheet.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", required=True, type=Path, help="Best checkpoint")
    parser.add_argument("--second", required=True, type=Path, help="Last checkpoint")
    parser.add_argument(
        "--output-prefix", type=Path, default=Path("results/b32_best_vs_last")
    )
    parser.add_argument("--max-images", type=int, default=16)
    args = parser.parse_args()
    if args.max_images < 1:
        parser.error("--max-images must be positive")

    first_checkpoint = torch.load(args.first, map_location="cpu", weights_only=True)
    second_checkpoint = torch.load(args.second, map_location="cpu", weights_only=True)
    first_experiment = first_checkpoint["config"]
    second_experiment = second_checkpoint["config"]
    first_config = ViTConfig.from_dict(first_experiment["model"])
    second_config = ViTConfig.from_dict(second_experiment["model"])
    if (
        first_experiment["data"]["dataset"] != second_experiment["data"]["dataset"]
        or first_config.image_size != second_config.image_size
        or first_config.num_classes != second_config.num_classes
    ):
        raise ValueError("Checkpoints must use the same test dataset and input/output sizes")

    loader = make_test_loader(
        first_experiment["data"],
        first_config.image_size,
        int(first_experiment["training"]["batch_size"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {args.first} on {device}...", flush=True)
    first_predictions, labels = predict(first_checkpoint, loader, device)
    print(f"Evaluating {args.second} on {device}...", flush=True)
    second_predictions, second_labels = predict(second_checkpoint, loader, device)
    if labels != second_labels:
        raise RuntimeError("The test loader returned images in different orders")

    first_correct = [prediction == label for prediction, label in zip(first_predictions, labels)]
    second_correct = [prediction == label for prediction, label in zip(second_predictions, labels)]
    changed = [
        index for index, (one, two) in enumerate(zip(first_predictions, second_predictions))
        if one != two
    ]
    first_only_correct = [
        index for index in changed if first_correct[index] and not second_correct[index]
    ]
    second_only_correct = [
        index for index in changed if second_correct[index] and not first_correct[index]
    ]
    both_wrong_different = [
        index for index in changed if not first_correct[index] and not second_correct[index]
    ]
    mistakes_path = Path(str(args.output_prefix) + "_mistakes.csv")
    sheet_path = Path(str(args.output_prefix) + "_examples.png")
    summary_path = Path(str(args.output_prefix) + "_summary.json")
    args.output_prefix.parent.mkdir(parents=True, exist_ok=True)

    with mistakes_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "test_index", "true_class", "best_prediction", "last_prediction",
                "best_correct", "last_correct", "comparison",
            ],
        )
        writer.writeheader()
        names = loader.dataset.classes
        for index, label in enumerate(labels):
            if first_correct[index] and second_correct[index]:
                continue
            if first_correct[index]:
                comparison = "only_last_wrong"
            elif second_correct[index]:
                comparison = "only_best_wrong"
            elif first_predictions[index] == second_predictions[index]:
                comparison = "both_wrong_same_prediction"
            else:
                comparison = "both_wrong_different_predictions"
            writer.writerow(
                {
                    "test_index": index,
                    "true_class": names[label],
                    "best_prediction": names[first_predictions[index]],
                    "last_prediction": names[second_predictions[index]],
                    "best_correct": first_correct[index],
                    "last_correct": second_correct[index],
                    "comparison": comparison,
                }
            )

    # Show changed decisions first, including examples helped by each checkpoint.
    selected = [
        index
        for group in zip_longest(first_only_correct, second_only_correct, both_wrong_different)
        for index in group
        if index is not None
    ][: args.max_images]
    if not selected:
        selected = [
            index for index in range(len(labels)) if not first_correct[index]
        ][: args.max_images]
    save_example_sheet(
        sheet_path, loader.dataset, selected, labels, first_predictions, second_predictions
    )

    changed_tensors = None
    if first_config == second_config:
        first_state = first_checkpoint["model_state"]
        second_state = second_checkpoint["model_state"]
        if first_state.keys() != second_state.keys():
            raise RuntimeError("Matching architectures have different parameter keys")
        changed_tensors = sum(
            not torch.equal(first_state[name], second_state[name]) for name in first_state
        )

    summary = {
        "test_images": len(labels),
        "best_step": first_checkpoint["step"],
        "last_step": second_checkpoint["step"],
        "best_correct": sum(first_correct),
        "last_correct": sum(second_correct),
        "different_predictions": len(changed),
        "only_best_correct": len(first_only_correct),
        "only_last_correct": len(second_only_correct),
        "both_wrong_different_predictions": len(both_wrong_different),
        "changed_parameter_tensors": changed_tensors,
        "mistakes_csv": str(mistakes_path),
        "examples_png": str(sheet_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

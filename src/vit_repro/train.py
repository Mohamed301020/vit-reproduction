"""Single-GPU fine-tuning with gradient accumulation and validation."""

import argparse
import csv
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from vit_repro.data import make_loaders
from vit_repro.evaluate import accuracy
from vit_repro.model import ViTConfig, VisionTransformer
from vit_repro.weights import load_pretrained


def learning_rate_multiplier(step: int, total: int, warmup: int) -> float:
    if warmup and step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1 + math.cos(math.pi * progress))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a Vision Transformer")
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    with args.config.open() as file:
        experiment = yaml.safe_load(file)

    train_config = experiment["training"]
    model_config = ViTConfig.from_dict(experiment["model"])
    seed = int(train_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = VisionTransformer(model_config)
    if experiment.get("pretrained_model"):
        load_pretrained(model, experiment["pretrained_model"])
    model.to(device)
    batch_size = int(train_config["batch_size"])
    accumulation = int(train_config["accumulation_steps"])
    if accumulation < 1:
        raise ValueError("accumulation_steps must be positive")
    train_loader, val_loader = make_loaders(
        experiment["data"], model_config.image_size, batch_size, seed
    )
    batches = iter(train_loader)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        momentum=float(train_config.get("momentum", 0.9)),
        weight_decay=0.0,
    )
    steps = int(train_config["steps"])
    warmup = int(train_config.get("warmup_steps", 0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: learning_rate_multiplier(step, steps, warmup)
    )
    loss_fn = nn.CrossEntropyLoss()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    checkpoint_dir = Path("checkpoints") / experiment["run_name"]
    run_dir = Path("runs") / experiment["run_name"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    eval_every = int(train_config.get("eval_every", steps))
    log_every = int(train_config.get("log_every", eval_every))
    if eval_every < 1 or log_every < 1:
        raise ValueError("eval_every and log_every must be positive")

    with (run_dir / "metrics.csv").open("w", newline="") as file:
        log = csv.DictWriter(file, fieldnames=["step", "train_loss", "val_top1", "lr"])
        log.writeheader()
        for step in range(1, steps + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for _ in range(accumulation):
                try:
                    images, labels = next(batches)
                except StopIteration:
                    batches = iter(train_loader)
                    images, labels = next(batches)
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16
                ):
                    loss = loss_fn(model(images), labels) / accumulation
                loss.backward()
                total_loss += loss.item()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(train_config.get("gradient_clip", 1.0))
            )
            optimizer.step()
            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            evaluate_now = step % eval_every == 0 or step == steps
            if step % log_every == 0 or evaluate_now:
                val_score = (
                    accuracy(model, val_loader, device)
                    if evaluate_now and val_loader else None
                )
                record = {
                    "step": step,
                    "train_loss": round(total_loss, 6),
                    "val_top1": round(100 * val_score, 4) if val_score is not None else "",
                    "lr": current_lr,
                }
                log.writerow(record)
                file.flush()
                print(record, flush=True)
            if evaluate_now:
                state = {
                    "model_state": model.state_dict(),
                    "config": experiment,
                    "step": step,
                }
                torch.save(state, checkpoint_dir / "last.pt")
                if val_score is not None and val_score > best_accuracy:
                    best_accuracy = val_score
                    torch.save(state, checkpoint_dir / "best.pt")


if __name__ == "__main__":
    main()

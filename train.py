"""Training entry point.

Trains one model variant with one seed: the training loop, per-epoch validation,
metric logging to results/ and checkpointing to checkpoints/. The test set is never
touched here; evaluate.py handles it.

Usage:
    uv run python train.py --variant gated --seed 42
    uv run python train.py --variant gated --seed 42 --resume
    uv run python train.py --variant standard --epochs 2 --warmup-epochs 1 --max-steps-per-epoch 20 --tag smoke
"""

import argparse
import contextlib
import csv
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from config import VARIANTS, ExperimentConfig, RuntimeConfig, save_config
from data import get_train_val_loaders
from models import VisionTransformer, count_parameters

PER_ITERATION_PARAMS = ("depth_embed", "gate_logits", "hidden_bias")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int)
    p.add_argument("--warmup-epochs", type=int)
    p.add_argument("--grad-clip", type=float, help="max gradient norm; inf disables clipping")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--max-steps-per-epoch", type=int, help="truncate epochs, for smoke tests")
    p.add_argument("--tag", help="suffix for the run name, e.g. smoke or clip_inf")
    p.add_argument("--resume", action="store_true", help="continue from checkpoints/<run>/last.pt")
    p.add_argument("--overwrite", action="store_true", help="discard an existing run with the same name")
    return p.parse_args()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_optimizer(model: VisionTransformer, cfg: ExperimentConfig) -> torch.optim.AdamW:
    no_wd = model.no_weight_decay()
    params = dict(model.named_parameters())
    groups = [
        {"params": [p for n, p in params.items() if n not in no_wd], "weight_decay": cfg.weight_decay},
        {"params": [p for n, p in params.items() if n in no_wd], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=cfg.betas)


def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: int):
    """Linear warmup to the peak LR, then cosine decay to 0, stepped every batch."""

    def lr_factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def train_one_epoch(model, loader, optimizer, scheduler, cfg, device, max_steps) -> dict:
    model.train()
    loss_sum, correct, norm_sum, norm_max, clipped, scale_sum = (torch.zeros((), device=device) for _ in range(6))
    n = steps = 0
    for x, y in loader:
        if max_steps and steps >= max_steps:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device):
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=cfg.label_smoothing)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        # Returns the norm before clipping; gradients are then scaled by min(1, clip / norm).
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()
        scheduler.step()

        # Accumulated on the device: calling .item() every step would force a GPU sync per step.
        loss_sum += loss.detach() * y.size(0)
        correct += (logits.argmax(1) == y).sum()
        norm_sum += norm
        norm_max = torch.maximum(norm_max, norm)
        clipped += norm > cfg.grad_clip
        scale_sum += (cfg.grad_clip / (norm + 1e-6)).clamp(max=1.0)
        n += y.size(0)
        steps += 1

    return {
        "train_loss": loss_sum.item() / n,
        "train_acc": correct.item() / n,
        "grad_norm_mean": norm_sum.item() / steps,
        "grad_norm_max": norm_max.item(),
        "clip_frac": clipped.item() / steps,
        "clip_scale_mean": scale_sum.item() / steps,
    }


@torch.inference_mode()
def evaluate(model, loader, cfg: ExperimentConfig, device: torch.device) -> dict:
    """Mean loss with label smoothing (comparable to train_loss), plain NLL, and accuracy."""
    model.eval()
    loss_sum = nll_sum = 0.0
    correct = n = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast(device):
            logits = model(x).float()
        loss_sum += F.cross_entropy(logits, y, label_smoothing=cfg.label_smoothing, reduction="sum").item()
        nll_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": loss_sum / n, "nll": nll_sum / n, "acc": correct / n}


def per_iteration_params(model: VisionTransformer) -> dict[str, torch.Tensor]:
    return {
        name: getattr(model, name).detach().cpu().clone()
        for name in PER_ITERATION_PARAMS
        if getattr(model, name) is not None
    }


def atomic_save(obj, path: Path) -> None:
    # A run killed mid-save must not leave a truncated checkpoint behind.
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    overrides = {"epochs": args.epochs, "warmup_epochs": args.warmup_epochs, "grad_clip": args.grad_clip}
    cfg = ExperimentConfig(variant=args.variant, seed=args.seed, **{k: v for k, v in overrides.items() if v is not None})
    runtime = RuntimeConfig() if args.num_workers is None else RuntimeConfig(num_workers=args.num_workers)
    run_name = cfg.run_name + (f"_{args.tag}" if args.tag else "")
    results_dir = Path(runtime.results_dir) / run_name
    ckpt_dir = Path(runtime.checkpoint_dir) / run_name
    last_path = ckpt_dir / "last.pt"
    if last_path.exists() and not (args.resume or args.overwrite):
        raise SystemExit(f"{last_path} exists. Pass --resume to continue it or --overwrite to start over.")
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    seed_everything(cfg.seed)
    model = VisionTransformer(cfg).to(device)
    train_loader, val_loader = get_train_val_loaders(cfg, runtime)
    steps_per_epoch = min(len(train_loader), args.max_steps_per_epoch or len(train_loader))
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch)

    history: list[dict] = []
    snapshots = {name: [t] for name, t in per_iteration_params(model).items()}
    start_epoch = 0
    if args.resume and last_path.exists():
        ckpt = torch.load(last_path, map_location="cpu")
        if ckpt["experiment"] != asdict(cfg):
            raise SystemExit("Experiment config differs from the checkpoint being resumed.")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history, snapshots, start_epoch = ckpt["history"], ckpt["snapshots"], ckpt["epoch"]
        # Without this, a resumed run would replay epoch 1's shuffle order.
        train_loader.generator.manual_seed(cfg.seed + 1000 * start_epoch)

    save_config(results_dir / "config.json", cfg, runtime)
    n_params = count_parameters(model)
    print(
        f"{run_name}: {n_params:,} params on {device}, {steps_per_epoch} steps/epoch, "
        f"epochs {start_epoch + 1}-{cfg.epochs}",
        flush=True,
    )

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        row = {"epoch": epoch + 1, "lr": scheduler.get_last_lr()[0]}
        row |= train_one_epoch(model, train_loader, optimizer, scheduler, cfg, device, args.max_steps_per_epoch)
        row |= {f"val_{k}": v for k, v in evaluate(model, val_loader, cfg, device).items()}
        row["epoch_time"] = time.time() - t0
        if not math.isfinite(row["train_loss"]):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}.")

        history.append(row)
        for name, t in per_iteration_params(model).items():
            snapshots[name].append(t)
        write_csv(history, results_dir / "metrics.csv")
        if snapshots:
            torch.save({k: torch.stack(v) for k, v in snapshots.items()}, results_dir / "per_iteration_params.pt")
        atomic_save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "experiment": asdict(cfg),
                "history": history,
                "snapshots": snapshots,
            },
            last_path,
        )
        print(
            f"epoch {epoch + 1:3d}/{cfg.epochs} | lr {row['lr']:.2e} "
            f"| train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} "
            f"| val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} "
            f"| grad {row['grad_norm_mean']:.3f} clipped {row['clip_frac']:.2f} scale {row['clip_scale_mean']:.3f} "
            f"| {row['epoch_time']:.1f}s",
            flush=True,
        )

    torch.save({"model": model.state_dict(), "experiment": asdict(cfg), "run_name": run_name}, ckpt_dir / "final.pt")
    best = max(history, key=lambda r: r["val_acc"])
    summary = {
        "run_name": run_name,
        "variant": cfg.variant,
        "seed": cfg.seed,
        "params": n_params,
        "epochs": len(history),
        "final_val_acc": history[-1]["val_acc"],
        "final_val_nll": history[-1]["val_nll"],
        "best_val_acc": best["val_acc"],
        "best_val_epoch": best["epoch"],
        "mean_clip_frac": sum(r["clip_frac"] for r in history) / len(history),
        "mean_clip_scale": sum(r["clip_scale_mean"] for r in history) / len(history),
        "train_time_min": sum(r["epoch_time"] for r in history) / 60,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
        "torch": torch.__version__,
    }
    (results_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"done: final val acc {summary['final_val_acc']:.4f}, {summary['train_time_min']:.1f} min", flush=True)


if __name__ == "__main__":
    main()

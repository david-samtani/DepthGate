"""Post-training evaluation from saved checkpoints.

Computes everything that needs a trained model and saves it under results/eval/<split>/
for analysis with plot_figures.py and make_results_report.py:

- accuracy and NLL, with per-image predictions for paired tests
- accuracy on the unaugmented training images, for the generalization gap
- accuracy on constructed corruptions of the split: Gaussian noise, blur and occlusion
- the per-iteration ablation: gates, depth embeddings or hidden biases removed,
  averaged over iterations, or reassigned to other iterations
- for input-dependent gates: how their variation splits across iterations, token
  positions and images, and accuracy when they are replaced by averages computed on
  the training images
- gate statistics and forward FLOPs per image
- across runs: per-variant means over seeds, paired per-seed comparisons (McNemar's
  test, image-bootstrap confidence intervals) and accuracy recovery

Develop on the validation split. Run on the test split once, after every training
decision is final. Everything runs in FP32.

Usage:
    uv run python evaluate.py                                   # validation split, all finished runs
    uv run python evaluate.py --split test                      # final evaluation, run once
    uv run python evaluate.py --ckpt last cifar10_gated_seed42  # a mid-training checkpoint
"""

import argparse
import contextlib
import itertools
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode
from torchvision.transforms.v2 import functional as TF

from config import VARIANTS, ExperimentConfig, RuntimeConfig
from data import DATASETS, load_or_create_val_indices
from models import VisionTransformer, count_parameters
from train import PER_ITERATION_PARAMS, pick_device

CORRUPTIONS = {
    "noise": (0.05, 0.1, 0.2),  # std of additive Gaussian noise, pixel values in [0, 1]
    "blur": (0.5, 1.0, 1.5),    # Gaussian blur sigma, in pixels
    "occlude": (8, 12, 16),     # side of a square filled with the dataset mean color, in pixels
}

# (a, b) is reported as a minus b. Names are variants, with a suffix for tagged runs.
PAIRS = (
    ("recurrent", "standard"),
    ("depth_embed", "recurrent"),
    ("gated", "recurrent"),
    ("gated_shared", "recurrent"),
    ("hidden_bias", "recurrent"),
    ("gated", "depth_embed"),
    ("gated", "gated_shared"),
    ("gated", "hidden_bias"),
    # Does gradient clipping change the gap? Same seed, so same init and data order.
    ("recurrent_clip_inf", "standard_clip_inf"),
    ("standard_clip_inf", "standard"),
    ("recurrent_clip_inf", "recurrent"),
    # Input-dependent gating. gated_dynamic contains gated_shared as the case where the
    # gates ignore the input, so that pair isolates the input dependence.
    ("gated_dynamic", "recurrent"),
    ("gated_dynamic", "gated_shared"),
    ("gated_dynamic", "gated"),
    ("gated_dynamic", "depth_embed"),
    ("gated_dynamic", "recurrent_wider"),
    ("recurrent_wider", "recurrent"),
    ("standard_dynamic", "standard"),
)

# All runs must agree on these, since every run is scored on the same images.
DATA_FIELDS = ("dataset", "num_classes", "image_size", "in_channels", "mean", "std", "val_size", "split_seed")
SUMMARY_FIELDS = ("best_val_acc", "best_val_epoch", "mean_clip_frac", "mean_clip_scale", "train_time_min")
AGGREGATED = ("params", "flops", "acc", "nll", "train_clean_acc", "gen_gap", *SUMMARY_FIELDS)
N_RANDOM_ORDERS = 30
N_BOOTSTRAP = 10_000


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="*", help="run names; default: every checkpoint except smoke tests")
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--ckpt", choices=("final", "last"), default="final")
    p.add_argument("--out", help="output directory; default: results/eval/<split>")
    p.add_argument("--batch-size", type=int, default=1000)
    p.add_argument("--force", action="store_true", help="re-evaluate runs that already have results")
    return p.parse_args()


# ----------------------------------------------------------------------------- data


@dataclass
class ImageSet:
    images: torch.Tensor  # (N, C, H, W) uint8, on the evaluation device
    labels: torch.Tensor  # (N,) int64, on the CPU


def load_images(cfg: ExperimentConfig, runtime: RuntimeConfig, split: str, device: torch.device) -> ImageSet:
    """Unnormalized uint8 images of "val", "test" or "train" (the training images minus validation)."""
    ds = DATASETS[cfg.dataset](runtime.data_dir, train=split != "test", download=True)
    images, labels = torch.from_numpy(ds.data).permute(0, 3, 1, 2), torch.tensor(ds.targets)
    if split != "test":
        val_idx = torch.tensor(load_or_create_val_indices(ds.targets, cfg, runtime))
        keep = torch.zeros(len(labels), dtype=torch.bool)
        keep[val_idx] = True
        if split == "train":
            keep = ~keep
        images, labels = images[keep], labels[keep]
    return ImageSet(images.contiguous().to(device), labels)


def corrupt(images: torch.Tensor, kind: str, severity: float, cfg: ExperimentConfig, seed: int) -> torch.Tensor:
    """A deterministic corrupted copy, quantized back to uint8 like a stored image dataset."""
    gen = torch.Generator().manual_seed(seed)
    x = images.cpu().float() / 255
    if kind == "noise":
        x = x + severity * torch.randn(x.shape, generator=gen)
    elif kind == "blur":
        k = 2 * math.ceil(3 * severity) + 1
        x = TF.gaussian_blur(x, [k, k], [severity, severity])
    elif kind == "occlude":
        n, _, h, w = x.shape
        s = int(severity)
        top = torch.randint(0, h - s + 1, (n, 1), generator=gen)
        left = torch.randint(0, w - s + 1, (n, 1), generator=gen)
        rows, cols = torch.arange(h), torch.arange(w)
        inside = ((rows >= top) & (rows < top + s))[:, :, None] & ((cols >= left) & (cols < left + s))[:, None, :]
        x = torch.where(inside[:, None], torch.tensor(cfg.mean).view(1, -1, 1, 1), x)
    else:
        raise ValueError(f"unknown corruption {kind!r}")
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).to(images.device)


def build_corruptions(base: ImageSet, cfg: ExperimentConfig) -> dict[str, ImageSet]:
    return {
        f"{kind}_{severity}": ImageSet(corrupt(base.images, kind, severity, cfg, seed=10 * i + j), base.labels)
        for i, (kind, severities) in enumerate(CORRUPTIONS.items())
        for j, severity in enumerate(severities)
    }


# ----------------------------------------------------------------------------- model


def load_model(path: Path, device: torch.device) -> tuple[VisionTransformer, ExperimentConfig, dict]:
    ckpt = torch.load(path, map_location="cpu")
    cfg = ExperimentConfig(**ckpt["experiment"])
    model = VisionTransformer(cfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


@torch.inference_mode()
def predict(model: VisionTransformer, data: ImageSet, cfg: ExperimentConfig, batch_size: int) -> torch.Tensor:
    """FP32 logits on the CPU, shape (N, num_classes)."""
    device = data.images.device
    mean = torch.tensor(cfg.mean, device=device).view(1, -1, 1, 1)
    std = torch.tensor(cfg.std, device=device).view(1, -1, 1, 1)
    out = []
    for i in range(0, len(data.labels), batch_size):
        # The same operations as data.py's eval transform, so inputs are bit-identical.
        x = (data.images[i : i + batch_size].float() * (1.0 / 255) - mean) / std
        out.append(model(x).float().cpu())
    return torch.cat(out)


def score(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    return {"acc": (logits.argmax(1) == labels).float().mean().item(), "nll": F.cross_entropy(logits, labels).item()}


def forward_flops(cfg: ExperimentConfig) -> int:
    """Forward FLOPs per image from matmuls, convolutions and attention (a multiply-add counts as 2)."""
    # The counter's module tracker hooks block arguments that require grad, such as a
    # hidden_bias row, and fails under inference mode unless nothing requires grad.
    model = VisionTransformer(cfg).eval().requires_grad_(False)
    x = torch.zeros(1, cfg.in_channels, cfg.image_size, cfg.image_size)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        model(x)
    return counter.get_total_flops()


# ----------------------------------------------------------------------------- per-iteration ablation


def iteration_orders(depth: int) -> list[tuple[str, tuple[int, ...]]]:
    """Reassignments of per-iteration rows: iteration t receives the row learned for order[t]."""
    identity = tuple(range(depth))
    orders = [("identity", identity), ("reversed", identity[::-1])]
    orders += [("shift", tuple((t + k) % depth for t in identity)) for k in range(1, depth)]
    for i, j in itertools.combinations(identity, 2):
        order = list(identity)
        order[i], order[j] = j, i
        orders.append(("swap", tuple(order)))
    n_fixed, seen = len(orders), {order for _, order in orders}
    rng = random.Random(0)
    while len(orders) < n_fixed + N_RANDOM_ORDERS:
        order = tuple(rng.sample(identity, depth))
        if order not in seen:
            seen.add(order)
            orders.append(("random", order))
    return orders


@contextlib.contextmanager
def replaced(model: nn.Module, name: str, rows: torch.Tensor):
    original = getattr(model, name)
    setattr(model, name, nn.Parameter(rows.contiguous(), requires_grad=False))
    try:
        yield
    finally:
        setattr(model, name, original)


def ablate_per_iteration(
    model: VisionTransformer, name: str, data: ImageSet, cfg: ExperimentConfig, batch_size: int
) -> list[dict]:
    """Accuracy with parameter `name` reassigned across iterations, removed, or averaged over depth."""
    param = getattr(model, name).detach()
    raw = param.expand(cfg.depth, -1)
    if name == "gate_logits":
        mean_gate = (2 * torch.sigmoid(raw)).mean(0, keepdim=True)
        mean_rows = torch.log(mean_gate / (2 - mean_gate))  # logits whose gate is the depth-mean gate
    else:
        mean_rows = raw.mean(0, keepdim=True)

    orders = iteration_orders(cfg.depth)
    if param.shape[0] == 1:
        # One vector shared by all iterations: reordering is a no-op, so only check that.
        orders = orders[:2]
    conditions = [(kind, order, raw[list(order)]) for kind, order in orders]
    conditions += [("remove", None, torch.zeros_like(raw)), ("depth_mean", None, mean_rows.expand_as(raw))]

    rows = []
    for kind, order, values in conditions:
        with replaced(model, name, values):
            s = score(predict(model, data, cfg, batch_size), data.labels)
        rows.append({
            "param": name,
            "kind": kind,
            "order": "-".join(map(str, order)) if order else "",
            "displacement": float(np.mean([abs(o - t) for t, o in enumerate(order)])) if order else float("nan"),
            **s,
        })
    for r in rows:
        r["acc_drop"] = rows[0]["acc"] - r["acc"]
    return rows


def gate_stats(model: VisionTransformer, cfg: ExperimentConfig) -> dict:
    """Gate summaries.

    Absolute gate levels are not identifiable: scaling column j of fc2 by c and every
    gate of neuron j by 1/c gives the same network, and weight decay shrinks fc2 but
    not the gates. Structure across iterations is therefore measured on log-gates
    centered per neuron, which removes each neuron's overall scale.
    """
    g = model.gates().detach().cpu()[: cfg.num_gate_vectors]  # (T, hidden)
    stats = {
        "per_iteration": [
            {
                "iteration": t,
                "mean": row.mean().item(),
                "std": row.std().item(),
                "min": row.min().item(),
                "max": row.max().item(),
                "frac_below_0.5": (row < 0.5).float().mean().item(),
                "frac_above_1.5": (row > 1.5).float().mean().item(),
            }
            for t, row in enumerate(g)
        ]
    }
    if len(g) > 1:
        log_g = g.log()
        spread = log_g.std(0)  # per neuron, across iterations
        centered = F.normalize(log_g - log_g.mean(0, keepdim=True), dim=1)
        sim = centered @ centered.T
        off_diagonal = sim[~torch.eye(len(g), dtype=torch.bool)]
        stats |= {
            "log_gate_spread": {
                "mean": spread.mean().item(),
                "median": spread.median().item(),
                "p90": spread.quantile(0.9).item(),
                "max": spread.max().item(),
            },
            "similarity": sim.tolist(),
            "similarity_off_diagonal_mean": off_diagonal.mean().item(),
            # Centered rows sum to zero, so exchangeable iterations give this, not 0.
            "similarity_null": -1 / (len(g) - 1),
        }
    return stats


# ----------------------------------------------------------------------------- input-dependent gates


@contextlib.contextmanager
def dynamic_gate_hook(model: VisionTransformer, fn):
    """Calls fn(t, logits) on the gate logits of iteration t, shape (B, N, hidden), during
    every forward pass. A tensor returned by fn replaces the logits."""
    t = 0

    def reset(module, args):
        nonlocal t
        t = 0

    def hook(module, args, logits):
        nonlocal t
        out = fn(t, logits)
        t += 1
        return out

    # Blocks run in order, and a reused block's gate network runs once per iteration.
    handles = [model.register_forward_pre_hook(reset)]
    handles += [b.mlp.gate_up.register_forward_hook(hook) for b in model.blocks]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def dynamic_gate_moments(model: VisionTransformer, data: ImageSet, cfg: ExperimentConfig, batch_size: int) -> dict:
    """Means over images of the gates, log-gates and squared log-gates, each (depth, tokens, hidden)."""
    shape = (cfg.depth, cfg.seq_len, cfg.mlp_hidden_dim)
    sums = {k: torch.zeros(shape, dtype=torch.float64) for k in ("gate", "log_gate", "log_gate_sq")}

    def collect(t, logits):
        log_g = math.log(2) + F.logsigmoid(logits.float())  # log(2 sigmoid(z)), stable for very negative z
        sums["gate"][t] += log_g.exp().sum(0).cpu().double()
        sums["log_gate"][t] += log_g.sum(0).cpu().double()
        sums["log_gate_sq"][t] += log_g.square().sum(0).cpu().double()

    with dynamic_gate_hook(model, collect):
        predict(model, data, cfg, batch_size)
    return {k: v / len(data.labels) for k, v in sums.items()}


def dynamic_gate_stats(moments: dict) -> dict:
    """Splits each neuron's log-gate variance over (iteration, token, image) into the part
    explained by the iteration, by the token position within an iteration, and the rest,
    which can only come from the image content. The three parts sum to the total.

    Log-gates, because a neuron's gate level trades off against its fc2 column and only
    relative changes are identifiable; the variance ignores that constant level.
    """
    mean, mean_sq = moments["log_gate"], moments["log_gate_sq"]  # (T, N, H)
    per_iteration = mean.mean(1, keepdim=True)                   # (T, 1, H)
    overall = per_iteration.mean(0, keepdim=True)                # (1, 1, H)
    parts = {
        "iteration": (per_iteration - overall).square().mean((0, 1)),
        "position": (mean - per_iteration).square().mean((0, 1)),
        "input": (mean_sq - mean.square()).clamp(min=0).mean((0, 1)),
    }
    total = sum(parts.values())                                   # (H,)
    gate = moments["gate"]
    return {
        "log_gate_std": total.mean().sqrt().item(),
        # Shares of the summed variance over neurons, and the median neuron's shares.
        "variance_share": {k: (v.sum() / total.sum()).item() for k, v in parts.items()},
        "variance_share_median_neuron": {k: (v / total).median().item() for k, v in parts.items()},
        "mean_gate_per_iteration": gate.mean((1, 2)).tolist(),
        "mean_gate_cls_vs_patches": [gate[:, 0].mean().item(), gate[:, 1:].mean().item()],
        "frac_mean_gate_below_0.5": (gate < 0.5).double().mean().item(),
        "frac_mean_gate_above_1.5": (gate > 1.5).double().mean().item(),
    }


def ablate_dynamic_gates(
    model: VisionTransformer, data: ImageSet, cfg: ExperimentConfig, batch_size: int, train_gate: torch.Tensor
) -> list[dict]:
    """Accuracy with the input-dependent gates replaced by fixed values: all ones, and
    their training-image means taken over everything (like gated_shared), per iteration
    (like gated), and per iteration and token position. Each step keeps more structure;
    only the remaining input-specific variation is lost at the last one."""
    conditions = {
        "identity": None,
        "remove": torch.ones_like(train_gate),
        "global_mean": train_gate.mean((0, 1), keepdim=True).expand_as(train_gate),
        "depth_mean": train_gate.mean(1, keepdim=True).expand_as(train_gate),
        "depth_position_mean": train_gate,
    }
    rows = []
    for kind, gates in conditions.items():
        hook = contextlib.nullcontext()
        if gates is not None:
            g = gates.float().clamp(1e-6, 2 - 1e-6)
            logits = torch.log(g / (2 - g)).to(data.images.device)  # inverse of 2 sigmoid(z)
            hook = dynamic_gate_hook(model, lambda t, out, logits=logits: logits[t].expand_as(out).to(out.dtype))
        with hook:
            s = score(predict(model, data, cfg, batch_size), data.labels)
        rows.append({"param": "dynamic_gate", "kind": kind, "order": "", "displacement": float("nan"), **s})
    for r in rows:
        r["acc_drop"] = rows[0]["acc"] - r["acc"]
    return rows


# ----------------------------------------------------------------------------- one run


def evaluate_run(
    run_name: str,
    ckpt_path: Path,
    sets: dict[str, ImageSet],
    corrupted: dict[str, ImageSet],
    run_dir: Path,
    runtime: RuntimeConfig,
    split: str,
    batch_size: int,
    device: torch.device,
) -> dict:
    t0 = time.time()
    model, cfg, ckpt = load_model(ckpt_path, device)
    tag = run_name.removeprefix(cfg.run_name).lstrip("_")
    run_dir.mkdir(parents=True, exist_ok=True)

    logits = predict(model, sets["eval"], cfg, batch_size)
    labels = sets["eval"].labels
    result = {
        "run_name": run_name,
        "group": f"{cfg.variant}_{tag}" if tag else cfg.variant,
        "variant": cfg.variant,
        "seed": cfg.seed,
        "split": split,
        "n_images": len(labels),
        "checkpoint": ckpt_path.name,
        "checkpoint_mtime": ckpt_path.stat().st_mtime,
        "epoch": ckpt.get("epoch", cfg.epochs),
        "params": count_parameters(model),
        "flops": forward_flops(cfg),
        **score(logits, labels),
    }
    train = score(predict(model, sets["train"], cfg, batch_size), sets["train"].labels)
    result |= {"train_clean_acc": train["acc"], "train_clean_nll": train["nll"], "gen_gap": train["acc"] - result["acc"]}
    corrupted_acc = {
        f"acc_{name}": score(predict(model, data, cfg, batch_size), data.labels)["acc"] for name, data in corrupted.items()
    }
    result |= corrupted_acc | {"acc_corrupted_mean": float(np.mean(list(corrupted_acc.values())))}

    np.savez_compressed(
        run_dir / "predictions.npz",
        pred=logits.argmax(1).numpy().astype(np.uint8),
        labels=labels.numpy().astype(np.uint8),
        logits=logits.numpy().astype(np.float16),
    )
    ablation = [
        r
        for name in PER_ITERATION_PARAMS
        if getattr(model, name) is not None
        for r in ablate_per_iteration(model, name, sets["eval"], cfg, batch_size)
    ]
    if cfg.use_dynamic_gates:
        # Replacement values come from the training images, never from the split being scored.
        train_gate = dynamic_gate_moments(model, sets["train"], cfg, batch_size)["gate"]
        ablation += ablate_dynamic_gates(model, sets["eval"], cfg, batch_size, train_gate)
        stats = dynamic_gate_stats(dynamic_gate_moments(model, sets["eval"], cfg, batch_size))
        (run_dir / "dynamic_gates.json").write_text(json.dumps(stats, indent=2))
    if ablation:
        pd.DataFrame(ablation).to_csv(run_dir / "ablation.csv", index=False)
    if cfg.use_gates:
        (run_dir / "gates.json").write_text(json.dumps(gate_stats(model, cfg), indent=2))

    summary_path = Path(runtime.results_dir) / run_name / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        result |= {k: summary[k] for k in SUMMARY_FIELDS if k in summary}
    result |= {"eval_device": device.type, "eval_time_s": time.time() - t0}
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2))

    line = f"{run_name}: acc {result['acc']:.4f} | clean train {result['train_clean_acc']:.4f} "
    line += f"| corrupted mean {result['acc_corrupted_mean']:.4f}"
    for r in ablation:
        if r["kind"] in ("remove", "depth_mean", "reversed", "global_mean", "depth_position_mean"):
            line += f" | {r['param']} {r['kind']} {-r['acc_drop']:+.4f}"
    print(line + f" | {result['eval_time_s']:.0f}s", flush=True)
    return result


# ----------------------------------------------------------------------------- statistics across runs


def mcnemar_p(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar test: among images exactly one model gets right, is the split 50/50?"""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def sign_flip_p(seed_diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation test across seeds.

    If neither model is better, each seed's difference is equally likely to have
    either sign, so the observed mean is compared with all 2^n sign assignments.
    The smallest attainable p is 2 / 2^n: 0.25 for 3 seeds, 0.016 for 7.
    """
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(seed_diffs))))
    flipped = np.abs((signs * seed_diffs).mean(1))
    return float((flipped >= abs(seed_diffs.mean()) - 1e-12).mean())


def bootstrap_ci(per_image: np.ndarray, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean over images, resampling images with the models held fixed."""
    rng = np.random.default_rng(seed)
    n, chunk = len(per_image), 1000
    means = np.concatenate([per_image[rng.integers(0, n, (chunk, n))].mean(1) for _ in range(N_BOOTSTRAP // chunk)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def paired_comparisons(runs: pd.DataFrame, correct: dict[str, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per seed: accuracy difference and McNemar's test. Over seeds: mean difference,
    its spread across seeds, how many seeds agree, an image-bootstrap interval (test-image
    noise only) and a sign-flip permutation test (seed-to-seed variation)."""
    run_of = {(r.group, r.seed): r.run_name for r in runs.itertuples()}
    per_seed, overall = [], []
    for a, b in PAIRS:
        seeds = sorted(s for g, s in run_of if g == a and (b, s) in run_of)
        if not seeds:
            continue
        diffs = []
        for s in seeds:
            ca, cb = correct[run_of[a, s]], correct[run_of[b, s]]
            only_a, only_b = int((ca & ~cb).sum()), int((~ca & cb).sum())
            per_seed.append({
                "a": a, "b": b, "seed": s, "acc_a": ca.mean(), "acc_b": cb.mean(), "diff": ca.mean() - cb.mean(),
                "only_a_correct": only_a, "only_b_correct": only_b, "mcnemar_p": mcnemar_p(only_a, only_b),
            })
            diffs.append(ca.astype(np.float64) - cb)
        diffs = np.stack(diffs)  # (seeds, images)
        seed_diffs = diffs.mean(1)
        lo, hi = bootstrap_ci(diffs.mean(0))
        overall.append({
            "a": a, "b": b, "n_seeds": len(seeds), "diff_mean": seed_diffs.mean(),
            "diff_seed_std": seed_diffs.std(ddof=1) if len(seeds) > 1 else float("nan"),
            "seeds_a_better": int((seed_diffs > 0).sum()), "ci_low": lo, "ci_high": hi,
            "seed_sign_flip_p": sign_flip_p(seed_diffs),
        })
    return pd.DataFrame(per_seed), pd.DataFrame(overall)


def recovery(runs: pd.DataFrame) -> pd.DataFrame:
    """Share of the standard-minus-recurrent gap each weight-shared variant recovers.

    Only meaningful when the gap is clearly larger than its variation across seeds,
    which `gap_reliable` flags (gap mean above twice its seed standard deviation).
    """
    acc = runs.pivot_table(index="seed", columns="group", values="acc")
    if not {"standard", "recurrent"} <= set(acc.columns):
        return pd.DataFrame()
    rows = []
    # Only weight-shared variants: tagged runs, such as those without clipping, are a
    # different setup from the gap itself, and standard_dynamic is not weight-shared.
    shared = [g for g in acc.columns if g in VARIANTS and g != "recurrent" and ExperimentConfig(variant=g).share_weights]
    for group in shared:
        both = acc[[group, "standard", "recurrent"]].dropna()
        gap, gain = both["standard"] - both["recurrent"], both[group] - both["recurrent"]
        rows.append({
            "group": group, "n_seeds": len(both), "gap_mean": gap.mean(), "gap_seed_std": gap.std(),
            "gain_mean": gain.mean(), "recovery": gain.mean() / gap.mean(), "gap_reliable": bool(gap.mean() > 2 * gap.std()),
        })
    return pd.DataFrame(rows)


def aggregate(out_dir: Path) -> None:
    run_dirs = sorted(p.parent for p in (out_dir / "runs").glob("*/metrics.json"))
    runs = pd.DataFrame([json.loads((d / "metrics.json").read_text()) for d in run_dirs])
    runs.to_csv(out_dir / "runs.csv", index=False)

    metrics = [c for c in runs.columns if c in AGGREGATED or c.startswith("acc_")]
    variants = runs.groupby("group")[metrics].agg(["mean", "std"])
    variants.columns = [f"{m}_{s}" for m, s in variants.columns]
    variants.insert(0, "n_seeds", runs.groupby("group").size())
    variants.to_csv(out_dir / "variants.csv")

    correct = {}
    for d in run_dirs:
        z = np.load(d / "predictions.npz")
        correct[d.name] = z["pred"] == z["labels"]
    per_seed, paired = paired_comparisons(runs, correct)
    per_seed.to_csv(out_dir / "paired_per_seed.csv", index=False)
    paired.to_csv(out_dir / "paired.csv", index=False)
    rec = recovery(runs)
    rec.to_csv(out_dir / "recovery.csv", index=False)

    ablation = [pd.read_csv(d / "ablation.csv").assign(run_name=d.name) for d in run_dirs if (d / "ablation.csv").exists()]
    if ablation:
        ablation = pd.concat(ablation).merge(runs[["run_name", "group", "seed"]], on="run_name")
        ablation.to_csv(out_dir / "ablation.csv", index=False)

    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print("\nper variant (mean and std over seeds):")
        cols = ["n_seeds", "acc_mean", "acc_std", "train_clean_acc_mean", "gen_gap_mean", "acc_corrupted_mean_mean"]
        print(variants[cols].to_string())
        if not paired.empty:
            print("\npaired differences, a minus b:")
            print(paired.to_string(index=False))
        if not rec.empty:
            print("\nrecovery of the standard-recurrent gap:")
            print(rec.to_string(index=False))
    print(f"\nsaved to {out_dir}")


# ----------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    runtime = RuntimeConfig()
    ckpt_root = Path(runtime.checkpoint_dir)
    runs = args.runs or sorted(
        p.parent.name for p in ckpt_root.glob(f"*/{args.ckpt}.pt") if "smoke" not in p.parent.name
    )
    ckpts = {r: ckpt_root / r / f"{args.ckpt}.pt" for r in runs}
    missing = [str(p) for p in ckpts.values() if not p.exists()]
    if not runs or missing:
        raise SystemExit(f"missing checkpoints: {missing or ckpt_root}")
    default_out = Path(runtime.results_dir) / "eval" / (args.split if args.ckpt == "final" else f"{args.split}_{args.ckpt}")
    out_dir = Path(args.out) if args.out else default_out
    device = pick_device()

    configs = {r: ExperimentConfig(**torch.load(p, map_location="cpu")["experiment"]) for r, p in ckpts.items()}
    cfg = configs[runs[0]]
    for r, c in configs.items():
        if any(getattr(c, f) != getattr(cfg, f) for f in DATA_FIELDS):
            raise SystemExit(f"{r} uses different data settings from {runs[0]}")

    todo = []
    for r in runs:
        metrics_path = out_dir / "runs" / r / "metrics.json"
        done = metrics_path.exists() and json.loads(metrics_path.read_text())["checkpoint_mtime"] == ckpts[r].stat().st_mtime
        if done and not args.force:
            print(f"{r}: already evaluated, skipping (--force to redo)")
        else:
            todo.append(r)

    if todo:
        print(f"evaluating {len(todo)} runs on {args.split} ({args.ckpt}.pt) on {device}", flush=True)
        sets = {"eval": load_images(cfg, runtime, args.split, device), "train": load_images(cfg, runtime, "train", device)}
        corrupted = build_corruptions(sets["eval"], cfg)
        for r in todo:
            evaluate_run(r, ckpts[r], sets, corrupted, out_dir / "runs" / r, runtime, args.split, args.batch_size, device)
    aggregate(out_dir)


if __name__ == "__main__":
    main()

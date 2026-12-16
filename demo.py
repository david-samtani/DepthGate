"""Live demo: trained recurrent models classify CIFAR-10 test images.

Loads plain recurrence and dynamic recurrence for one training seed, recomputes both
models' accuracy on all 10,000 test images, shows their predictions on eight test
images drawn with a fixed seed, plots the dynamic gate across the six iterations, and
ends with the seven-seed comparison from the saved predictions.

Needs the released checkpoints (see README). CIFAR-10 downloads on first use.

Usage:
    uv run python demo.py
    uv run python demo.py --save demo.png      # write the figure instead of opening a window
    uv run python demo.py --image-seed 1       # a different draw of test images
"""

import argparse
import contextlib
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from config import RuntimeConfig
from evaluate import dynamic_gate_hook, load_images, load_model, predict, sign_flip_p
from models import count_parameters
from train import pick_device

CLASSES = ("airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck")
MODELS = {"recurrent": "Recurrent", "gated_dynamic": "Dynamic recurrent"}
SEEDS = range(42, 49)
SAVED = Path("results/eval/test/runs")
DOWNLOAD = "https://github.com/david-samtani/DepthGate/releases/download/weights-v1/depthgate_checkpoints.tar.gz"
BLUE, GREY, RIGHT, WRONG = "#11648a", "#52606d", "#2e7d32", "#c62828"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=42, help="training seed of the two models")
    p.add_argument("--image-seed", type=int, default=0, help="seed for drawing the displayed test images")
    p.add_argument("--n-images", type=int, default=8)
    p.add_argument("--save", help="save the figure to this path instead of showing it")
    return p.parse_args()


def saved_predictions(variant: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Predicted and true classes on the test set from the committed evaluation."""
    with np.load(SAVED / f"cifar10_{variant}_seed{seed}" / "predictions.npz") as z:
        return z["pred"], z["labels"]


def saved_accuracy(variant: str, seed: int) -> float:
    pred, labels = saved_predictions(variant, seed)
    return 100 * float((pred == labels).mean())


def main() -> None:
    args = parse_args()
    runtime = RuntimeConfig()
    device = pick_device()
    paths = {v: Path(runtime.checkpoint_dir) / f"cifar10_{v}_seed{args.seed}" / "final.pt" for v in MODELS}
    if missing := [str(p) for p in paths.values() if not p.exists()]:
        raise SystemExit(f"missing {', '.join(missing)}\ndownload the checkpoints first:\n  curl -L {DOWNLOAD} | tar -xz")

    loaded = {v: load_model(p, device) for v, p in paths.items()}
    cfg = loaded["recurrent"][1]
    test = load_images(cfg, runtime, "test", device)
    labels = test.labels.numpy()

    print(f"\nDepthGate demo: training seed {args.seed}, {len(labels):,} CIFAR-10 test images, FP32 on {device}\n")
    base_params = count_parameters(loaded["recurrent"][0])
    for v, (model, _, _) in loaded.items():
        n = count_parameters(model)
        print(f"  {MODELS[v]:<18} {n:>9,} parameters" + (f"  (+{100 * (n / base_params - 1):.1f}%)" if n != base_params else ""))

    # One pass over the test set per model. For the dynamic model, a hook also records each
    # image's gate averaged over tokens and hidden units at every iteration.
    preds, probs, gate_chunks = {}, {}, [[] for _ in range(cfg.depth)]

    def record(t, logits):
        gate_chunks[t].append((2 * torch.sigmoid(logits.float())).mean((1, 2)).cpu())

    print("\nTest accuracy, computed now:")
    for v, (model, model_cfg, _) in loaded.items():
        start = time.perf_counter()
        hook = dynamic_gate_hook(model, record) if model_cfg.use_dynamic_gates else contextlib.nullcontext()
        with hook:
            logits = predict(model, test, model_cfg, batch_size=1000)
        preds[v], probs[v] = logits.argmax(1).numpy(), logits.softmax(1).numpy()
        acc = 100 * (preds[v] == labels).mean()
        agree = (preds[v] == saved_predictions(v, args.seed)[0]).sum()
        print(f"  {MODELS[v]:<18} {acc:6.2f}%   ({time.perf_counter() - start:.1f} s, "
              f"same prediction as the saved evaluation on {agree:,}/{len(labels):,} images)")
    gain = 100 * ((preds["gated_dynamic"] == labels).mean() - (preds["recurrent"] == labels).mean())
    print(f"  {'Gain':<18} {gain:+6.2f} points")
    gates = torch.stack([torch.cat(c) for c in gate_chunks], 1).numpy()  # (images, depth)

    shown = torch.randperm(len(labels), generator=torch.Generator().manual_seed(args.image_seed))[: args.n_images].numpy()
    print(f"\n{len(shown)} test images, a fixed random draw (image seed {args.image_seed}):")
    print(f"  {'image':>5}  {'true':<11} {'recurrent':<13} dynamic")
    for i in shown:
        print(f"  {i:>5}  {CLASSES[labels[i]]:<11} "
              + " ".join(f"{CLASSES[preds[v][i]]:<11}{'✓' if preds[v][i] == labels[i] else '✗'}" for v in MODELS))

    print("\nDynamic gate, mean over tokens and hidden units, by iteration (1 = unchanged):")
    print("  test-set mean  " + "  ".join(f"{g:.2f}" for g in gates.mean(0)))

    print("\nAll seven training seeds, from the saved test predictions:")
    acc = {v: np.array([saved_accuracy(v, s) for s in SEEDS]) for v in ("recurrent", "gated_shared", "gated_dynamic")}
    for v, name in (("recurrent", "Recurrent"), ("gated_shared", "Shared gate"), ("gated_dynamic", "Dynamic recurrent")):
        print(f"  {name:<18} {acc[v].mean():6.2f}% mean")
    for v, name in (("recurrent", "recurrent"), ("gated_shared", "shared gate")):
        d = acc["gated_dynamic"] - acc[v]
        print(f"  dynamic - {name:<12} {d.mean():+.2f} points, better on {(d > 0).sum()}/{len(d)} seeds, "
              f"sign-flip p = {sign_flip_p(d):.3f}")

    plot(test.images[torch.from_numpy(shown).to(device)].permute(0, 2, 3, 1).cpu().numpy(),
         labels[shown], {v: preds[v][shown] for v in MODELS}, {v: probs[v][shown] for v in MODELS},
         gates, gates[shown], args)


def plot(images, labels, preds, probs, gates, shown_gates, args) -> None:
    n = len(images)
    cols = (n + 1) // 2
    fig = plt.figure(figsize=(2.0 * cols + 4.6, 5.4), layout="constrained")
    grid = fig.add_gridspec(2, cols + 2)
    for k in range(n):
        ax = fig.add_subplot(grid[k // cols, k % cols])
        ax.imshow(images[k], interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(CLASSES[labels[k]], fontsize=11, weight="bold")
        for row, v in enumerate(MODELS):
            right = preds[v][k] == labels[k]
            ax.text(0.5, -0.08 - 0.14 * row, f"{'Rec' if v == 'recurrent' else 'Dyn'}: {CLASSES[preds[v][k]]} "
                    f"{100 * probs[v][k][preds[v][k]]:.0f}% {'✓' if right else '✗'}",
                    transform=ax.transAxes, ha="center", va="top", fontsize=9, color=RIGHT if right else WRONG)

    ax = fig.add_subplot(grid[:, cols:])
    steps = np.arange(1, gates.shape[1] + 1)
    for g in shown_gates:
        ax.plot(steps, g, color=BLUE, alpha=0.25, lw=1)
    ax.plot(steps, gates.mean(0), color=BLUE, lw=2.5, marker="o", label="mean over 10,000 test images")
    ax.plot([], [], color=BLUE, alpha=0.25, lw=1, label="the images shown")
    ax.axhline(1, color=GREY, ls=":", lw=1)
    ax.set(xlabel="Iteration of the shared block", ylabel="Average gate", xticks=steps)
    ax.set_title("The dynamic gate tracks depth\nwithout an iteration index", fontsize=11, weight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"Seed {args.seed}: recurrent (Rec) vs. dynamic recurrent (Dyn) on CIFAR-10 test images", fontsize=13)

    if args.save:
        fig.savefig(args.save, dpi=150)
        print(f"\nsaved figure to {args.save}")
    else:
        plt.show()


if __name__ == "__main__":
    main()

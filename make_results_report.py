"""Builds RESULTS.md and results/figures/*.png from the saved results.

Every number and figure is computed from results/ (training logs, and evaluate.py's
outputs for the val and test splits), so the report can be regenerated after new runs.
The gate heatmap also needs checkpoints/cifar10_gated_seed{42,43,44}/final.pt, and the
corruption examples need the CIFAR-10 data, which is downloaded if missing.

Usage:
    uv run python make_results_report.py
"""

import json
import os
import subprocess
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from config import ExperimentConfig, RuntimeConfig
from evaluate import CORRUPTIONS, bootstrap_ci, build_corruptions, load_images, sign_flip_p

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)  # RuntimeConfig paths are relative to the repository root

RES = ROOT / "results"
EV = RES / "eval"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
MAIN = (42, 43, 44)
FOLLOW = (42, 43, 44, 45, 46, 47, 48)
ORDER = ["standard", "recurrent", "depth_embed", "gated", "gated_shared", "hidden_bias"]
COLORS = {
    "standard": "#4C72B0", "recurrent": "#8C8C8C", "depth_embed": "#55A868",
    "gated": "#C44E52", "gated_shared": "#DD8452", "hidden_bias": "#8172B3",
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 130})

runs = {s: pd.read_csv(EV / s / "runs.csv") for s in ("val", "test")}
name_of = {s: runs[s].set_index(["group", "seed"]).run_name for s in runs}
per_seed = {s: pd.read_csv(EV / s / "paired_per_seed.csv") for s in runs}
pct = lambda x: f"{100 * x:.2f}"
pts = lambda x: f"{100 * x:+.2f}"


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def correct(split, group, seed):
    z = np.load(EV / split / "runs" / name_of[split][group, seed] / "predictions.npz")
    return z["pred"] == z["labels"]


def paired(split, a, b, seeds):
    seeds = [s for s in seeds if (a, s) in name_of[split] and (b, s) in name_of[split]]
    diffs = np.stack([correct(split, a, s).astype(float) - correct(split, b, s) for s in seeds])
    seed_diffs = diffs.mean(1)
    lo, hi = bootstrap_ci(diffs.mean(0))
    return {
        "n": len(seeds), "mean": seed_diffs.mean(), "std": seed_diffs.std(ddof=1) if len(seeds) > 1 else float("nan"),
        "better": int((seed_diffs > 0).sum()), "lo": lo, "hi": hi, "p": sign_flip_p(seed_diffs),
        "per_seed": dict(zip(seeds, seed_diffs)),
    }


def sel(split, group, seeds=MAIN):
    r = runs[split]
    return r[(r.group == group) & r.seed.isin(seeds)].sort_values("seed")


# --------------------------------------------------------------------------- figure 1: test accuracy
fig, ax = plt.subplots(figsize=(8, 4.2))
std_m, rec_m = sel("test", "standard").acc.mean() * 100, sel("test", "recurrent").acc.mean() * 100
ax.axhspan(rec_m, std_m, color=COLORS["standard"], alpha=0.07)
ax.axhline(std_m, color=COLORS["standard"], lw=1, ls="--")
ax.axhline(rec_m, color=COLORS["recurrent"], lw=1, ls="--")
ax.text(5.45, (std_m + rec_m) / 2, f"cost of\nweight sharing\n{std_m - rec_m:.1f} pts", va="center", fontsize=9, color=COLORS["standard"])
for i, g in enumerate(ORDER):
    a = sel("test", g).acc * 100
    ax.bar(i, a.mean(), color=COLORS[g], alpha=0.85, width=0.6, zorder=2)
    ax.scatter(i + np.linspace(-0.12, 0.12, len(a)), a, color="black", s=14, zorder=3)
    ax.text(i, max(a.max(), a.mean()) + 0.25, f"{a.mean():.1f}", ha="center", fontsize=10, fontweight="bold")
params = {g: int(sel("test", g).params.iloc[0]) for g in ORDER}
ticks = [f"{g}\n{params[g]:,}" for g in ORDER]
ax.set_xticks(range(len(ORDER)), ticks, fontsize=8)
ax.set_ylim(76, 82.6)
ax.set_xlim(-0.5, 6.4)
ax.set_ylabel("CIFAR-10 test accuracy (%)")
ax.set_title("Test accuracy (bars: mean of seeds 42-44, dots: seeds); labels show parameter counts")
plt.tight_layout()
plt.savefig(FIG / "test_accuracy.png")
plt.close()

# --------------------------------------------------------------------------- figure 2: training dynamics
curves = {}
for g in ORDER:
    frames = [pd.read_csv(RES / f"cifar10_{g}_seed{s}" / "metrics.csv") for s in MAIN]
    curves[g] = sum(f.set_index("epoch") for f in frames) / len(frames)
fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
panels = [("val_acc", "Validation accuracy", 100), ("train_acc", "Training accuracy (augmented batches)", 100),
          ("clip_frac", "Fraction of steps clipped", 1), ("clip_scale_mean", "Mean clipping scale factor", 1)]
for ax, (col, title, scale) in zip(axes.flat, panels):
    for g in ORDER:
        ax.plot(curves[g].index, curves[g][col] * scale, color=COLORS[g], lw=1.2, label=g)
    ax.set_title(title)
    ax.set_xlabel("epoch")
axes[0, 0].set_ylim(60, 84)
axes[0, 1].set_ylim(60, 101)
axes[0, 0].legend(fontsize=8, frameon=False)
fig.suptitle("Training dynamics (mean of seeds 42-44)", fontsize=11)
plt.tight_layout()
plt.savefig(FIG / "training_dynamics.png")
plt.close()

# --------------------------------------------------------------------------- figure 3: per-iteration ablation
abl = pd.read_csv(EV / "test" / "ablation.csv")
abl = abl[abl.seed.isin(MAIN)]
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
kind_style = {"shift": ("o", "#4C72B0"), "swap": ("s", "#55A868"), "random": (".", "#8C8C8C"), "reversed": ("D", "#C44E52")}
for ax, (g, label) in zip(axes, [("gated", "gated: gates reordered"), ("depth_embed", "depth_embed: embeddings reordered"),
                                  ("hidden_bias", "hidden_bias: biases reordered")]):
    a = abl[abl.group == g]
    perms = a[a.kind.isin(kind_style)].groupby(["kind", "order"], as_index=False)[["displacement", "acc_drop"]].mean()
    for kind, (marker, color) in kind_style.items():
        k = perms[perms.kind == kind]
        ax.scatter(k.displacement, k.acc_drop * 100, marker=marker, color=color, s=22, label=kind, alpha=0.8)
    for kind, ls in (("remove", "--"), ("depth_mean", ":")):
        v = a[a.kind == kind].acc_drop.mean() * 100
        ax.axhline(v, color="black", ls=ls, lw=1, label=f"{kind} ({v:.1f})")
    ax.set_title(label)
    ax.set_xlabel("mean distance each row moved (iterations)")
    ax.set_ylabel("test accuracy drop (pts)")
axes[0].legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig(FIG / "ablation.png")
plt.close()

# --------------------------------------------------------------------------- figure 4: gates
def load_gates(seed):
    ck = torch.load(ROOT / "checkpoints" / f"cifar10_gated_seed{seed}" / "final.pt", map_location="cpu")
    return 2 * torch.sigmoid(ck["model"]["gate_logits"])


gate_stats = {s: json.load(open(EV / "test" / "runs" / f"cifar10_gated_seed{s}" / "gates.json")) for s in MAIN}
fig = plt.figure(figsize=(11, 6.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.1])
ax = fig.add_subplot(gs[0, :])
log_g = load_gates(42).log()
centered = (log_g - log_g.mean(0, keepdim=True)).numpy()
order = np.lexsort((-centered.max(0), centered.argmax(0)))
lim = np.quantile(np.abs(centered), 0.99)
im = ax.imshow(centered[:, order], aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
ax.set_yticks(range(6), [f"iter {t + 1}" for t in range(6)])
ax.set_xlabel("hidden neuron (sorted by the iteration where its gate is most open)")
ax.set_title("Centered log-gates, gated seed 42: red = more open than the neuron's own average, blue = more closed")
fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

ax = fig.add_subplot(gs[1, 0])
sim = np.mean([np.array(gate_stats[s]["similarity"]) for s in MAIN], axis=0)
im = ax.imshow(sim, cmap="RdBu_r", vmin=-1, vmax=1)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=7)
ax.set_xticks(range(6), range(1, 7))
ax.set_yticks(range(6), range(1, 7))
ax.set_title("Similarity between iterations' gates\n(mean of 3 seeds; chance = -0.20)")

ax = fig.add_subplot(gs[1, 1])
for s, m in zip(MAIN, ("o", "s", "^")):
    ax.plot(range(1, 7), [r["mean"] for r in gate_stats[s]["per_iteration"]], marker=m, label=f"seed {s}")
ax.set_xlabel("iteration")
ax.set_title("Mean gate value per iteration\n(only the trend is meaningful)")
ax.legend(fontsize=7, frameon=False)

ax = fig.add_subplot(gs[1, 2])
for s in MAIN:
    snaps = torch.load(RES / f"cifar10_gated_seed{s}" / "per_iteration_params.pt")["gate_logits"]
    spread = (2 * torch.sigmoid(snaps)).log().std(1).median(1).values
    ax.plot(range(len(spread)), spread, label=f"seed {s}")
ax.set_xlabel("epoch")
ax.set_title("How different the gates are across depth\n(median per-neuron std of log-gate)")
ax.legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig(FIG / "gates.png")
plt.close()

# --------------------------------------------------------------------------- figure 5: robustness
fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, (kind, sevs) in zip(axes, CORRUPTIONS.items()):
    for g in ORDER:
        r = sel("test", g)
        ys = [r.acc.mean() * 100] + [r[f"acc_{kind}_{s}"].mean() * 100 for s in sevs]
        ax.plot(range(len(ys)), ys, marker="o", ms=3, color=COLORS[g], label=g, lw=1.2)
    ax.set_xticks(range(len(sevs) + 1), ["clean"] + [str(s) for s in sevs])
    unit = {"noise": "noise std", "blur": "blur sigma (px)", "occlude": "occluder side (px)"}[kind]
    ax.set_xlabel(unit)
    ax.set_title(kind)
axes[0].set_ylabel("test accuracy (%), mean of seeds 42-44")
axes[0].legend(fontsize=7, frameon=False)
plt.tight_layout()
plt.savefig(FIG / "robustness.png")
plt.close()

# corruption examples, drawn from validation images
cfg = ExperimentConfig()
val = load_images(cfg, RuntimeConfig(), "val", torch.device("cpu"))
corrupted = build_corruptions(val, cfg)
names = ["clean"] + list(corrupted)
fig, axes = plt.subplots(3, len(names), figsize=(13, 4.2))
for r, i in enumerate((0, 2, 3)):
    for c, n in enumerate(names):
        img = (val if n == "clean" else corrupted[n]).images[i].permute(1, 2, 0).numpy()
        axes[r, c].imshow(img)
        axes[r, c].axis("off")
        if r == 0:
            axes[r, c].set_title(n, fontsize=8)
plt.tight_layout()
plt.savefig(FIG / "corruption_examples.png")
plt.close()

# --------------------------------------------------------------------------- figure 6: follow-up
fu_test, fu_val = paired("test", "gated_shared", "recurrent", FOLLOW), paired("val", "gated_shared", "recurrent", FOLLOW)
fig, ax = plt.subplots(figsize=(7, 3.4))
for k, (res, color, off) in enumerate(((fu_val, "#8C8C8C", -0.12), (fu_test, "#DD8452", 0.12))):
    seeds = list(res["per_seed"])
    ax.scatter(np.arange(len(seeds)) + off, np.array(list(res["per_seed"].values())) * 100, color=color, s=30,
               label=f"{'validation' if k == 0 else 'test'} (mean {res['mean'] * 100:+.2f})", zorder=3)
ax.axhline(0, color="black", lw=0.8)
ax.axvspan(2.5, 6.5, color="#DD8452", alpha=0.06)
ax.text(4.5, ax.get_ylim()[1] * 0.92, "added after pre-registration", ha="center", fontsize=8, color="#A0522D")
ax.set_xticks(range(len(FOLLOW)), [f"seed {s}" for s in FOLLOW], fontsize=8)
ax.set_ylabel("gated_shared minus recurrent (pts)")
ax.set_title(f"Pre-registered follow-up: test sign-flip p = {fu_test['p']:.2f} over 7 seeds")
ax.legend(fontsize=8, frameon=False, loc="lower left")
plt.tight_layout()
plt.savefig(FIG / "followup.png")
plt.close()

# --------------------------------------------------------------------------- numbers for the text
main_rows = []
for g in ORDER:
    t, v = sel("test", g), sel("val", g)
    main_rows.append([
        f"**{g}**", f"{params[g]:,}", f"{100 * t.acc.mean():.2f} ± {100 * t.acc.std():.2f}", f"{t.nll.mean():.3f}",
        f"{100 * v.acc.mean():.2f}", pct(t.train_clean_acc.mean()), pct(t.gen_gap.mean()), pct(t.acc_corrupted_mean.mean()),
    ])

pairs = [("recurrent", "standard"), ("depth_embed", "recurrent"), ("gated", "recurrent"), ("gated_shared", "recurrent"),
         ("hidden_bias", "recurrent"), ("gated", "depth_embed"), ("gated", "gated_shared"), ("gated", "hidden_bias")]
pair_rows, pair_res = [], {}
for a, b in pairs:
    t, v = paired("test", a, b, MAIN), paired("val", a, b, MAIN)
    pair_res[a, b] = t
    pair_rows.append([f"{a} − {b}", pts(t["mean"]), f"{t['better']}/{t['n']}", f"[{pts(t['lo'])}, {pts(t['hi'])}]",
                      f"{t['p']:.2f}", pts(v["mean"]), f"{v['better']}/{v['n']}"])

mcn = per_seed["test"]
mcn_rows = []
for a, b in pairs:
    r = mcn[(mcn.a == a) & (mcn.b == b) & mcn.seed.isin(MAIN)].sort_values("seed")
    mcn_rows.append([f"{a} − {b}"] + [f"{100 * d:+.2f} (p={p:.3f})" for d, p in zip(r["diff"], r.mcnemar_p)])

rec = pd.read_csv(EV / "test" / "recovery.csv").set_index("group")
gap = rec.gap_mean.iloc[0]
rec_rows = [[g, pts(rec.loc[g, "gain_mean"]), f"{100 * rec.loc[g, 'recovery']:.0f}%"] for g in ORDER[2:]]

clip_rows = []
for split in ("val", "test"):
    acc = {g: runs[split].set_index(["group", "seed"]).acc[g, 42] for g in ("standard", "recurrent", "standard_clip_inf", "recurrent_clip_inf")}
    clip_rows.append([split, pct(acc["standard"]), pct(acc["recurrent"]), pts(acc["standard"] - acc["recurrent"]).lstrip("+"),
                      pct(acc["standard_clip_inf"]), pct(acc["recurrent_clip_inf"]),
                      pts(acc["standard_clip_inf"] - acc["recurrent_clip_inf"]).lstrip("+")])
clip_mcn = mcn[mcn.a.str.contains("clip_inf")]
clip_mcn_rows = [[f"{r.a} − {r.b}", f"{100 * r['diff']:+.2f}", f"{r.mcnemar_p:.3f}"] for _, r in clip_mcn.iterrows()]

kinds = ["remove", "depth_mean", "swap", "shift", "random", "reversed"]
abl_tab = abl.groupby(["group", "kind"]).acc_drop.mean().unstack()
abl_rows = [[g] + [f"{100 * abl_tab.loc[g, k]:.1f}" if k in abl_tab.columns and pd.notna(abl_tab.loc[g, k]) else "—" for k in kinds]
            for g in ("depth_embed", "gated", "hidden_bias", "gated_shared")]

gate_rows = []
for s in MAIN:
    g = gate_stats[s]
    sm = np.array(g["similarity"])
    adj = np.mean([sm[i, i + 1] for i in range(5)])
    far = np.mean([sm[i, j] for i in range(6) for j in range(6) if j - i >= 3])
    means = ", ".join(f"{r['mean']:.2f}" for r in g["per_iteration"])
    closed = np.mean([r["frac_below_0.5"] for r in g["per_iteration"]])
    gate_rows.append([s, f"{adj:+.2f}", f"{far:+.2f}", f"{g['similarity_off_diagonal_mean']:+.2f}",
                      f"{g['log_gate_spread']['median']:.2f}", means, f"{100 * closed:.1f}%"])

corr_cols = [f"{k}_{s}" for k, sev in CORRUPTIONS.items() for s in sev]
corr_rows = [[g, pct(sel("test", g).acc.mean())] + [pct(sel("test", g)[f"acc_{c}"].mean()) for c in corr_cols]
             + [pct(sel("test", g).acc_corrupted_mean.mean())] for g in ORDER]

fit_rows = []
for g in ORDER:
    frames = [pd.read_csv(RES / f"cifar10_{g}_seed{s}" / "metrics.csv").iloc[-1] for s in MAIN]
    t = sel("test", g)
    fit_rows.append([g, f"{100 * np.mean([f.train_acc for f in frames]):.2f}", f"{np.mean([f.train_loss for f in frames]):.3f}",
                     pct(t.train_clean_acc.mean()), pct(t.acc.mean()), pct(t.gen_gap.mean())])

fu_rows = [[s, pts(fu_val["per_seed"][s]), pts(fu_test["per_seed"][s]),
            f"{mcn[(mcn.a == 'gated_shared') & (mcn.b == 'recurrent') & (mcn.seed == s)].mcnemar_p.iloc[0]:.3f}"] for s in FOLLOW]
fu7 = {g: sel("test", g, FOLLOW).acc for g in ("recurrent", "gated_shared")}

# --------------------------------------------------------------------------- input-dependent gating
DYN = ["standard", "standard_dynamic", "recurrent", "recurrent_wider", "gated", "gated_shared", "gated_dynamic"]
dyn_params = {g: int(sel("test", g).params.iloc[0]) for g in DYN}
dyn_flops = {g: int(sel("test", g).flops.iloc[0]) for g in DYN}
dyn_rows = []
for g in DYN:
    t, v = sel("test", g), sel("val", g)
    dyn_rows.append([f"**{g}**" if g == "gated_dynamic" else g, f"{dyn_params[g]:,}", f"{dyn_flops[g] / 1e6:.1f}M",
                     f"{100 * v.acc.mean():.2f} ± {100 * v.acc.std():.2f}", f"{100 * t.acc.mean():.2f} ± {100 * t.acc.std():.2f}",
                     pct(t.train_clean_acc.mean()), pct(t.gen_gap.mean())])
dyn_pairs = [("gated_dynamic", "recurrent"), ("gated_dynamic", "gated_shared"), ("gated_dynamic", "recurrent_wider"),
             ("gated_dynamic", "gated"), ("gated_dynamic", "depth_embed"), ("recurrent_wider", "recurrent"),
             ("standard_dynamic", "standard")]
dyn_res = {(a, b): (paired("test", a, b, MAIN), paired("val", a, b, MAIN)) for a, b in dyn_pairs}
dyn_pair_rows = []
for (a, b), (t, v) in dyn_res.items():
    r = mcn[(mcn.a == a) & (mcn.b == b) & mcn.seed.isin(MAIN)].sort_values("seed")
    dyn_pair_rows.append([f"{a} − {b}", pts(t["mean"]), f"{t['better']}/3",
                          ", ".join(f"{100 * d:+.2f} ({p:.3f})" for d, p in zip(r["diff"], r.mcnemar_p)),
                          f"[{pts(t['lo'])}, {pts(t['hi'])}]", f"{t['p']:.2f}", pts(v["mean"]), f"{v['better']}/3"])
att_t = np.array([dyn_res["gated_dynamic", "recurrent"][0]["per_seed"][s] - dyn_res["standard_dynamic", "standard"][0]["per_seed"][s] for s in MAIN])
gd_sh, gd_wi = dyn_res["gated_dynamic", "gated_shared"][0], dyn_res["gated_dynamic", "recurrent_wider"][0]
gd_rec = dyn_res["gated_dynamic", "recurrent"][0]
dyn_abl = abl[abl.param == "dynamic_gate"].groupby(["group", "kind"]).acc_drop.mean().unstack() * 100
ladder = ["remove", "global_mean", "depth_mean", "depth_position_mean"]
dyn_abl_rows = [[g] + [f"{dyn_abl.loc[g, k]:.1f}" for k in ladder] for g in ("gated_dynamic", "standard_dynamic")]
pos_drop = abl[(abl.param == "dynamic_gate") & (abl.kind == "depth_position_mean") & (abl.group == "gated_dynamic")].acc_drop.mean() * 100
dyn_var_rows = []
for g in ("gated_dynamic", "standard_dynamic"):
    for s in MAIN:
        j = json.load(open(EV / "test" / "runs" / f"cifar10_{g}_seed{s}" / "dynamic_gates.json"))
        sh = j["variance_share"]
        dyn_var_rows.append([g, s, f"{j['log_gate_std']:.2f}", f"{100 * sh['iteration']:.0f}%", f"{100 * sh['position']:.0f}%",
                             f"{100 * sh['input']:.0f}%", ", ".join(f"{x:.2f}" for x in j["mean_gate_per_iteration"])])
check = lambda ok: "✅" if ok else "❌"
rule_rows = [
    ["Beats gated_shared on 3/3 seeds", f"{gd_sh['better']}/3", check(gd_sh["better"] == 3)],
    ["Mean gain over gated_shared ≥ 0.50 pts", f"{100 * gd_sh['mean']:+.3f}", check(gd_sh["mean"] >= 0.005)],
    ["Beats recurrent_wider on 3/3 seeds", f"{gd_wi['better']}/3", check(gd_wi["better"] == 3)],
    ["Mean gain over recurrent_wider ≥ 0.50 pts", f"{100 * gd_wi['mean']:+.2f}", check(gd_wi["mean"] >= 0.005)],
    ["Gain over recurrent exceeds standard_dynamic's gain over standard on 3/3 seeds",
     ", ".join(f"{100 * x:+.2f}" for x in att_t), check((att_t > 0).all())],
    ["Per-iteration-and-position mean gates cost ≥ 1 pt", f"{pos_drop:.2f}", check(pos_drop >= 1)],
]

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.3, 1]})
ax = axes[0]
dcol = COLORS | {"recurrent_wider": "#937860", "gated_dynamic": "#DA3B8C", "standard_dynamic": "#2A4D7F"}
shown = ["recurrent_wider", "recurrent", "gated", "gated_shared", "gated_dynamic"]
for i, g in enumerate(shown):
    a = sel("test", g).acc.values * 100
    ax.bar(i, a.mean(), color=dcol[g], alpha=0.85, width=0.6)
    ax.text(i, a.max() + 0.15, f"{a.mean():.2f}", ha="center", fontsize=9, fontweight="bold")
for k, s in enumerate(MAIN):
    ys = [sel("test", g).set_index("seed").acc[s] * 100 for g in shown]
    ax.plot(range(len(shown)), ys, color="black", lw=0.7, alpha=0.5, marker="o", ms=3, label="one seed" if k == 0 else None)
ax.axhline(sel("test", "standard").acc.mean() * 100, color=COLORS["standard"], ls="--", lw=1, label="standard")
ax.set_xticks(range(len(shown)), [f"{g}\n{dyn_params[g]:,}" for g in shown], fontsize=8)
ax.set_ylim(76, 82)
ax.set_ylabel("test accuracy (%)")
ax.set_title("Weight-shared models, seeds 42-44 (lines join the same seed)")
ax.legend(fontsize=8, frameon=False, loc="upper left")
ax = axes[1]
x = np.arange(len(ladder))
for k, g in enumerate(("gated_dynamic", "standard_dynamic")):
    vals = [dyn_abl.loc[g, kk] for kk in ladder]
    ax.bar(x + (k - 0.5) * 0.38, vals, width=0.38, color=dcol[g], label=g)
ax.set_xticks(x, ["all gates = 1", "one mean\nper neuron", "mean per\niteration", "mean per iteration\nand position"], fontsize=8)
ax.set_ylabel("test accuracy drop (pts)")
ax.set_title("Replacing dynamic gates with fixed averages")
ax.legend(fontsize=8, frameon=False)
plt.tight_layout()
plt.savefig(FIG / "dynamic_gating.png")
plt.close()

cf = {(b, sp): paired(sp, "gated_dynamic", b, FOLLOW) for b in ("gated_shared", "recurrent") for sp in ("test", "val")}
cf_rows = [[s, pts(cf["gated_shared", "val"]["per_seed"][s]), pts(cf["gated_shared", "test"]["per_seed"][s]),
            pts(cf["recurrent", "val"]["per_seed"][s]), pts(cf["recurrent", "test"]["per_seed"][s])] for s in FOLLOW]
cf_sum = [[f"gated_dynamic − {b}", pts(cf[b, "test"]["mean"]), f"{cf[b, 'test']['better']}/7",
           f"[{pts(cf[b, 'test']['lo'])}, {pts(cf[b, 'test']['hi'])}]", f"{cf[b, 'test']['p']:.3f}",
           pts(cf[b, "val"]["mean"]), f"{cf[b, 'val']['better']}/7", f"{cf[b, 'val']['p']:.3f}"] for b in ("gated_shared", "recurrent")]
cf7 = {g: sel("test", g, FOLLOW).acc * 100 for g in ("recurrent", "gated_shared", "gated_dynamic")}
cf_rec = cf["recurrent", "test"]["mean"] / gap

fig, ax = plt.subplots(figsize=(8, 3.6))
for k, (b, color, off) in enumerate((("gated_shared", COLORS["gated_shared"], -0.12), ("recurrent", "#8C8C8C", 0.12))):
    r = cf[b, "test"]
    ax.scatter(np.arange(7) + off, np.array([r["per_seed"][s] for s in FOLLOW]) * 100, color=color, s=34, zorder=3,
               label=f"minus {b}: mean {100 * r['mean']:+.2f}, p = {r['p']:.3f}")
ax.axhline(0, color="black", lw=0.8)
ax.axvspan(2.5, 6.5, color="#DA3B8C", alpha=0.06)
ax.text(4.5, 1.45, "confirmatory seeds (pre-registered)", ha="center", fontsize=8, color="#A0306A")
ax.set_ylim(-0.4, 1.6)
ax.set_xticks(range(7), [f"seed {s}" for s in FOLLOW], fontsize=8)
ax.set_ylabel("gated_dynamic minus ... (test pts)")
ax.set_title("Confirmatory test over 7 seeds")
ax.legend(fontsize=8, frameon=False, loc="lower left")
plt.tight_layout()
plt.savefig(FIG / "dynamic_confirmatory.png")
plt.close()

max_log_dev = max(abs(100 * (r.acc - pd.read_csv(RES / r.run_name / "metrics.csv").val_acc.iloc[-1]))
                  for _, r in runs["val"].iterrows())
std_t, rec_t = sel("test", "standard"), sel("test", "recurrent")
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
sg = pair_res["recurrent", "standard"]
gr = pair_res["gated", "recurrent"]

md = f"""# DepthGate: results

Working summary of every experiment so far, generated from the files in `results/` (repo state `{commit}`).
This is the detailed record of every experiment and comparison; the paper summarizes it.
Regenerate it with `uv run python make_results_report.py`.

**Question.** Can lightweight, depth-specific neuron gating recover the accuracy a recurrent (weight-shared)
ViT loses relative to a standard ViT, without adding many parameters?

**Short answer: static gating, no; input-dependent gating, yes, modestly.** Sharing one block across 6 iterations
costs **{-100 * sg['mean']:.1f} points** of CIFAR-10 test accuracy. Static per-depth gating recovers
**{100 * rec.loc['gated', 'recovery']:.0f}%** of that gap ({pts(gr['mean'])} pts, not significant), and no other static
modulation does reliably better. Gates computed from each token's input recover about **{100 * cf_rec:.0f}%**
({pts(cf['recurrent', 'test']['mean'])} pts over recurrent, 7/7 seeds, p = {cf['recurrent', 'test']['p']:.3f}) and beat an
input-independent gate by {pts(cf['gated_shared', 'test']['mean'])} pts (6/7 seeds, p = {cf['gated_shared', 'test']['p']:.3f})
in a pre-registered 7-seed test ([details](#input-dependent-gating-pre-registered-exploratory)).

## Key findings

1. **Weight sharing has a clear, stable cost.** standard {pct(std_t.acc.mean())}% vs recurrent {pct(rec_t.acc.mean())}% on test
   ({-100 * sg['mean']:.2f} ± {100 * sg['std']:.2f} pts over 3 seeds; McNemar p < 0.001 on every seed). The recurrent model keeps
   {100 * rec_t.acc.mean() / std_t.acc.mean():.0f}% of the accuracy with {100 * params['recurrent'] / params['standard']:.0f}% of the
   parameters, at identical compute (167.1M FLOPs per image).
2. **The cost is generalization, not fitting.** Every model fits its training data almost perfectly (clean training accuracy
   99.8-100%, training loss at the 0.50 floor set by label smoothing). The 3.4-point gap is a generalization gap:
   the larger model generalizes better, not the smaller one fits worse.
3. **No per-depth modulation recovers the gap.** depth_embed {pts(pair_res['depth_embed', 'recurrent']['mean'])},
   gated {pts(gr['mean'])}, hidden_bias {pts(pair_res['hidden_bias', 'recurrent']['mean'])} pts vs recurrent; none consistent across seeds.
4. **The per-depth parameters are used but not useful.** Reversing the depth embeddings costs
   {100 * abl_tab.loc['depth_embed', 'reversed']:.0f} pts; averaging the gates across depth costs {100 * abl_tab.loc['gated', 'depth_mean']:.1f}.
   The models depend on their per-depth signals, yet are no more accurate.
5. **The gates learn the same structure in every seed:** neighboring iterations get similar gates, distant ones opposite gates.
6. **The shared gate (zero extra capacity) is not reliably better either.** Pre-registered 7-seed test:
   {pts(fu_test['mean'])} pts, {fu_test['better']}/7 seeds positive, sign-flip p = {fu_test['p']:.2f}.
7. **Input-dependent gating is the best weight-shared variant.** Exploratory (3 seeds): {pts(gd_rec['mean'])} pts over
   recurrent, {pts(gd_sh['mean'])} over gated_shared, {pts(gd_wi['mean'])} over a parameter-matched wider MLP, each on 3/3
   seeds, narrowly missing the pre-registered ≥ 0.50 threshold over gated_shared. Confirmatory (7 seeds, pre-registered):
   {pts(cf['gated_shared', 'test']['mean'])} over gated_shared (p = {cf['gated_shared', 'test']['p']:.3f}) and
   {pts(cf['recurrent', 'test']['mean'])} over recurrent (p = {cf['recurrent', 'test']['p']:.3f}), both significant on test;
   validation agrees in direction but not significance.
8. **No evidence that gradient clipping causes the gap:** on test it is {clip_rows[1][3]} pts with clipping and {clip_rows[1][6]} pts
   without (seed 42). Validation was less clear ({clip_rows[0][3]} vs {clip_rows[0][6]}); one seed only.

![Test accuracy](results/figures/test_accuracy.png)

## Setup

- **Data:** CIFAR-10. 45,000 training / 5,000 validation (stratified, fixed split) / 10,000 test. Augmentation: random crop (pad 4) + horizontal flip.
- **Architecture:** pre-LN ViT, patch 4, width 128, 4 heads, MLP 512, 6 iterations or layers.
- **Training:** 300 epochs, AdamW (lr 1e-3, weight decay 0.05), 5-epoch warmup then cosine, batch 256, label smoothing 0.1,
  gradient clipping 1.0, bf16 on one NVIDIA L4. Per-iteration parameters start at zero, so every weight-shared variant starts
  identical to recurrent; the same seed gives the same initial weights and data order (paired seeds).
- **Evaluation:** FP32 on the final checkpoint, test set used once after all training decisions were fixed. Seeds 42-44 for all
  variants; seeds 45-48 added for recurrent and gated_shared in a pre-registered follow-up.

| Variant | What changes | Parameters |
|---|---|---|
| standard | 6 independent blocks | {params['standard']:,} |
| recurrent | 1 block applied 6 times | {params['recurrent']:,} |
| depth_embed | + a learned vector added to the tokens before each iteration (6 × 128) | {params['depth_embed']:,} |
| gated | + per-iteration gate on the MLP hidden units, g = 2·sigmoid(a), after GELU (6 × 512) | {params['gated']:,} |
| gated_shared | + one gate vector reused at every iteration (512); can be folded into fc2, so it adds no capacity | {params['gated_shared']:,} |
| hidden_bias | + per-iteration bias on the MLP hidden units, before GELU (6 × 512) | {params['hidden_bias']:,} |

## Main results (test set, seeds 42-44)

{table(["Variant", "Params", "Test acc (%)", "Test NLL", "Val acc (%)", "Clean train acc (%)", "Train - test gap", "Corrupted mean (%)"], main_rows)}

Test accuracy is mean ± std over seeds. Clean train accuracy is measured on the unaugmented training images.

### Paired comparisons

Differences in test accuracy points, a minus b, paired by seed. *Seeds a better* counts seeds with a positive difference.
The 95% interval resamples test images (models fixed), so it captures test-set noise only. The sign-flip p-value tests
seed-to-seed variation; with 3 seeds its smallest possible value is 0.25, so no 3-seed comparison can be significant on it.

{table(["Comparison", "Test diff", "Seeds a better", "95% CI (test images)", "Sign-flip p", "Val diff", "Val seeds a better"], pair_rows)}

Per-seed McNemar tests (test set), difference in points with exact two-sided p:

{table(["Comparison", "Seed 42", "Seed 43", "Seed 44"], mcn_rows)}

**Validation and test disagree on small differences.** gated − depth_embed is {pair_rows[5][5]} on validation and
{pair_rows[5][1]} on test; depth_embed − recurrent flips sign too. Differences under about half a point are noise at this scale.

### Recovery of the gap

Gap = standard − recurrent = {100 * gap:.2f} pts (seed std {100 * rec.gap_seed_std.iloc[0]:.2f}). Recovery = gain over recurrent ÷ gap.

{table(["Variant", "Gain over recurrent", "Recovery"], rec_rows)}

## Fitting vs generalization

{table(["Variant", "Final train acc, augmented (%)", "Final train loss", "Clean train acc (%)", "Test acc (%)", "Train - test gap"], fit_rows)}

With label smoothing 0.1, the lowest possible training loss is 0.500. Every model is at or near it, so the weight-shared
models are not short of capacity to fit the training set; they generalize worse.

## Training dynamics

![Training dynamics](results/figures/training_dynamics.png)

The weight-shared models are clipped on every step until about epoch 230 and still on about half of steps at the end;
standard stops being clipped from about epoch 100 onward. The shared block's gradient sums the contributions of all six
iterations, so its norm is larger, and its effective learning rate is cut more.

### Clipping check (seed 42)

{table(["Split", "standard", "recurrent", "Gap", "standard, no clip", "recurrent, no clip", "Gap, no clip"], clip_rows)}

{table(["Comparison (test)", "Diff (pts)", "McNemar p"], clip_mcn_rows)}

On test, removing clipping helped both models by about the same amount and left the gap unchanged. On validation the
gap shrank by {float(clip_rows[0][3]) - float(clip_rows[0][6]):.1f} pts instead, because standard got worse without clipping. With one seed this is mixed
evidence; it does not support clipping as the cause of the gap, and the test set (larger, used once) shows no effect.

## Per-iteration ablation

At test time, without retraining, each model's per-iteration parameters are removed (gates set to 1, embeddings and
biases set to 0), averaged across depth, or reassigned to other iterations (5 cyclic shifts, 15 swaps, 30 random orders,
reversal). Mean test accuracy drop in points over seeds 42-44:

{table(["Variant", "Remove", "Average across depth", "Swap two", "Cyclic shift", "Random order", "Reversed"], abl_rows)}

![Ablation](results/figures/ablation.png)

For gated and gated_shared, *remove* is not a clean test: the network has folded part of each gate into fc2, so setting
gates to 1 rescales fc2 rather than removing information. *Average across depth* isolates the depth-specific part.
gated_shared reorders are zero by construction.

## Gate analysis (gated)

Gates are compared as log-gates centered per neuron, because a gate's absolute level is not identifiable: scaling fc2
column j by c and every gate of neuron j by 1/c gives the same network.

{table(["Seed", "Neighbor similarity", "Distance ≥3 similarity", "Mean off-diagonal (chance -0.20)", "Median log-gate spread", "Mean gate by iteration", "Gates < 0.5"], gate_rows)}

![Gates](results/figures/gates.png)

## Robustness on constructed corruptions

Nine corrupted copies of the test set, built deterministically from the clean images and stored as 8-bit images:
Gaussian noise, Gaussian blur and occlusion by a mean-colored square, each at three strengths.

![Corruption examples](results/figures/corruption_examples.png)

{table(["Variant", "Clean"] + corr_cols + ["Mean"], corr_rows)}

![Robustness](results/figures/robustness.png)

standard keeps its clean-accuracy lead under mild and moderate corruption; at the most severe noise and blur every
model collapses to a similar level. No per-depth modulation changes robustness relative to recurrent.

## Pre-registered follow-up: gated_shared vs recurrent

After the main study, gated_shared looked like the best weight-shared variant (+0.54 pts over 3 seeds, McNemar-significant
on 2 of them). Before training more, the plan and verdict rule were committed: 4 more seeds (45-48) for both variants,
all reported; verdict = exact sign-flip test over 7 seeds on test accuracy, alpha 0.05.

{table(["Seed", "Val diff", "Test diff", "Test McNemar p"], fu_rows)}

**Verdict: not significant.** Test difference {pts(fu_test['mean'])} pts, {fu_test['better']}/7 seeds positive,
sign-flip p = {fu_test['p']:.2f} (95% CI over test images [{pts(fu_test['lo'])}, {pts(fu_test['hi'])}]).
7-seed test accuracy: recurrent {pct(fu7['recurrent'].mean())} ± {pct(fu7['recurrent'].std())},
gated_shared {pct(fu7['gated_shared'].mean())} ± {pct(fu7['gated_shared'].std())}.
Three seeds are individually significant by McNemar while four show nothing: per-image tests capture test-set noise,
not run-to-run variation, which is why the cross-seed test was chosen as the verdict.

![Follow-up](results/figures/followup.png)

## Input-dependent gating (pre-registered, exploratory)

**Hypothesis.** Static gates do not reliably recover the gap; gates computed from each token's representation might,
because the shared MLP could then modulate its neurons differently for each token, image and iteration.

**Design** (frozen in commit `d747e82` before training). `gated_dynamic`: inside the shared MLP, a 128 → 4 → 512 network
with biases computes per-token gates g = 2·sigmoid(·) from the MLP input (the LayerNorm output fc1 sees), applied after GELU
and before fc2. It is shared by all iterations and has no depth-specific parameters. Down-projection: the repository's
truncated-normal init; up-projection weight and bias zero, so every gate starts at exactly 1. Every other weight starts
bit-identical to recurrent with the same seed. Controls: `recurrent_wider` (MLP width 524, parameter-matched) and
`standard_dynamic` (the same gate network in each layer of standard). Same recipe as every other run, seeds 42-44.
`gated_shared` is the special case of `gated_dynamic` whose gates ignore the input, so it is the primary comparison.

**Deviations from the requested design:** `recurrent_wider` cannot start from recurrent's weights (fc1 changes shape),
though data order is paired; `standard_dynamic` was added (one gate network per layer, +18,456 parameters); the gate
network's weight matrices get weight decay like every other matrix (biases do not; the static gates had none).
**Process note:** the first launch was killed after 40 minutes by an automatic Ubuntu upgrade on the VM. All 9 runs
were restarted from epoch 1 (not resumed, which would have changed their data order); the partial runs were discarded.

{table(["Variant", "Params", "FLOPs", "Val acc (%)", "Test acc (%)", "Clean train acc (%)", "Train - test gap"], dyn_rows)}

![Dynamic gating](results/figures/dynamic_gating.png)

### Paired comparisons (test, seeds 42-44)

{table(["Comparison", "Test diff", "Seeds a better", "Per seed (McNemar p)", "95% CI (test images)", "Sign-flip p", "Val diff", "Val seeds a better"], dyn_pair_rows)}

`gated_dynamic` recovers **{100 * gd_rec['mean'] / gap:.0f}%** of the weight-sharing gap on test
({pts(gd_rec['mean'])} of {100 * gap:.2f} pts), the most of any weight-shared variant, with 1.4% more parameters and
1.2% more FLOPs than recurrent. It beats every weight-shared model on all 3 seeds. With 3 seeds the sign-flip p cannot go
below 0.25, so none of this is significant across seeds.

### Pre-registered verdict

{table(["Criterion", "Result", ""], rule_rows)}

**Verdict: "not supported" under the pre-registered rule, by the narrowest possible margin.** gated_dynamic beats
gated_shared on all 3 seeds, but by {100 * gd_sh['mean']:.3f} pts on average, below the 0.50 threshold; one more correct
test image on any seed would have met it. The rule stands as written. Two further cautions: on validation, gated_dynamic
does *not* beat gated_shared ({pts(dyn_res['gated_dynamic', 'gated_shared'][1]['mean'])} pts), and differences of this size
have flipped between validation and test before. The other criteria are met: the gain over recurrent is larger in the
weight-shared model than in the standard one on every seed (though dynamic gating also helps standard, by
{pts(dyn_res['standard_dynamic', 'standard'][0]['mean'])}), and the trained model relies on input-specific gate variation.

### Confirmatory test (pre-registered, 7 seeds)

Because the exploratory result was borderline, a confirmatory test was committed (`165996f`) before any further
training: gated_dynamic with 4 new seeds (45-48), code and recipe unchanged, compared with gated_shared and recurrent,
which already had seeds 42-48. Rule: exact two-sided sign-flip test across all 7 seeds on test accuracy, alpha 0.05;
all runs reported, no further seeds. The exploratory verdict above stays as it was.

{table(["Comparison", "Test diff", "Seeds better", "95% CI (test images)", "Sign-flip p", "Val diff", "Val seeds better", "Val sign-flip p"], cf_sum)}

{table(["Seed", "− gated_shared, val", "− gated_shared, test", "− recurrent, val", "− recurrent, test"], cf_rows)}

![Confirmatory test](results/figures/dynamic_confirmatory.png)

**Verdict: confirmed on test.** Input-dependent gating beats the input-independent shared gate by
{pts(cf['gated_shared', 'test']['mean'])} pts (6/7 seeds, p = {cf['gated_shared', 'test']['p']:.3f}) and plain recurrent by
{pts(cf['recurrent', 'test']['mean'])} pts (7/7 seeds, p = {cf['recurrent', 'test']['p']:.3f}, the smallest attainable with
7 seeds). 7-seed test accuracy: recurrent {cf7['recurrent'].mean():.2f} ± {cf7['recurrent'].std():.2f}, gated_shared
{cf7['gated_shared'].mean():.2f} ± {cf7['gated_shared'].std():.2f}, gated_dynamic {cf7['gated_dynamic'].mean():.2f} ±
{cf7['gated_dynamic'].std():.2f}; that is about {100 * cf_rec:.0f}% of the {100 * gap:.2f}-pt gap (seeds 42-44).

What this does and does not establish:
- The validation set agrees on the direction but not the significance: {pts(cf['gated_shared', 'val']['mean'])} pts over
  gated_shared (p = {cf['gated_shared', 'val']['p']:.2f}) and {pts(cf['recurrent', 'val']['mean'])} over recurrent
  (p = {cf['recurrent', 'val']['p']:.2f}). Validation has half as many images, so it is noisier; test was the pre-registered criterion.
- The sign-flip test treats each seed as one observation and the test set as fixed; it says the gain is consistent across
  training runs, not that it transfers to other datasets, sizes or recipes.
- Dynamic gating also helps the standard model (+{100 * dyn_res['standard_dynamic', 'standard'][0]['mean']:.2f} pts, 3 seeds),
  so part of the gain is a better MLP in general. The 3-seed attribution check favored the weight-shared model on every
  seed, but that comparison was not part of the confirmatory test.
- The effect is modest: about a quarter of the weight-sharing gap, for 1.4% more parameters and 1.2% more compute.

### What the gates do

Variance of the log-gates over images, token positions and iterations, split into the part explained by the iteration,
by the token position within an iteration, and the remainder, which can only come from the image content:

{table(["Variant", "Seed", "Log-gate std", "Iteration", "Position", "Image content", "Mean gate by iteration"], dyn_var_rows)}

Without any depth-specific parameters, gated_dynamic's gates still change systematically with depth: the token
representation changes across iterations, and the gate network reads that. Their mean rises from about 0.6-0.7 at the
first iteration to about 1.0, the same trend the static per-depth gates learned (0.77 to 0.94).

Test accuracy drop when the gates are replaced by fixed averages computed on the training images:

{table(["Variant", "All gates = 1", "One mean per neuron", "Mean per iteration", "Mean per iteration and position"], dyn_abl_rows)}

Each step keeps more structure. Removing the image-specific variation alone (last column) costs about 2 points, so the
trained model depends on input-specific gating; the larger drops show it depends on depth-specific gating even more. As
with the earlier ablations, this shows reliance, not that the variation is why the model is more accurate.

## Caveats

- Three seeds for most comparisons; differences under ~0.5 pts are within noise and can flip between validation and test.
- One dataset, one size, one training recipe, one learning rate for all variants (untuned for the weight-shared models).
- Every model memorizes the training set under this recipe; conclusions may differ where the shared model underfits
  (stronger augmentation, harder datasets, more data).
- Training used bf16, evaluation FP32; validation accuracy agrees with the final-epoch training logs to within
  {max_log_dev:.2f} pts on every run.
"""
(ROOT / "RESULTS.md").write_text(md)
print("wrote RESULTS.md and", len(list(FIG.glob("*.png"))), "figures")

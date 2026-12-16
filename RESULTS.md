# DepthGate: results

Working summary of every experiment so far, generated from the files in `results/` (repo state `1ad8f29`).
This is the detailed record of every experiment and comparison; the paper summarizes it.
Regenerate it with `uv run python make_results_report.py`.

**Question.** Can lightweight, depth-specific neuron gating recover the accuracy a recurrent (weight-shared)
ViT loses relative to a standard ViT, without adding many parameters?

**Short answer: static gating, no; input-dependent gating, yes, modestly.** Sharing one block across 6 iterations
costs **3.4 points** of CIFAR-10 test accuracy. Static per-depth gating recovers
**6%** of that gap (+0.22 pts, not significant), and no other static
modulation does reliably better. Gates computed from each token's input recover about **26%**
(+0.87 pts over recurrent, 7/7 seeds, p = 0.016) and beat an
input-independent gate by +0.54 pts (6/7 seeds, p = 0.031)
in a pre-registered 7-seed test ([details](#input-dependent-gating-pre-registered-exploratory)).

## Key findings

1. **Weight sharing has a clear, stable cost.** standard 81.32% vs recurrent 77.93% on test
   (3.39 ± 0.21 pts over 3 seeds; McNemar p < 0.001 on every seed). The recurrent model keeps
   96% of the accuracy with 18% of the
   parameters, at identical compute (167.1M FLOPs per image).
2. **The cost is generalization, not fitting.** Every model fits its training data almost perfectly (clean training accuracy
   99.8-100%, training loss at the 0.50 floor set by label smoothing). The 3.4-point gap is a generalization gap:
   the larger model generalizes better, not the smaller one fits worse.
3. **No per-depth modulation recovers the gap.** depth_embed -0.19,
   gated +0.22, hidden_bias -0.07 pts vs recurrent; none consistent across seeds.
4. **The per-depth parameters are used but not useful.** Reversing the depth embeddings costs
   61 pts; averaging the gates across depth costs 4.1.
   The models depend on their per-depth signals, yet are no more accurate.
5. **The gates learn the same structure in every seed:** neighboring iterations get similar gates, distant ones opposite gates.
6. **The shared gate (zero extra capacity) is not reliably better either.** Pre-registered 7-seed test:
   +0.33 pts, 3/7 seeds positive, sign-flip p = 0.25.
7. **Input-dependent gating is the best weight-shared variant.** Exploratory (3 seeds): +1.04 pts over
   recurrent, +0.50 over gated_shared, +1.53 over a parameter-matched wider MLP, each on 3/3
   seeds, narrowly missing the pre-registered ≥ 0.50 threshold over gated_shared. Confirmatory (7 seeds, pre-registered):
   +0.54 over gated_shared (p = 0.031) and
   +0.87 over recurrent (p = 0.016), both significant on test;
   validation agrees in direction but not significance.
8. **No evidence that gradient clipping causes the gap:** on test it is 3.48 pts with clipping and 3.36 pts
   without (seed 42). Validation was less clear (4.78 vs 3.38); one seed only.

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
| standard | 6 independent blocks | 1,205,898 |
| recurrent | 1 block applied 6 times | 214,538 |
| depth_embed | + a learned vector added to the tokens before each iteration (6 × 128) | 215,306 |
| gated | + per-iteration gate on the MLP hidden units, g = 2·sigmoid(a), after GELU (6 × 512) | 217,610 |
| gated_shared | + one gate vector reused at every iteration (512); can be folded into fc2, so it adds no capacity | 215,050 |
| hidden_bias | + per-iteration bias on the MLP hidden units, before GELU (6 × 512) | 217,610 |

## Main results (test set, seeds 42-44)

| Variant | Params | Test acc (%) | Test NLL | Val acc (%) | Clean train acc (%) | Train - test gap | Corrupted mean (%) |
|---|---|---|---|---|---|---|---|
| **standard** | 1,205,898 | 81.32 ± 0.44 | 0.752 | 81.95 | 100.00 | 18.68 | 57.42 |
| **recurrent** | 214,538 | 77.93 ± 0.46 | 0.868 | 78.44 | 99.86 | 21.93 | 54.48 |
| **depth_embed** | 215,306 | 77.74 ± 0.80 | 0.868 | 78.90 | 99.87 | 22.13 | 54.34 |
| **gated** | 217,610 | 78.15 ± 0.61 | 0.863 | 78.59 | 99.84 | 21.69 | 54.34 |
| **gated_shared** | 215,050 | 78.47 ± 0.76 | 0.843 | 79.10 | 99.86 | 21.39 | 54.59 |
| **hidden_bias** | 217,610 | 77.85 ± 0.52 | 0.859 | 78.48 | 99.85 | 21.99 | 53.93 |

Test accuracy is mean ± std over seeds. Clean train accuracy is measured on the unaugmented training images.

### Paired comparisons

Differences in test accuracy points, a minus b, paired by seed. *Seeds a better* counts seeds with a positive difference.
The 95% interval resamples test images (models fixed), so it captures test-set noise only. The sign-flip p-value tests
seed-to-seed variation; with 3 seeds its smallest possible value is 0.25, so no 3-seed comparison can be significant on it.

| Comparison | Test diff | Seeds a better | 95% CI (test images) | Sign-flip p | Val diff | Val seeds a better |
|---|---|---|---|---|---|---|
| recurrent − standard | -3.39 | 0/3 | [-3.86, -2.93] | 0.25 | -3.51 | 0/3 |
| depth_embed − recurrent | -0.19 | 1/3 | [-0.64, +0.27] | 0.75 | +0.46 | 2/3 |
| gated − recurrent | +0.22 | 2/3 | [-0.23, +0.67] | 0.50 | +0.15 | 2/3 |
| gated_shared − recurrent | +0.54 | 2/3 | [+0.09, +0.99] | 0.50 | +0.66 | 2/3 |
| hidden_bias − recurrent | -0.07 | 2/3 | [-0.52, +0.38] | 1.00 | +0.04 | 2/3 |
| gated − depth_embed | +0.41 | 3/3 | [-0.04, +0.86] | 0.25 | -0.31 | 0/3 |
| gated − gated_shared | -0.32 | 0/3 | [-0.77, +0.13] | 0.25 | -0.51 | 0/3 |
| gated − hidden_bias | +0.29 | 2/3 | [-0.15, +0.74] | 0.50 | +0.11 | 2/3 |

Per-seed McNemar tests (test set), difference in points with exact two-sided p:

| Comparison | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| recurrent − standard | -3.48 (p=0.000) | -3.15 (p=0.000) | -3.54 (p=0.000) |
| depth_embed − recurrent | -0.29 (p=0.493) | +0.45 (p=0.271) | -0.72 (p=0.081) |
| gated − recurrent | +0.56 (p=0.173) | +0.64 (p=0.110) | -0.54 (p=0.182) |
| gated_shared − recurrent | +0.87 (p=0.031) | +1.12 (p=0.004) | -0.37 (p=0.356) |
| hidden_bias − recurrent | +0.04 (p=0.940) | +0.24 (p=0.564) | -0.50 (p=0.210) |
| gated − depth_embed | +0.85 (p=0.039) | +0.19 (p=0.645) | +0.18 (p=0.672) |
| gated − gated_shared | -0.31 (p=0.456) | -0.48 (p=0.223) | -0.17 (p=0.683) |
| gated − hidden_bias | +0.52 (p=0.207) | +0.40 (p=0.321) | -0.04 (p=0.939) |

**Validation and test disagree on small differences.** gated − depth_embed is -0.31 on validation and
+0.41 on test; depth_embed − recurrent flips sign too. Differences under about half a point are noise at this scale.

### Recovery of the gap

Gap = standard − recurrent = 3.39 pts (seed std 0.21). Recovery = gain over recurrent ÷ gap.

| Variant | Gain over recurrent | Recovery |
|---|---|---|
| depth_embed | -0.19 | -6% |
| gated | +0.22 | 6% |
| gated_shared | +0.54 | 16% |
| hidden_bias | -0.07 | -2% |

## Fitting vs generalization

| Variant | Final train acc, augmented (%) | Final train loss | Clean train acc (%) | Test acc (%) | Train - test gap |
|---|---|---|---|---|---|
| standard | 100.00 | 0.501 | 100.00 | 81.32 | 18.68 |
| recurrent | 99.79 | 0.508 | 99.86 | 77.93 | 21.93 |
| depth_embed | 99.77 | 0.508 | 99.87 | 77.74 | 22.13 |
| gated | 99.78 | 0.508 | 99.84 | 78.15 | 21.69 |
| gated_shared | 99.77 | 0.508 | 99.86 | 78.47 | 21.39 |
| hidden_bias | 99.79 | 0.508 | 99.85 | 77.85 | 21.99 |

With label smoothing 0.1, the lowest possible training loss is 0.500. Every model is at or near it, so the weight-shared
models are not short of capacity to fit the training set; they generalize worse.

## Training dynamics

![Training dynamics](results/figures/training_dynamics.png)

The weight-shared models are clipped on every step until about epoch 230 and still on about half of steps at the end;
standard stops being clipped from about epoch 100 onward. The shared block's gradient sums the contributions of all six
iterations, so its norm is larger, and its effective learning rate is cut more.

### Clipping check (seed 42)

| Split | standard | recurrent | Gap | standard, no clip | recurrent, no clip | Gap, no clip |
|---|---|---|---|---|---|---|
| val | 82.64 | 77.86 | 4.78 | 81.96 | 78.58 | 3.38 |
| test | 80.87 | 77.39 | 3.48 | 82.04 | 78.68 | 3.36 |

| Comparison (test) | Diff (pts) | McNemar p |
|---|---|---|
| recurrent_clip_inf − standard_clip_inf | -3.36 | 0.000 |
| standard_clip_inf − standard | +1.17 | 0.001 |
| recurrent_clip_inf − recurrent | +1.29 | 0.002 |

On test, removing clipping helped both models by about the same amount and left the gap unchanged. On validation the
gap shrank by 1.4 pts instead, because standard got worse without clipping. With one seed this is mixed
evidence; it does not support clipping as the cause of the gap, and the test set (larger, used once) shows no effect.

## Per-iteration ablation

At test time, without retraining, each model's per-iteration parameters are removed (gates set to 1, embeddings and
biases set to 0), averaged across depth, or reassigned to other iterations (5 cyclic shifts, 15 swaps, 30 random orders,
reversal). Mean test accuracy drop in points over seeds 42-44:

| Variant | Remove | Average across depth | Swap two | Cyclic shift | Random order | Reversed |
|---|---|---|---|---|---|---|
| depth_embed | 33.3 | 29.7 | 15.2 | 44.1 | 40.9 | 61.0 |
| gated | 11.1 | 4.1 | 2.3 | 8.0 | 6.8 | 8.6 |
| hidden_bias | 5.2 | 5.9 | 3.3 | 11.6 | 9.8 | 11.1 |
| gated_shared | 13.5 | 0.0 | — | — | — | 0.0 |

![Ablation](results/figures/ablation.png)

For gated and gated_shared, *remove* is not a clean test: the network has folded part of each gate into fc2, so setting
gates to 1 rescales fc2 rather than removing information. *Average across depth* isolates the depth-specific part.
gated_shared reorders are zero by construction.

## Gate analysis (gated)

Gates are compared as log-gates centered per neuron, because a gate's absolute level is not identifiable: scaling fc2
column j by c and every gate of neuron j by 1/c gives the same network.

| Seed | Neighbor similarity | Distance ≥3 similarity | Mean off-diagonal (chance -0.20) | Median log-gate spread | Mean gate by iteration | Gates < 0.5 |
|---|---|---|---|---|---|---|
| 42 | +0.42 | -0.57 | -0.15 | 0.19 | 0.77, 0.83, 0.88, 0.90, 0.94, 0.93 | 6.2% |
| 43 | +0.32 | -0.51 | -0.18 | 0.19 | 0.78, 0.86, 0.92, 0.94, 0.97, 0.96 | 2.5% |
| 44 | +0.35 | -0.52 | -0.17 | 0.18 | 0.77, 0.83, 0.88, 0.90, 0.94, 0.93 | 6.6% |

![Gates](results/figures/gates.png)

## Robustness on constructed corruptions

Nine corrupted copies of the test set, built deterministically from the clean images and stored as 8-bit images:
Gaussian noise, Gaussian blur and occlusion by a mean-colored square, each at three strengths.

![Corruption examples](results/figures/corruption_examples.png)

| Variant | Clean | noise_0.05 | noise_0.1 | noise_0.2 | blur_0.5 | blur_1.0 | blur_1.5 | occlude_8 | occlude_12 | occlude_16 | Mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| standard | 81.32 | 74.30 | 54.23 | 27.28 | 78.76 | 50.64 | 34.60 | 77.50 | 67.62 | 51.86 | 57.42 |
| recurrent | 77.93 | 69.92 | 50.25 | 25.98 | 74.84 | 47.93 | 34.80 | 73.24 | 63.68 | 49.65 | 54.48 |
| depth_embed | 77.74 | 69.78 | 49.46 | 28.22 | 75.01 | 46.64 | 33.19 | 73.15 | 63.61 | 50.01 | 54.34 |
| gated | 78.15 | 69.64 | 49.90 | 26.07 | 75.05 | 47.00 | 32.95 | 73.52 | 64.13 | 50.79 | 54.34 |
| gated_shared | 78.47 | 70.10 | 49.84 | 26.21 | 75.51 | 46.75 | 33.48 | 73.81 | 64.58 | 51.05 | 54.59 |
| hidden_bias | 77.85 | 69.56 | 49.06 | 26.74 | 74.72 | 45.86 | 32.68 | 73.18 | 63.64 | 49.96 | 53.93 |

![Robustness](results/figures/robustness.png)

standard keeps its clean-accuracy lead under mild and moderate corruption; at the most severe noise and blur every
model collapses to a similar level. No per-depth modulation changes robustness relative to recurrent.

## Pre-registered follow-up: gated_shared vs recurrent

After the main study, gated_shared looked like the best weight-shared variant (+0.54 pts over 3 seeds, McNemar-significant
on 2 of them). Before training more, the plan and verdict rule were committed: 4 more seeds (45-48) for both variants,
all reported; verdict = exact sign-flip test over 7 seeds on test accuracy, alpha 0.05.

| Seed | Val diff | Test diff | Test McNemar p |
|---|---|---|---|
| 42 | +1.64 | +0.87 | 0.031 |
| 43 | +1.06 | +1.12 | 0.004 |
| 44 | -0.72 | -0.37 | 0.356 |
| 45 | +0.22 | -0.10 | 0.816 |
| 46 | -0.52 | -0.17 | 0.690 |
| 47 | +0.42 | -0.03 | 0.960 |
| 48 | -0.16 | +0.99 | 0.014 |

**Verdict: not significant.** Test difference +0.33 pts, 3/7 seeds positive,
sign-flip p = 0.25 (95% CI over test images [+0.04, +0.62]).
7-seed test accuracy: recurrent 77.89 ± 0.29,
gated_shared 78.22 ± 0.69.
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

| Variant | Params | FLOPs | Val acc (%) | Test acc (%) | Clean train acc (%) | Train - test gap |
|---|---|---|---|---|---|---|
| standard | 1,205,898 | 167.1M | 81.95 ± 0.60 | 81.32 ± 0.44 | 100.00 | 18.68 |
| standard_dynamic | 1,224,354 | 169.1M | 82.38 ± 0.50 | 81.94 ± 0.20 | 100.00 | 18.06 |
| recurrent | 214,538 | 167.1M | 78.44 ± 0.59 | 77.93 ± 0.46 | 99.86 | 21.93 |
| recurrent_wider | 217,622 | 169.5M | 77.94 ± 0.14 | 77.44 ± 0.64 | 99.83 | 22.40 |
| gated | 217,610 | 167.1M | 78.59 ± 0.48 | 78.15 ± 0.61 | 99.84 | 21.69 |
| gated_shared | 215,050 | 167.1M | 79.10 ± 0.68 | 78.47 ± 0.76 | 99.86 | 21.39 |
| **gated_dynamic** | 217,614 | 169.1M | 78.96 ± 0.61 | 78.96 ± 0.57 | 99.86 | 20.89 |

![Dynamic gating](results/figures/dynamic_gating.png)

### Paired comparisons (test, seeds 42-44)

| Comparison | Test diff | Seeds a better | Per seed (McNemar p) | 95% CI (test images) | Sign-flip p | Val diff | Val seeds a better |
|---|---|---|---|---|---|---|---|
| gated_dynamic − recurrent | +1.04 | 3/3 | +1.12 (0.005), +1.41 (0.000), +0.58 (0.145) | [+0.58, +1.48] | 0.25 | +0.52 | 2/3 |
| gated_dynamic − gated_shared | +0.50 | 3/3 | +0.25 (0.546), +0.29 (0.463), +0.95 (0.018) | [+0.06, +0.95] | 0.25 | -0.14 | 2/3 |
| gated_dynamic − recurrent_wider | +1.53 | 3/3 | +0.55 (0.188), +2.88 (0.000), +1.15 (0.005) | [+1.06, +1.98] | 0.25 | +1.02 | 3/3 |
| gated_dynamic − gated | +0.82 | 3/3 | +0.56 (0.165), +0.77 (0.052), +1.12 (0.004) | [+0.38, +1.27] | 0.25 | +0.37 | 3/3 |
| gated_dynamic − depth_embed | +1.22 | 3/3 | +1.41 (0.000), +0.96 (0.014), +1.30 (0.001) | [+0.77, +1.67] | 0.25 | +0.06 | 2/3 |
| recurrent_wider − recurrent | -0.49 | 1/3 | +0.57 (0.178), -1.47 (0.000), -0.57 (0.166) | [-0.97, -0.02] | 0.75 | -0.50 | 1/3 |
| standard_dynamic − standard | +0.63 | 3/3 | +0.85 (0.019), +0.66 (0.065), +0.37 (0.304) | [+0.24, +1.02] | 0.25 | +0.43 | 2/3 |

`gated_dynamic` recovers **31%** of the weight-sharing gap on test
(+1.04 of 3.39 pts), the most of any weight-shared variant, with 1.4% more parameters and
1.2% more FLOPs than recurrent. It beats every weight-shared model on all 3 seeds. With 3 seeds the sign-flip p cannot go
below 0.25, so none of this is significant across seeds.

### Pre-registered verdict

| Criterion | Result |  |
|---|---|---|
| Beats gated_shared on 3/3 seeds | 3/3 | ✅ |
| Mean gain over gated_shared ≥ 0.50 pts | +0.497 | ❌ |
| Beats recurrent_wider on 3/3 seeds | 3/3 | ✅ |
| Mean gain over recurrent_wider ≥ 0.50 pts | +1.53 | ✅ |
| Gain over recurrent exceeds standard_dynamic's gain over standard on 3/3 seeds | +0.27, +0.75, +0.21 | ✅ |
| Per-iteration-and-position mean gates cost ≥ 1 pt | 1.98 | ✅ |

**Verdict: "not supported" under the pre-registered rule, by the narrowest possible margin.** gated_dynamic beats
gated_shared on all 3 seeds, but by 0.497 pts on average, below the 0.50 threshold; one more correct
test image on any seed would have met it. The rule stands as written. Two further cautions: on validation, gated_dynamic
does *not* beat gated_shared (-0.14 pts), and differences of this size
have flipped between validation and test before. The other criteria are met: the gain over recurrent is larger in the
weight-shared model than in the standard one on every seed (though dynamic gating also helps standard, by
+0.63), and the trained model relies on input-specific gate variation.

### Confirmatory test (pre-registered, 7 seeds)

Because the exploratory result was borderline, a confirmatory test was committed (`165996f`) before any further
training: gated_dynamic with 4 new seeds (45-48), code and recipe unchanged, compared with gated_shared and recurrent,
which already had seeds 42-48. Rule: exact two-sided sign-flip test across all 7 seeds on test accuracy, alpha 0.05;
all runs reported, no further seeds. The exploratory verdict above stays as it was.

| Comparison | Test diff | Seeds better | 95% CI (test images) | Sign-flip p | Val diff | Val seeds better | Val sign-flip p |
|---|---|---|---|---|---|---|---|
| gated_dynamic − gated_shared | +0.54 | 6/7 | [+0.25, +0.83] | 0.031 | +0.33 | 5/7 | 0.266 |
| gated_dynamic − recurrent | +0.87 | 7/7 | [+0.57, +1.16] | 0.016 | +0.61 | 6/7 | 0.062 |

| Seed | − gated_shared, val | − gated_shared, test | − recurrent, val | − recurrent, test |
|---|---|---|---|---|
| 42 | -0.90 | +0.25 | +0.74 | +1.12 |
| 43 | +0.18 | +0.29 | +1.24 | +1.41 |
| 44 | +0.30 | +0.95 | -0.42 | +0.58 |
| 45 | +1.26 | +0.64 | +1.48 | +0.54 |
| 46 | +0.94 | +0.91 | +0.42 | +0.74 |
| 47 | -0.04 | +0.82 | +0.38 | +0.79 |
| 48 | +0.60 | -0.07 | +0.44 | +0.92 |

![Confirmatory test](results/figures/dynamic_confirmatory.png)

**Verdict: confirmed on test.** Input-dependent gating beats the input-independent shared gate by
+0.54 pts (6/7 seeds, p = 0.031) and plain recurrent by
+0.87 pts (7/7 seeds, p = 0.016, the smallest attainable with
7 seeds). 7-seed test accuracy: recurrent 77.89 ± 0.29, gated_shared
78.22 ± 0.69, gated_dynamic 78.76 ±
0.42; that is about 26% of the 3.39-pt gap (seeds 42-44).

What this does and does not establish:
- The validation set agrees on the direction but not the significance: +0.33 pts over
  gated_shared (p = 0.27) and +0.61 over recurrent
  (p = 0.06). Validation has half as many images, so it is noisier; test was the pre-registered criterion.
- The sign-flip test treats each seed as one observation and the test set as fixed; it says the gain is consistent across
  training runs, not that it transfers to other datasets, sizes or recipes.
- Dynamic gating also helps the standard model (+0.63 pts, 3 seeds),
  so part of the gain is a better MLP in general. The 3-seed attribution check favored the weight-shared model on every
  seed, but that comparison was not part of the confirmatory test.
- The effect is modest: about a quarter of the weight-sharing gap, for 1.4% more parameters and 1.2% more compute.

### What the gates do

Variance of the log-gates over images, token positions and iterations, split into the part explained by the iteration,
by the token position within an iteration, and the remainder, which can only come from the image content:

| Variant | Seed | Log-gate std | Iteration | Position | Image content | Mean gate by iteration |
|---|---|---|---|---|---|---|
| gated_dynamic | 42 | 0.38 | 33% | 14% | 54% | 0.70, 0.88, 0.96, 0.99, 1.01, 1.01 |
| gated_dynamic | 43 | 0.46 | 61% | 6% | 33% | 0.56, 0.91, 1.04, 1.04, 1.05, 1.06 |
| gated_dynamic | 44 | 0.40 | 40% | 12% | 49% | 0.68, 0.81, 0.90, 0.98, 1.03, 1.04 |
| standard_dynamic | 42 | 0.98 | 42% | 5% | 52% | 0.79, 0.89, 0.82, 0.71, 0.71, 0.80 |
| standard_dynamic | 43 | 1.03 | 42% | 6% | 52% | 0.80, 0.90, 0.72, 0.73, 0.72, 0.86 |
| standard_dynamic | 44 | 0.95 | 45% | 6% | 50% | 0.75, 0.90, 0.72, 0.75, 0.66, 0.87 |

Without any depth-specific parameters, gated_dynamic's gates still change systematically with depth: the token
representation changes across iterations, and the gate network reads that. Their mean rises from about 0.6-0.7 at the
first iteration to about 1.0, the same trend the static per-depth gates learned (0.77 to 0.94).

Test accuracy drop when the gates are replaced by fixed averages computed on the training images:

| Variant | All gates = 1 | One mean per neuron | Mean per iteration | Mean per iteration and position |
|---|---|---|---|---|
| gated_dynamic | 13.0 | 9.8 | 4.9 | 2.0 |
| standard_dynamic | 6.5 | 5.4 | 3.0 | 2.4 |

Each step keeps more structure. Removing the image-specific variation alone (last column) costs about 2 points, so the
trained model depends on input-specific gating; the larger drops show it depends on depth-specific gating even more. As
with the earlier ablations, this shows reliance, not that the variation is why the model is more accurate.

## Caveats

- Three seeds for most comparisons; differences under ~0.5 pts are within noise and can flip between validation and test.
- One dataset, one size, one training recipe, one learning rate for all variants (untuned for the weight-shared models).
- Every model memorizes the training set under this recipe; conclusions may differ where the shared model underfits
  (stronger augmentation, harder datasets, more data).
- Training used bf16, evaluation FP32; validation accuracy agrees with the final-epoch training logs to within
  0.18 pts on every run.

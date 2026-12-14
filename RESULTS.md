# DepthGate: results

Working summary of every experiment so far, generated from the files in `results/` (repo state `6308660`).
This is not the final report; `report.ipynb` will be.

**Question.** Can lightweight, depth-specific neuron gating recover the accuracy a recurrent (weight-shared)
ViT loses relative to a standard ViT, without adding many parameters?

**Short answer: no.** Sharing one block across 6 iterations costs **3.4 points** of CIFAR-10 test accuracy.
Per-depth gating recovers **6%** of that gap (+0.22 pts, not significant),
and no other per-depth or shared modulation does reliably better.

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
7. **No evidence that gradient clipping causes the gap:** on test it is 3.48 pts with clipping and 3.36 pts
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

## Caveats

- Three seeds for most comparisons; differences under ~0.5 pts are within noise and can flip between validation and test.
- One dataset, one size, one training recipe, one learning rate for all variants (untuned for the weight-shared models).
- Every model memorizes the training set under this recipe; conclusions may differ where the shared model underfits
  (stronger augmentation, harder datasets, more data).
- Training used bf16, evaluation FP32; validation accuracy agrees with the final-epoch training logs to within
  0.18 pts on every run.

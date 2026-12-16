# DepthGate

The [DepthGate paper](DepthGate.pdf) tests whether a small gate can recover accuracy lost when a Vision Transformer reuses one block six times. All models classify CIFAR-10 images. The dynamic model computes a separate scale for each hidden feature of each token using a shared 128 → 4 → 512 branch. The [presentation slides](DepthGate_slides.pdf) summarize the project.

Across seven paired seeds, plain recurrence scores 77.89%, one shared static gate scores 78.22%, and dynamic recurrence scores 78.76%. Only seeds 42 through 44 have an independent baseline. On those seeds, dynamic recurrence recovers 31% of the 3.39 percentage point gap. The pooled seven seed analysis includes the first three runs. See [RESULTS.md](RESULTS.md) for the experiment history.

## Setup

Use Python 3.12 or later and [uv](https://docs.astral.sh/uv/). Run these commands at the repository root.

```bash
uv sync
uv run python check_env.py
```

Training used NVIDIA L4 GPUs with bfloat16 autocasting. The training script can also select MPS or CPU. Budget about 2 hours per 300 epoch run on an L4. The median was 112 minutes across 41 runs, including validation. The logs total 93.4 run hours. Several jobs shared the same GPU, so the sum overcounts elapsed GPU time.

## Verify saved results without training

Run this from the repository root. It reads the predicted class for each image directly. It requires no model checkpoint or GPU.

```bash
uv run python - <<'PY'
from pathlib import Path
from itertools import product
import numpy as np

root = Path('results/eval/test/runs')
scores = {}
labels = None
for model in ('recurrent','gated_shared','gated_dynamic'):
    counts = []
    for seed in range(42,49):
        with np.load(root / f'cifar10_{model}_seed{seed}' / 'predictions.npz') as z:
            if labels is None:
                labels = z['labels']
            assert np.array_equal(labels,z['labels']) and len(labels)==10000
            counts.append(int((z['pred']==labels).sum()))
    scores[model] = np.array(counts)
    print(model, round(np.mean(counts)/100, 3), '%')
for baseline in ('gated_shared','recurrent'):
    diff = scores['gated_dynamic'] - scores[baseline]
    signs = np.array(list(product([-1,1],repeat=len(diff))))
    p = np.mean(abs(signs @ diff) >= abs(diff.sum()))
    print('vs',baseline,'gain in points',diff.mean()/100,'two sided p',p)
PY
```

## Download the trained checkpoints

The final checkpoints of all 41 runs are attached to the [weights-v1 release](https://github.com/david-samtani/DepthGate/releases/tag/weights-v1) (59 MB). They are the exact files behind the reported results. Run this from the repository root. It places each model at `checkpoints/<run name>/final.pt`, where evaluation looks for it, and checks every file against its recorded SHA-256 hash.

```bash
curl -L https://github.com/david-samtani/DepthGate/releases/download/weights-v1/depthgate_checkpoints.tar.gz | tar -xz
shasum -a 256 -c checkpoints/SHA256SUMS
```

On Linux, `sha256sum -c checkpoints/SHA256SUMS` performs the same check. To recompute the test accuracy of one reported model, here the seed 42 dynamic recurrent model at 78.51%, run:

```bash
uv run python evaluate.py --split test --out results/release_smoke cifar10_gated_dynamic_seed42
```

## Run the demo

After downloading the checkpoints, run the seed 42 recurrent and dynamic recurrent models on all 10,000 CIFAR-10 test images. The script prints both accuracies (77.39% and 78.51%) and checks every prediction against the saved evaluation. It then shows eight test images drawn with a fixed seed, plots the average dynamic gate at each of the six iterations and prints the seven seed comparison from the saved predictions.

```bash
uv run python demo.py
```

Add `--save demo.png` to write the figure to a file instead of opening a window, or `--image-seed 1` to draw different test images.

## Train and evaluate a small example

Allow roughly 2 minutes on a laptop as a planning estimate, excluding installation and the initial [CIFAR-10 download](https://www.cs.toronto.edu/~kriz/cifar.html) (163 MB for the Python archive). The full example has no recorded laptop benchmark. For context, validation alone took 43 to 49 seconds on MPS for the seven dynamic recurrent checkpoints. CPU timings may differ.

The following example runs 20 batches per epoch for two epochs, saves a model and evaluates it on the validation split. The smoke tag isolates the run from the reported models. The evaluation includes gate ablations and may take longer than the short training run.

```bash
uv run python train.py --variant gated_dynamic --seed 42 --epochs 2 --warmup-epochs 1 --max-steps-per-epoch 20 --tag smoke
uv run python evaluate.py --split val --out results/eval_smoke cifar10_gated_dynamic_seed42_smoke
```

For a smaller evaluation batch, add `--batch-size 128`. To continue interrupted training, use the same training arguments with `--resume`.

## Reproduce all 41 training runs

Use a fresh working copy. Training under the original run names writes new logs into the tracked results directories. The commands below run one training job at a time in Bash. The full study uses 300 epochs per run.

```bash
set -e
for seed in 42 43 44; do
  for model in standard recurrent depth_embed gated gated_shared hidden_bias gated_dynamic recurrent_wider standard_dynamic; do
    uv run python train.py --variant "$model" --seed "$seed" --num-workers 2 --resume
  done
done
for seed in 45 46 47 48; do
  for model in recurrent gated_shared gated_dynamic; do
    uv run python train.py --variant "$model" --seed "$seed" --num-workers 2 --resume
  done
done
for model in standard recurrent; do
  uv run python train.py --variant "$model" --seed 42 --grad-clip inf --tag clip_inf --num-workers 2 --resume
done
uv run python evaluate.py --split val --force
uv run python evaluate.py --split test --force
uv run python make_results_report.py
```

Evaluation reads local final checkpoints from `checkpoints/`. The report generator also needs the three static depth gate checkpoints for the heatmap. To evaluate the reported models without retraining, [download the released checkpoints](#download-the-trained-checkpoints) instead. The original study used the final epoch for comparisons. Seeds and a fixed split support pairing, but device differences can change numerical results.

## Paper terminology

| Model in the paper | Variant in the code |
|---|---|
| Independent | standard |
| Recurrent | recurrent |
| Depth embedding | depth_embed |
| Depth gate | gated |
| Shared gate | gated_shared |
| Hidden bias | hidden_bias |
| Dynamic recurrent | gated_dynamic |
| Wider recurrent | recurrent_wider |
| Independent + dynamic | standard_dynamic |

The two runs without clipping use the standard and recurrent variants with the suffix named clip_inf.

## Reproduce the paper from saved results

The experiments were frozen at [2c21dca](https://github.com/david-samtani/DepthGate/tree/2c21dca9356004e50f649fb5e6c0ec1f9bee4834). Use the current checkout for the reproduction commands below. The repository includes predictions and metrics. Repeating inference requires the [released checkpoints](#download-the-trained-checkpoints) or local training. Reading the tables and plotting the paper figures requires only the saved results.

* Table 1 uses seeds 42 through 44 from the validation and test runs.csv files. Exclude the two runs without clipping. Group by model and use the sample standard deviation.
* Tables 2 and 4 use [test ablations](results/eval/test/ablation.csv) for the same three seeds. Average acc_drop by group and kind, then multiply by 100 for percentage points. The full recurrent analysis in Figure 5 uses all seven seeds.
* Table 3 uses paired accuracy differences on seeds 42 through 44, seeds 45 through 48 and all seven seeds. The code below reconstructs the three comparisons from the saved scores.

~~~bash
uv run python - <<'PY'
import numpy as np
import pandas as pd
from itertools import product
for split in ('val','test'):
    runs = pd.read_csv(f'results/eval/{split}/runs.csv')
    counts = (runs.acc * runs.n_images).round().astype(int)
    scores = runs.assign(correct=counts).pivot(index='seed', columns='group', values='correct')
    for comparator in ('gated_shared','recurrent'):
        diff = scores.gated_dynamic - scores[comparator]
        for subset in (diff.loc[42:44],diff.loc[45:48],diff):
            signs = np.array(list(product([-1,1], repeat=len(subset))))
            p = np.mean(abs(signs @ subset.to_numpy()) >= abs(subset.sum()))
            print(split,comparator,list(subset.index),100*subset.mean()/runs.n_images.iloc[0],p)
PY
~~~

Run the paper plotting script from the repository root with the project environment. It writes the four plots to the ignored `figures/` directory. Figure 1 is drawn directly in LaTeX. The plots correspond to the training curves, static gate similarity, paired gains and dynamic ablations. The separate make_results_report.py script regenerates RESULTS.md and its original figures.

~~~bash
uv run python plot_figures.py
~~~

## Files

* [models.py](models.py) defines the shared and independent models. The static depth gate is named `gated`. The input dependent variant is `gated_dynamic`.
* [config.py](config.py) and [data.py](data.py) define training settings and the fixed split.
* [train.py](train.py) logs loss, accuracy and gradient clipping each epoch.
* [evaluate.py](evaluate.py) computes paired statistics, corruption accuracy and gate interventions.
* [demo.py](demo.py) runs two released checkpoints on the test set and plots the dynamic gate.
* [Test runs](results/eval/test/runs.csv) and [validation runs](results/eval/val/runs.csv) contain the aggregate metrics per checkpoint.

## Attribution

David Samtani, COMS W4995, Columbia University. This project uses [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) through [TorchVision](https://pytorch.org/vision/stable/) and builds on [ViT](https://arxiv.org/abs/2010.11929), [Universal Transformers](https://arxiv.org/abs/1807.03819), [activation rescaling](https://arxiv.org/abs/2205.05638) and [gated feedforward networks](https://arxiv.org/abs/2002.05202). See the [paper](DepthGate.pdf) for the full references.

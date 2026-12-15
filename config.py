"""Experiment configuration.

Holds the architecture hyperparameters shared by all models, the variant switches
(weight sharing, depth embedding, neuron gating and its controls, input-dependent
gating and its controls), the training hyperparameters and the seed. Each run saves
its config alongside its results so it can be reproduced exactly.
"""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

VARIANTS = (
    "standard", "recurrent", "depth_embed", "gated", "gated_shared", "hidden_bias",
    "gated_dynamic", "standard_dynamic", "recurrent_wider",
)

# Bottleneck width of the input-dependent gate network: embed_dim -> rank -> mlp_dim.
DYNAMIC_GATE_RANK = 4


@dataclass
class ExperimentConfig:
    """Settings that define an experiment. Must match across runs except `variant` and `seed`."""

    # Data
    dataset: str = "cifar10"
    num_classes: int = 10
    image_size: int = 32
    in_channels: int = 3
    mean: tuple[float, ...] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, ...] = (0.2470, 0.2435, 0.2616)
    crop_padding: int = 4
    val_size: int = 5000
    split_seed: int = 0

    # Architecture
    patch_size: int = 4
    embed_dim: int = 128
    num_heads: int = 4
    mlp_dim: int = 512
    depth: int = 6
    variant: str = "standard"

    # Training
    epochs: int = 300
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 0.05
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_epochs: int = 5
    label_smoothing: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42

    def __post_init__(self):
        # JSON round-trips tuples as lists.
        self.mean, self.std, self.betas = tuple(self.mean), tuple(self.std), tuple(self.betas)

        if self.variant not in VARIANTS:
            raise ValueError(f"variant must be one of {VARIANTS}, got {self.variant!r}")
        if self.embed_dim % self.num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        if self.image_size % self.patch_size:
            raise ValueError("image_size must be divisible by patch_size")
        if self.val_size % self.num_classes:
            raise ValueError("val_size must be divisible by num_classes for a stratified split")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("warmup_epochs must be in [0, epochs)")

    @property
    def num_patches(self) -> int:
        return (self.image_size // self.patch_size) ** 2

    @property
    def seq_len(self) -> int:
        return self.num_patches + 1

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def share_weights(self) -> bool:
        return self.variant not in ("standard", "standard_dynamic")

    @property
    def mlp_hidden_dim(self) -> int:
        """MLP width. recurrent_wider adds the fewest hidden neurons whose parameters
        cover those of the dynamic gate network, as a parameter-matched control."""
        if self.variant != "recurrent_wider":
            return self.mlp_dim
        gate_params = (self.embed_dim + 1) * DYNAMIC_GATE_RANK + (DYNAMIC_GATE_RANK + 1) * self.mlp_dim
        params_per_neuron = 2 * self.embed_dim + 1  # a row of fc1 with its bias, and a column of fc2
        return self.mlp_dim + math.ceil(gate_params / params_per_neuron)

    @property
    def use_dynamic_gates(self) -> bool:
        """Gates computed from each token's MLP input, by a network inside the block."""
        return self.variant in ("gated_dynamic", "standard_dynamic")

    @property
    def use_depth_embed(self) -> bool:
        return self.variant == "depth_embed"

    @property
    def use_gates(self) -> bool:
        return self.variant in ("gated", "gated_shared")

    @property
    def num_gate_vectors(self) -> int:
        """One gate vector per iteration, or a single vector reused at every iteration."""
        return self.depth if self.variant == "gated" else 1

    @property
    def use_hidden_bias(self) -> bool:
        return self.variant == "hidden_bias"

    @property
    def run_name(self) -> str:
        return f"{self.dataset}_{self.variant}_seed{self.seed}"


@dataclass
class RuntimeConfig:
    """Machine-specific settings. Can differ between machines without affecting results."""

    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2


def save_config(path, exp: ExperimentConfig, runtime: RuntimeConfig) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"experiment": asdict(exp), "runtime": asdict(runtime)}, indent=2))


def load_config(path) -> tuple[ExperimentConfig, RuntimeConfig]:
    d = json.loads(Path(path).read_text())
    return ExperimentConfig(**d["experiment"]), RuntimeConfig(**d["runtime"])

"""Report the Python/PyTorch environment and verify the accelerator works.

Usage:
    uv run python check_env.py                  # local machine
    uv run python check_env.py --require-cuda   # GPU machines: exit 1 if CUDA is unusable
"""

import argparse
import os
import platform
import sys

import torch
import torchvision


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-cuda", action="store_true")
    args = parser.parse_args()

    print(f"python       {platform.python_version()} ({platform.platform()})")
    print(f"cpus         {os.cpu_count()}")
    print(f"torch        {torch.__version__} (CUDA build: {torch.version.cuda or 'none'})")
    print(f"torchvision  {torchvision.__version__}")
    print(f"cuda         {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  [{i}] {props.name}, {props.total_memory / 2**30:.1f} GiB, sm_{props.major}{props.minor}")
        print(f"  bf16       {torch.cuda.is_bf16_supported()}")
    print(f"mps          {torch.backends.mps.is_available()}")

    device = pick_device()
    print(f"device       {device}")

    if args.require_cuda and device.type != "cuda":
        sys.exit(
            "CUDA required but unavailable. Compare the driver version from nvidia-smi "
            "with the CUDA build above (CUDA 13 needs driver >= 580)."
        )

    layer = torch.nn.Linear(128, 128).to(device)
    loss = layer(torch.randn(64, 128, device=device)).pow(2).mean()
    loss.backward()
    assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
    print(f"forward/backward on {device}: ok")


if __name__ == "__main__":
    main()

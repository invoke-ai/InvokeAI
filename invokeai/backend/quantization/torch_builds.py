"""Exact PyTorch builds validated for narrowly qualified accelerator paths."""

import platform

import torch

LINUX_GB10_DEVICE_PROFILE = ("NVIDIA GB10", (12, 1), "580.178.04")
WINDOWS_N1X_DEVICE_PROFILE = ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", (12, 1), "621.47")


def is_windows_n1x_build() -> bool:
    # TorchVersion equality parses and normalizes both operands. Only exact build strings qualify.
    return (
        str(torch.__version__) == "2.14.0+cu134"
        and torch.version.cuda == "13.4"
        and torch.version.hip is None
        and platform.system() == "Windows"
        and platform.machine() in {"ARM64", "aarch64"}
    )


def is_windows_rtx5090_build() -> bool:
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.cuda == "13.0"
        and torch.version.hip is None
        and platform.system() == "Windows"
        and platform.machine() in {"AMD64", "x86_64"}
    )


def is_linux_gb10_build() -> bool:
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.cuda == "13.0"
        and torch.version.hip is None
        and platform.system() == "Linux"
        and platform.machine() == "aarch64"
    )

"""Exact PyTorch builds validated for narrowly qualified accelerator paths."""

import platform

import torch


def is_windows_n1x_build() -> bool:
    # TorchVersion equality parses and normalizes both operands. Only exact build strings qualify.
    return (
        str(torch.__version__) == "2.14.0+cu134"
        and torch.version.cuda == "13.4"
        and torch.version.hip is None
        and platform.system() == "Windows"
        and platform.machine() in {"ARM64", "aarch64"}
    )


def is_linux_gb10_build() -> bool:
    return (
        str(torch.__version__) == "2.14.1+cu130"
        and torch.version.cuda == "13.0"
        and torch.version.hip is None
        and platform.system() == "Linux"
        and platform.machine() == "aarch64"
    )

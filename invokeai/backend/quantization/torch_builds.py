"""Exact PyTorch builds validated for narrowly qualified accelerator paths."""

import platform

import torch

LINUX_GB10_DEVICE_PROFILE = ("NVIDIA GB10", (12, 1), "580.178.04")
WINDOWS_N1X_DEVICE_PROFILE = ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", (12, 1), "621.47")

_NVFP4_X64_BUILD_DRIVERS = {
    ("Windows", "AMD64", "2.14.1+cu130", "13.0"): "621.47",
    ("Windows", "x86_64", "2.14.1+cu130", "13.0"): "621.47",
    ("Linux", "x86_64", "2.14.1+cu130", "13.0"): "620.70.06",
}


def nvfp4_driver_for_build() -> str | None:
    if torch.version.hip is not None:
        return None
    if is_linux_gb10_build():
        return LINUX_GB10_DEVICE_PROFILE[2]
    if is_windows_n1x_build():
        return WINDOWS_N1X_DEVICE_PROFILE[2]
    return _NVFP4_X64_BUILD_DRIVERS.get(
        (platform.system(), platform.machine(), str(torch.__version__), torch.version.cuda)
    )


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

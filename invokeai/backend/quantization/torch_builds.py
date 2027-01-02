"""Exact PyTorch builds validated for narrowly qualified accelerator paths."""

import functools
import os
import platform
import re

import torch

LINUX_GB10_DEVICE_PROFILE = ("NVIDIA GB10", (12, 1), "580.178.04")
WINDOWS_N1X_DEVICE_PROFILE = ("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)", (12, 1), "621.47")

RTX50_DESKTOP_DEVICE_NAMES = (
    "NVIDIA GeForce RTX 5050",
    "NVIDIA GeForce RTX 5060",
    "NVIDIA GeForce RTX 5060 Ti",
    "NVIDIA GeForce RTX 5070",
    "NVIDIA GeForce RTX 5070 Ti",
    "NVIDIA GeForce RTX 5080",
    "NVIDIA GeForce RTX 5090",
    "NVIDIA GeForce RTX 5090 D",
    "NVIDIA GeForce RTX 5090 D v2",
)

_STANDARD_WSL2_RELEASE = re.compile(r"\d+(?:\.\d+){2,3}-microsoft-standard-wsl2", re.IGNORECASE | re.ASCII)
_WSL2_NVFP4_DEVICE_PROFILES = {
    "aarch64": (("NVIDIA RTX Spark N1X (6144-core Blackwell RTX GPU)",), (12, 1), "621.47"),
    "x86_64": (RTX50_DESKTOP_DEVICE_NAMES, (12, 0), "621.47"),
}

_NVFP4_X64_BUILD_DRIVERS = {
    ("Windows", "AMD64", "2.14.1+cu130", "13.0"): "621.47",
    ("Windows", "x86_64", "2.14.1+cu130", "13.0"): "621.47",
    ("Linux", "x86_64", "2.14.1+cu130", "13.0"): "620.70.06",
}


@functools.cache
def _has_wsl_gpu_bridge() -> bool:
    return os.path.exists("/dev/dxg")


def is_wsl() -> bool:
    if platform.system() != "Linux":
        return False
    release = platform.release().lower()
    # Custom kernels can omit WSL release markers while exposing the Windows GPU bridge.
    return "microsoft" in release or "wsl" in release or _has_wsl_gpu_bridge()


def wsl2_nvfp4_profile_for_build() -> tuple[tuple[str, ...], tuple[int, int], str] | None:
    """Return the allowed GPU names, exact SM and Windows host driver for this WSL2 guest."""
    if (
        platform.system() == "Linux"
        and _STANDARD_WSL2_RELEASE.fullmatch(platform.release()) is not None
        and str(torch.__version__) == "2.14.1+cu130"
        and torch.version.cuda == "13.0"
        and torch.version.hip is None
    ):
        return _WSL2_NVFP4_DEVICE_PROFILES.get(platform.machine())
    return None


def nvfp4_driver_for_build() -> str | None:
    # NVML in WSL reports the Windows host driver, outside the native minimums.
    if torch.version.hip is not None or is_wsl():
        return None
    if is_linux_gb10_build():
        return LINUX_GB10_DEVICE_PROFILE[2]
    if is_windows_n1x_build():
        return WINDOWS_N1X_DEVICE_PROFILE[2]
    return _NVFP4_X64_BUILD_DRIVERS.get(
        (platform.system(), platform.machine(), str(torch.__version__), torch.version.cuda)
    )


def nvfp4_driver_comparison(driver: str | None) -> int | None:
    """Compare a platform's NVML driver version with its validated NVFP4 minimum.

    Return -1 below, 0 equal, 1 above, or None for an unsupported build or malformed version.
    Linux NVML versions may omit the zero patch component; Windows versions have two components.
    """
    minimum = nvfp4_driver_for_build()
    if minimum is None or not isinstance(driver, str):
        return None
    parts = driver.split(".")
    minimum_parts = minimum.split(".")
    component_counts = {len(minimum_parts)}
    if platform.system() == "Linux":
        component_counts.add(len(minimum_parts) - 1)
    if len(parts) not in component_counts or not all(part.isascii() and part.isdigit() for part in parts):
        return None
    if len(parts) < len(minimum_parts):
        parts.append("0")
    try:
        actual, baseline = tuple(map(int, parts)), tuple(map(int, minimum_parts))
    except ValueError:
        return None
    return (actual > baseline) - (actual < baseline)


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


def is_discrete_cuda_build() -> bool:
    if (str(torch.__version__), torch.version.cuda, torch.version.hip) != ("2.14.1+cu130", "13.0", None):
        return False
    system, machine = platform.system(), platform.machine()
    return (system == "Linux" and machine == "x86_64") or (system == "Windows" and machine in {"AMD64", "x86_64"})

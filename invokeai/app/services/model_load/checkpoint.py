from pathlib import Path
from typing import Any, Callable

from picklescan.scanner import scan_file_path
from torch import load as torch_load

from invokeai.app.services.config import InvokeAIAppConfig


def load_torch_checkpoint(checkpoint: Path, app_config: InvokeAIAppConfig, warn: Callable[[str], None]) -> Any:
    """Scan a local PyTorch checkpoint before loading its weights onto the CPU."""
    scan_result = scan_file_path(checkpoint)
    if scan_result.infected_files != 0:
        if app_config.unsafe_disable_picklescan:
            warn(
                f"Model at {checkpoint} is potentially infected by malware, but picklescan is disabled. "
                "Proceeding with caution."
            )
        else:
            raise Exception(f"The model at {checkpoint} is potentially infected by malware. Aborting load.")
    if scan_result.scan_err:
        if app_config.unsafe_disable_picklescan:
            warn(
                f"Error scanning model at {checkpoint} for malware, but picklescan is disabled. "
                "Proceeding with caution."
            )
        else:
            raise Exception(f"Error scanning model at {checkpoint} for malware. Aborting load.")

    return torch_load(checkpoint, map_location="cpu")

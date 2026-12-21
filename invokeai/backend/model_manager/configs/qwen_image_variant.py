"""Name-based recognition of Qwen-Image-Edit-2511 single files.

The loader turns on `zero_cond_t` for such a file, and the model load service compares the same value across a
record change to decide whether a cached transformer is stale, so both call this one function.
"""

import re
from pathlib import Path
from typing import Any

from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelFormat, ModelType, QwenImageVariantType

# "2511" as a standalone number, so `qwen_image_edit_2511_fp8` and `Qwen-Image-Edit-2511-Lightning` match but a
# longer number such as `25110` does not.
_EDIT_2511_TOKEN_RE = re.compile(r"(?:^|[^0-9])2511(?:[^0-9]|$)")


def names_qwen_image_edit_2511(config: Any) -> bool:
    """Whether a single-file Qwen Image Edit record's file stem or model name carries a standalone "2511".

    Only the checkpoint and GGUF main configs read this; any other config (Diffusers, other families that also have
    an "edit" variant) is False, so renaming it never counts as a load-affecting change.
    """
    if (
        getattr(config, "base", None) != BaseModelType.QwenImage
        or getattr(config, "type", None) != ModelType.Main
        or getattr(config, "format", None) not in (ModelFormat.Checkpoint, ModelFormat.GGUFQuantized)
        or getattr(config, "variant", None) != QwenImageVariantType.Edit
    ):
        return False
    return any(_EDIT_2511_TOKEN_RE.search(name) for name in (Path(config.path).stem, config.name))

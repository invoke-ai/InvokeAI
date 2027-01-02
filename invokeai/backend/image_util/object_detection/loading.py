from pathlib import Path
from typing import TypeVar

import torch
from transformers import PreTrainedModel

ModelT = TypeVar("ModelT", bound=PreTrainedModel)


def from_pretrained_complete(model_class: type[ModelT], model_path: Path) -> ModelT:
    """Load a detector in float32 from its folder's safetensors, only if they hold every weight it has.

    `from_pretrained` would initialize a missing or wrongly shaped weight at random and say so only in a log."""
    model, info = model_class.from_pretrained(
        model_path,
        local_files_only=True,
        use_safetensors=True,
        dtype=torch.float32,
        output_loading_info=True,
        # Reported below together with the missing ones, instead of transformers' own error.
        ignore_mismatched_sizes=True,
    )
    # A batch norm's counter is not used in eval mode, and some exports leave it out.
    missing = [key for key in info["missing_keys"] if not key.endswith(".num_batches_tracked")]
    unusable = sorted(missing) + sorted(key for key, *_ in info["mismatched_keys"])
    if unusable:
        raise ValueError(
            f"{model_path.name} lacks {len(unusable)} weight(s) of {model_class.__name__}, or holds them in another "
            f"shape, e.g. {unusable[:3]}: loading it would initialize them at random."
        )
    return model.eval()

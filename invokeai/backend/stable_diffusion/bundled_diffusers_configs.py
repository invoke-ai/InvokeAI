"""Diffusers configs for single-file SD 1.x / 2.x / SDXL checkpoints and their ControlNets, bundled so loading needs
no network.

`from_single_file` without a ``config`` detects the checkpoint type, maps it to a Hugging Face repo and fetches that
repo's config files on every load. The configs are fixed per type, so they ship in ``diffusers_configs/`` (see its
README for provenance) and are handed to diffusers as a local ``config`` folder.
"""

import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from diffusers.loaders.single_file_utils import infer_diffusers_model_type

from invokeai.backend.clip.clip_text_encoder import CLIP_TOKENIZER_DIR
from invokeai.backend.model_manager.model_on_disk import ModelOnDisk
from invokeai.backend.util.bundled_tokenizer import expand_gzip_member
from invokeai.backend.util.logging import InvokeAILogger

_BUNDLE_DIR = Path(__file__).parent / "diffusers_configs"

# diffusers model type -> bundled folder, named after the repo diffusers' DIFFUSERS_DEFAULT_PIPELINE_PATHS maps the
# type to. The two SD 2.x repos were deleted from the Hub; the folders hold copies from community mirrors.
_BUNDLED_FOLDERS = {
    "v1": "stable-diffusion-v1-5--stable-diffusion-v1-5",
    "inpainting": "stable-diffusion-v1-5--stable-diffusion-inpainting",
    "v2": "sd2-community--stable-diffusion-2-1",
    "inpainting_v2": "sd2-community--stable-diffusion-2-inpainting",
    "xl_base": "stabilityai--stable-diffusion-xl-base-1.0",
    "xl_inpaint": "diffusers--stable-diffusion-xl-1.0-inpainting-0.1",
    "xl_refiner": "stabilityai--stable-diffusion-xl-refiner-1.0",
    # ControlNet folders hold only the model's config.json.
    "controlnet": "lllyasviel--control_v11p_sd15_canny",
    "controlnet_xl_large": "diffusers--controlnet-canny-sdxl-1.0",
    "controlnet_xl_mid": "diffusers--controlnet-canny-sdxl-1.0-mid",
    "controlnet_xl_small": "diffusers--controlnet-canny-sdxl-1.0-small",
}

# Only the tokenizers' vocabulary and merges are shared, never CLIP's own tokenizer_config.json or
# special_tokens_map.json: they differ from the SD repos' (e.g. `<|endoftext|>` is `normalized` there).
_CLIP_VOCABULARY_MEMBERS = ("vocab.json.gz", "merges.txt.gz")


def _copy_writable(source: Path, dest: Path) -> None:
    """Copy the file tree ``source`` to ``dest`` without its permissions.

    An installed package can be read-only (a Nix store, say). ``shutil.copytree`` keeps the folders' mode, which would
    stop the vocabulary from being written into the copy.
    """
    dest.mkdir()
    for path in source.iterdir():
        if path.is_dir():
            _copy_writable(path, dest / path.name)
        else:
            shutil.copyfile(path, dest / path.name)


@contextmanager
def bundled_diffusers_config(checkpoint: Path) -> Iterator[Path | None]:
    """Stage the bundled diffusers config for ``checkpoint`` and yield its folder, for ``from_single_file(config=...)``.

    Yields None when the checkpoint's type has no bundled config; the caller then loads it as before, with diffusers'
    default config lookup. The folder is deleted on exit: diffusers parses everything while building the pipeline.

    The type comes from diffusers' own detection, not InvokeAI's base/variant, so the bundled config is the one
    diffusers would have fetched and every load stays what it was. Detection reads only tensor shapes.
    """
    state_dict = ModelOnDisk(checkpoint).load_state_dict()
    while "state_dict" in state_dict:  # as diffusers unwraps nested training checkpoints
        state_dict = state_dict["state_dict"]
    model_type = infer_diffusers_model_type(state_dict)
    folder = _BUNDLED_FOLDERS.get(model_type)
    if folder is None:
        InvokeAILogger.get_logger().info(
            f"No bundled diffusers config for diffusers model type '{model_type}'; "
            "it loads with diffusers' default config lookup."
        )
        yield None
        return

    with tempfile.TemporaryDirectory() as tmp:
        staged = Path(tmp) / folder
        _copy_writable(_BUNDLE_DIR / folder, staged)
        model_index_file = staged / "model_index.json"
        model_index = json.loads(model_index_file.read_text(encoding="utf-8")) if model_index_file.exists() else {}
        for component, entry in model_index.items():
            if entry == ["transformers", "CLIPTokenizer"]:
                for member in _CLIP_VOCABULARY_MEMBERS:
                    expand_gzip_member(CLIP_TOKENIZER_DIR / member, staged / component)
        yield staged

"""NSFW detection through the invoking worker's model cache.

The ``models=None`` path is retained for compatibility. It keeps a standalone checker outside the cache and holds
``_INIT_LOCK`` across its forward pass. New invocation code should use the managed path.
"""

import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
from huggingface_hub import snapshot_download
from PIL import Image, ImageFilter
from transformers import AutoImageProcessor

import invokeai.backend.util.logging as logger
from invokeai.app.services.config.config_default import get_config
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_fs
from invokeai.backend.util.devices import TorchDevice
from invokeai.backend.util.ram import reraise_allocation_failure

if TYPE_CHECKING:
    from invokeai.app.services.shared.invocation_context import ModelsInterface
    from invokeai.backend.model_manager.load.load_base import LoadedModelWithoutConfig

repo_id = "CompVis/stable-diffusion-safety-checker"
CHECKER_PATH = "core/convert/stable-diffusion-safety-checker"

# Serializes the lazy init below. Lock ordering: this is acquired BEFORE
# MODEL_LOAD_LOCK, never after (see _ModelLoadReadWriteLock), matching the
# service-lock -> MODEL_LOAD_LOCK order used by ImageIndexService.
_INIT_LOCK = threading.Lock()


class _CheckerUnavailable(Exception):
    """Checker initialization failed, distinct from cancellation or a refusal by the model manager."""


class SafetyChecker:
    feature_extractor = None
    # Only callers without an invocation context use the standalone checker.
    safety_checker = None
    _fallback_path: Path | None = None

    @classmethod
    def _load_safety_checker(cls, models: "ModelsInterface | None" = None) -> "LoadedModelWithoutConfig | None":
        # Serialize installation across workers, including the first save, but never hold
        # MODEL_LOAD_LOCK during the download or while persisting the weights.
        with _INIT_LOCK:
            if models is None and cls.safety_checker is not None and cls.feature_extractor is not None:
                return None
            try:
                model_path = get_config().models_path / CHECKER_PATH
                source = model_path if model_path.exists() else cls._fallback_path or Path(snapshot_download(repo_id))
                processor = cls.feature_extractor or AutoImageProcessor.from_pretrained(source)
            except Exception as e:
                reraise_allocation_failure(e)
                logger.warning(f"Could not load NSFW checker: {e}")
                return None

            def build_checker(_: Path) -> StableDiffusionSafetyChecker:
                try:
                    return StableDiffusionSafetyChecker.from_pretrained(source)
                except Exception as e:
                    reraise_allocation_failure(e)
                    raise _CheckerUnavailable(str(e)) from e

            try:
                if models is None:
                    with MODEL_LOAD_LOCK.write_lock():
                        checker = build_checker(source)
                    cls.safety_checker = checker
                    loaded = None
                else:
                    # Key the first load by its final path, but admit the actual snapshot before it is installed.
                    loaded = models.load_local_model(
                        model_path,
                        loader=build_checker,
                        estimate_host_bytes=lambda _: calc_model_size_by_fs(source),
                    )
                    checker = loaded.model
            except _CheckerUnavailable as e:
                logger.warning(f"Could not load NSFW checker: {e}")
                return None
            cls.feature_extractor = processor
            if source != model_path and cls._fallback_path is None:
                try:
                    cls._persist_checker(processor, checker, model_path)
                except Exception as e:
                    # Reuse the downloaded snapshot if this install cannot persist a copy.
                    cls._fallback_path = source
                    logger.warning(f"Could not cache NSFW checker to {model_path}: {e}")
            return loaded

    @classmethod
    def _persist_checker(cls, feature_extractor, safety_checker, model_path: Path) -> None:
        """Write the checker into `model_path` atomically.

        `save_pretrained()` creates its own destination, so writing the two objects
        straight into `model_path` would make that directory exist as soon as the FIRST
        save lands. Any later failure — a raising construction, a full disk, a killed
        process — would then leave a weightless directory that the `model_path.exists()`
        branch of `_load_safety_checker` trusts forever: the image processor loads, the
        checker doesn't, the exception is swallowed, and `has_nsfw_concept()` reports a
        missing checker as "not NSFW", so every image ships unblurred and the download is
        never retried. Staging into a sibling directory and renaming makes the install
        either complete or absent, never half-present.
        """
        model_path.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(dir=model_path.parent, prefix=f".{model_path.name}.tmp-"))
        try:
            feature_extractor.save_pretrained(staging)
            safety_checker.save_pretrained(staging)
            # Atomic on a single filesystem, and staging is a sibling of the target.
            os.replace(staging, model_path)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise

    @classmethod
    def has_nsfw_concept(cls, image: Image.Image, *, models: "ModelsInterface | None" = None) -> bool:
        loaded = cls._load_safety_checker(models)
        if models is not None:
            if loaded is None:
                return False
            with loaded as checker:
                return cls._check(image, checker, loaded.compute_device)

        # Legacy callers share a movable model. Keep its placement stable through the forward.
        with _INIT_LOCK:
            if cls.safety_checker is None or cls.feature_extractor is None:
                return False
            device = TorchDevice.choose_torch_device()
            with MODEL_LOAD_LOCK.read_lock():
                cls.safety_checker.to(device)
            return cls._check(image, cls.safety_checker, device)

    @classmethod
    def _check(cls, image: Image.Image, checker, device) -> bool:
        features = cls.feature_extractor([image], return_tensors="pt")
        features.to(device)
        x_image = np.array(image, dtype=np.float32) / 255.0
        x_image = x_image[None].transpose(0, 3, 1, 2)
        _, has_nsfw_concept = checker(images=x_image, clip_input=features.pixel_values)
        return has_nsfw_concept[0]

    @classmethod
    def blur_if_nsfw(cls, image: Image.Image, *, models: "ModelsInterface | None" = None) -> Image.Image:
        if cls.has_nsfw_concept(image, models=models):
            logger.warning("A potentially NSFW image has been detected. Image will be blurred.")
            blurry_image = image.filter(filter=ImageFilter.GaussianBlur(radius=32))
            caution = cls._get_caution_img()
            # Center the caution image on the blurred image
            x = (blurry_image.width - caution.width) // 2
            y = (blurry_image.height - caution.height) // 2
            blurry_image.paste(caution, (x, y), caution)
            image = blurry_image

        return image

    @classmethod
    def _get_caution_img(cls) -> Image.Image:
        import invokeai.app.assets.images as image_assets

        caution = Image.open(Path(image_assets.__path__[0]) / "caution.png")
        return caution.resize((caution.width // 2, caution.height // 2))

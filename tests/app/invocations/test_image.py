import errno
import importlib.util
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy
import pytest
import torch
from PIL import Image, ImageFilter
from transformers import BatchFeature

import invokeai.backend.image_util.safety_checker as safety
from invokeai.app.invocations.fields import BoundingBoxField
from invokeai.app.invocations.image import (
    ApplyMaskToImageInvocation,
    CanvasPasteBackInvocation,
    CanvasV2MaskAndCropInvocation,
    ImageChannelMultiplyInvocation,
    ImageChannelOffsetInvocation,
    ImageField,
    ImageHueAdjustmentInvocation,
    ImageNSFWBlurInvocation,
    ImagePasteInvocation,
    MaskFromAlphaInvocation,
    OklabUnsharpMaskInvocation,
    OklchImageHueAdjustmentInvocation,
    PasteImageIntoBoundingBoxInvocation,
)
from invokeai.app.invocations.primitives import ImageCollectionInvocation
from invokeai.app.services.model_load import ModelLoadService
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.app.services.shared.invocation_context import ModelsInterface
from invokeai.backend.image_util.color_conversion import (
    linear_srgb_from_oklab,
    linear_srgb_from_oklch,
    linear_srgb_from_srgb,
    okhsl_from_srgb,
    oklab_from_linear_srgb,
    oklch_from_oklab,
    srgb_from_hsl,
    srgb_from_linear_srgb,
    srgb_from_okhsl,
)
from invokeai.backend.model_manager.load.model_cache.model_cache import MODEL_LOAD_LOCK, ModelCache
from invokeai.backend.util.devices import TorchDevice

_COMPOSITION_NODES_SPEC = importlib.util.spec_from_file_location(
    "invokeai.app.invocations.composition_nodes",
    Path(__file__).resolve().parents[3] / "invokeai/app/invocations/composition-nodes.py",
)
assert _COMPOSITION_NODES_SPEC is not None
assert _COMPOSITION_NODES_SPEC.loader is not None
composition_nodes = importlib.util.module_from_spec(_COMPOSITION_NODES_SPEC)
_COMPOSITION_NODES_SPEC.loader.exec_module(composition_nodes)
InvokeAdjustImageHuePlusInvocation = composition_nodes.InvokeAdjustImageHuePlusInvocation
InvokeImageBlendInvocation = composition_nodes.InvokeImageBlendInvocation
InvokeImageDilateOrErodeInvocation = composition_nodes.InvokeImageDilateOrErodeInvocation
InvokeImageValueThresholdsInvocation = composition_nodes.InvokeImageValueThresholdsInvocation


def _build_context(input_image: Image.Image) -> MagicMock:
    context = MagicMock()
    context.images.get_pil.return_value = input_image
    context.images.save.side_effect = lambda image: SimpleNamespace(
        image_name="out", width=image.width, height=image.height
    )
    return context


@pytest.mark.parametrize("error", [CanceledException, torch.OutOfMemoryError])
def test_nsfw_invocation_does_not_save_an_unchecked_image_on_cancellation_or_refused_admission(
    error, mm2_app_config, monkeypatch
):
    (mm2_app_config.models_path / safety.CHECKER_PATH).mkdir(parents=True)
    monkeypatch.setattr(safety, "get_config", lambda: mm2_app_config)
    monkeypatch.setattr(safety.SafetyChecker, "feature_extractor", object())
    context = _build_context(Image.new("RGB", (16, 16)))
    context.models.load_local_model.side_effect = error
    with pytest.raises(error):
        ImageNSFWBlurInvocation(image=ImageField(image_name="in")).invoke(context)
    context.images.save.assert_not_called()


@pytest.mark.parametrize(
    "component, error, expected",
    [
        (safety.AutoImageProcessor, OSError(errno.ENOMEM, "allocation failed"), MemoryError),
        (safety.StableDiffusionSafetyChecker, MemoryError("allocation failed"), torch.OutOfMemoryError),
        (safety.StableDiffusionSafetyChecker, torch.OutOfMemoryError("allocation failed"), torch.OutOfMemoryError),
    ],
)
def test_nsfw_invocation_does_not_save_an_unchecked_image_on_allocation_failure(
    component, error, expected, mm2_app_config, mm2_loader, monkeypatch
):
    (mm2_app_config.models_path / safety.CHECKER_PATH).mkdir(parents=True)
    monkeypatch.setattr(safety, "get_config", lambda: mm2_app_config)
    monkeypatch.setattr(safety.SafetyChecker, "feature_extractor", None)
    monkeypatch.setattr(safety.AutoImageProcessor, "from_pretrained", lambda path: object())
    monkeypatch.setattr(component, "from_pretrained", MagicMock(side_effect=error))
    context = _build_context(Image.new("RGB", (16, 16)))
    services = SimpleNamespace(model_manager=SimpleNamespace(load=mm2_loader))
    context.models = ModelsInterface(services, None, context.util)
    with pytest.raises(expected, match="allocation failed"):
        ImageNSFWBlurInvocation(image=ImageField(image_name="in")).invoke(context)
    context.images.save.assert_not_called()


@pytest.mark.parametrize("save_fails", [False, True])
def test_nsfw_invocation_protects_each_workers_checker_through_inference(
    mm2_app_config, monkeypatch, tmp_path, save_fails
):
    model_path = mm2_app_config.models_path / safety.CHECKER_PATH
    downloads = []
    checkers = []
    checking = threading.Barrier(2)

    def download(repo):
        assert not MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
        downloads.append(repo)
        return str(tmp_path)

    class Processor:
        def __call__(self, images, return_tensors):
            return BatchFeature({"pixel_values": torch.tensor([images[0].getpixel((0, 0))[0]])})

        def save_pretrained(self, path):
            (path / "preprocessor_config.json").touch()

    class Checker(torch.nn.Module):
        def __init__(self, path):
            super().__init__()
            assert MODEL_LOAD_LOCK.write_lock_held_by_current_thread()
            self.register_buffer("weight", torch.ones(1))
            checkers.append(weakref.ref(self))

        def save_pretrained(self, path):
            if save_fails:
                raise OSError("disk full")
            (path / "model.safetensors").touch()

        def forward(self, images, clip_input):
            cache = loader.ram_cache
            assert cache.get(str(model_path)).cached_model.model is self
            assert cache.clear_unlocked().models_cleared == 0
            checking.wait(timeout=10)
            return images, [bool((self.weight * clip_input).item())]

    monkeypatch.setattr(safety, "get_config", lambda: mm2_app_config)
    monkeypatch.setattr(safety, "snapshot_download", download)
    monkeypatch.setattr(safety.AutoImageProcessor, "from_pretrained", lambda path: Processor())
    monkeypatch.setattr(safety.StableDiffusionSafetyChecker, "from_pretrained", Checker)
    monkeypatch.setattr(safety.SafetyChecker, "feature_extractor", None)
    monkeypatch.setattr(safety.SafetyChecker, "safety_checker", None)
    monkeypatch.setattr(safety.SafetyChecker, "_fallback_path", None)
    caches = {
        key: ModelCache(0, False, False, execution_device="cpu", shared_cpu_weights=None) for key in ("cpu:0", "cpu:1")
    }
    loader = ModelLoadService(mm2_app_config, caches["cpu:0"], ram_caches=caches)
    services = SimpleNamespace(model_manager=SimpleNamespace(load=loader))

    def invoke(key):
        TorchDevice.set_session_device(key)
        try:
            flagged = key == "cpu:0"
            image = Image.new("RGB", (16, 16), "white" if flagged else "black")
            context = _build_context(image)
            context.models = ModelsInterface(services, None, context.util)
            ImageNSFWBlurInvocation(image=ImageField(image_name="in")).invoke(context)
            assert (context.images.save.call_args.kwargs["image"] is not image) == flagged
        finally:
            TorchDevice.clear_session_device()

    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(invoke, caches))
            list(pool.map(invoke, caches))
        assert downloads == [safety.repo_id]
        if save_fails:
            assert not list(model_path.parent.iterdir())
        else:
            assert (model_path / "model.safetensors").exists()
        assert len(checkers) == 2
        for cache in caches.values():
            assert cache.clear_unlocked().models_cleared == 1
        assert all(ref() is None for ref in checkers)
    finally:
        for cache in caches.values():
            cache.shutdown()


def _max_abs_diff_uint8(left: Image.Image, right: Image.Image) -> int:
    left_arr = numpy.asarray(left, dtype=numpy.int16)
    right_arr = numpy.asarray(right, dtype=numpy.int16)
    return int(numpy.abs(left_arr - right_arr).max())


def _invoke_mask_from_alpha(input_image: Image.Image, invert: bool = False, expected_mode: str = "L") -> list[int]:
    context = MagicMock()
    # Like the real context, convert to the requested mode.
    context.images.get_pil.side_effect = lambda image_name, mode=None: (
        input_image.convert(mode) if mode else input_image.copy()
    )
    context.images.save.side_effect = lambda image, image_category: SimpleNamespace(
        image_name="out", width=image.width, height=image.height
    )

    MaskFromAlphaInvocation(image=ImageField(image_name="in"), invert=invert).invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    assert saved_image.mode == expected_mode
    return numpy.asarray(saved_image).reshape(-1).tolist()


def test_mask_from_alpha_uses_the_alpha_channel() -> None:
    input_image = Image.new("RGBA", (3, 1))
    input_image.putdata([(10, 20, 30, 0), (10, 20, 30, 128), (10, 20, 30, 255)])

    assert _invoke_mask_from_alpha(input_image) == [0, 128, 255]
    assert _invoke_mask_from_alpha(input_image, invert=True) == [255, 127, 0]


def test_mask_from_alpha_uses_the_alpha_channel_of_a_grayscale_image_with_alpha() -> None:
    input_image = Image.new("LA", (3, 1))
    input_image.putdata([(10, 0), (10, 128), (10, 255)])

    assert _invoke_mask_from_alpha(input_image) == [0, 128, 255]
    assert _invoke_mask_from_alpha(input_image, invert=True) == [255, 127, 0]


def test_mask_from_alpha_uses_a_grayscale_image_as_the_mask() -> None:
    input_image = Image.new("L", (3, 1))
    input_image.putdata([0, 64, 200])

    assert _invoke_mask_from_alpha(input_image) == [0, 64, 200]
    assert _invoke_mask_from_alpha(input_image, invert=True) == [255, 191, 55]


def test_mask_from_alpha_uses_a_one_bit_image_as_the_mask() -> None:
    input_image = Image.new("1", (3, 1))
    input_image.putdata([0, 255, 0])

    assert _invoke_mask_from_alpha(input_image) == [0, 255, 0]
    assert _invoke_mask_from_alpha(input_image, invert=True) == [255, 0, 255]


def test_mask_from_alpha_uses_a_16_bit_grayscale_image_as_the_mask() -> None:
    input_image = Image.fromarray(numpy.array([[0, 300, 40000]], dtype=numpy.uint16))
    assert input_image.mode == "I;16"

    assert _invoke_mask_from_alpha(input_image, expected_mode="I;16") == [0, 300, 40000]


def test_mask_from_alpha_treats_an_rgb_image_as_opaque() -> None:
    input_image = Image.new("RGB", (3, 1))
    input_image.putdata([(255, 0, 0), (0, 255, 0), (0, 0, 64)])

    assert _invoke_mask_from_alpha(input_image) == [255, 255, 255]
    assert _invoke_mask_from_alpha(input_image, invert=True) == [0, 0, 0]


def test_mask_from_alpha_uses_palette_transparency() -> None:
    palette_image = Image.new("P", (3, 1))
    palette_image.putpalette([0, 0, 0, 255, 255, 255])
    palette_image.putdata([0, 1, 0])
    palette_image.info["transparency"] = 0

    assert _invoke_mask_from_alpha(palette_image) == [0, 255, 0]


def _invoke_image_paste(
    base: Image.Image, image: Image.Image, mask: Image.Image | None, x: int = 1, y: int = 1
) -> numpy.ndarray:
    images = {"base": base, "image": image}
    if mask is not None:
        images["mask"] = mask
    context = MagicMock()
    context.images.get_pil.side_effect = lambda image_name, mode=None: images[image_name].convert(mode)
    context.images.save.side_effect = lambda image: SimpleNamespace(
        image_name="out", width=image.width, height=image.height
    )

    ImagePasteInvocation(
        base_image=ImageField(image_name="base"),
        image=ImageField(image_name="image"),
        mask=ImageField(image_name="mask") if mask is not None else None,
        x=x,
        y=y,
    ).invoke(context)
    return numpy.asarray(context.images.save.call_args.kwargs["image"], dtype=numpy.int16)


@pytest.mark.parametrize(
    ("base_color", "expected"),
    [
        # Half-strength red over opaque white is pink, not a darkened red.
        ((255, 255, 255, 255), (255, 128, 128, 255)),
        # Over a transparent base the pasted color stays red; only its alpha follows the mask.
        ((0, 0, 0, 0), (255, 0, 0, 127)),
    ],
)
def test_image_paste_soft_mask_blends_without_darkening(
    base_color: tuple[int, int, int, int], expected: tuple[int, int, int, int]
) -> None:
    result = _invoke_image_paste(
        Image.new("RGBA", (4, 4), base_color),
        Image.new("RGBA", (2, 2), (255, 0, 0, 255)),
        # The node inverts the mask: 128 pastes the image at 127/255 strength.
        Image.new("L", (2, 2), 128),
    )

    pasted = result[1:3, 1:3].reshape(-1, 4)
    assert numpy.abs(pasted - numpy.array(expected)).max() <= 1
    # Pixels outside the pasted image keep the base color.
    assert tuple(result[0, 0]) == base_color


def test_image_paste_soft_mask_scales_the_pasted_image_alpha() -> None:
    # A half-transparent source under a half-strength mask ends up at a quarter alpha, still pure red.
    result = _invoke_image_paste(
        Image.new("RGBA", (4, 4), (0, 0, 0, 0)),
        Image.new("RGBA", (2, 2), (255, 0, 0, 128)),
        Image.new("L", (2, 2), 128),
    )

    pasted = result[1:3, 1:3].reshape(-1, 4)
    assert numpy.abs(pasted - numpy.array((255, 0, 0, 64))).max() <= 1


@pytest.mark.parametrize(
    ("mask_value", "expected"),
    [
        # Black keeps the pasted image as is, including its own alpha.
        (0, (255, 0, 0, 255)),
        # White leaves the base untouched.
        (255, (0, 0, 255, 255)),
    ],
)
def test_image_paste_hard_mask_values_paste_fully_or_not_at_all(
    mask_value: int, expected: tuple[int, int, int, int]
) -> None:
    result = _invoke_image_paste(
        Image.new("RGBA", (4, 4), (0, 0, 255, 255)),
        Image.new("RGBA", (2, 2), (255, 0, 0, 255)),
        Image.new("L", (2, 2), mask_value),
    )

    assert (result[1:3, 1:3].reshape(-1, 4) == numpy.array(expected)).all()


@pytest.mark.parametrize("mask_size", [(3, 3), (1, 1), (2, 3)])
def test_image_paste_rejects_a_mask_that_does_not_match_the_image_size(mask_size: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="does not match image size"):
        _invoke_image_paste(
            Image.new("RGBA", (4, 4), (0, 0, 255, 255)),
            Image.new("RGBA", (2, 2), (255, 0, 0, 255)),
            Image.new("L", mask_size, 0),
        )


def _apply_mask_context(image: Image.Image, mask: Image.Image) -> MagicMock:
    context = _build_context(image)
    images = {"image": image, "mask": mask}
    context.images.get_pil.side_effect = lambda image_name, mode: images[image_name].convert(mode)
    return context


@pytest.mark.parametrize(
    ("source_alpha", "options", "expected"),
    [
        ([0, 128, 255, 64], {}, [255, 128, 0, 255]),
        ([0, 128, 255, 64], {"invert_mask": True}, [0, 127, 255, 0]),
        ([0, 128, 255, 64], {"multiply_alpha": True}, [0, 64, 0, 64]),
        ([0, 128, 255, 64], {"multiply_alpha": True, "invert_mask": True}, [0, 63, 255, 0]),
        (None, {}, [255, 128, 0, 255]),
        (None, {"invert_mask": True}, [0, 127, 255, 0]),
    ],
    ids=["rgba", "rgba-inverted", "multiply", "multiply-inverted", "rgb", "rgb-inverted"],
)
def test_apply_mask_to_image_alpha(
    source_alpha: list[int] | None, options: dict[str, bool], expected: list[int]
) -> None:
    image = Image.new("RGB", (4, 1), (27, 140, 230))
    if source_alpha is not None:
        alpha = Image.new("L", image.size)
        alpha.putdata(source_alpha)
        image.putalpha(alpha)
    mask = Image.new("L", image.size)
    mask.putdata([255, 128, 0, 255])
    context = _apply_mask_context(image, mask)

    ApplyMaskToImageInvocation(
        image=ImageField(image_name="image"), mask=ImageField(image_name="mask"), **options
    ).invoke(context)

    result = context.images.save.call_args.kwargs["image"]
    assert result.mode == "RGBA"
    assert [result.getpixel((x, 0)) for x in range(result.width)] == [(27, 140, 230, alpha) for alpha in expected]


@pytest.mark.parametrize(
    ("mask_size", "multiply_alpha"),
    [
        ((3, 2), False),
        ((1, 2), False),
        # ImageChops.multiply would crop this mask to the image without an error.
        ((3, 2), True),
    ],
)
def test_apply_mask_to_image_rejects_a_different_mask_size(mask_size: tuple[int, int], multiply_alpha: bool) -> None:
    context = _apply_mask_context(Image.new("RGBA", (2, 2)), Image.new("L", mask_size))

    with pytest.raises(ValueError, match="size mismatch"):
        ApplyMaskToImageInvocation(
            image=ImageField(image_name="image"),
            mask=ImageField(image_name="mask"),
            multiply_alpha=multiply_alpha,
        ).invoke(context)

    context.images.save.assert_not_called()


def _composite_context(**images: Image.Image) -> MagicMock:
    context = _build_context(images["base"])
    context.images.get_pil.side_effect = lambda image_name, mode=None: (
        images[image_name].convert(mode) if mode else images[image_name].copy()
    )
    return context


@pytest.mark.parametrize(("alpha", "expected"), [(128, (128, 0, 127, 255)), (255, (255, 0, 0, 255))])
def test_bbox_paste_composites_over_an_opaque_base(alpha: int, expected: tuple[int, int, int, int]) -> None:
    base_color = (0, 0, 255, 255)
    context = _composite_context(
        base=Image.new("RGB", (3, 2), base_color[:3]),
        overlay=Image.new("RGBA", (2, 1), (255, 0, 0, alpha)),
    )
    PasteImageIntoBoundingBoxInvocation(
        source_image=ImageField(image_name="overlay"),
        target_image=ImageField(image_name="base"),
        bounding_box=BoundingBoxField(x_min=1, y_min=1, x_max=3, y_max=2),
    ).invoke(context)
    result = context.images.save.call_args.kwargs["image"]
    assert result.size == (3, 2)
    assert numpy.asarray(result).reshape(-1, 4).tolist() == [list(base_color)] * 4 + [list(expected)] * 2


def test_bbox_paste_rejects_source_size_mismatch() -> None:
    context = _composite_context(base=Image.new("RGB", (3, 2)), overlay=Image.new("RGBA", (1, 1)))
    node = PasteImageIntoBoundingBoxInvocation(
        source_image=ImageField(image_name="overlay"),
        target_image=ImageField(image_name="base"),
        bounding_box=BoundingBoxField(x_min=1, y_min=1, x_max=3, y_max=2),
    )
    with pytest.raises(ValueError):
        node.invoke(context)
    context.images.save.assert_not_called()


@pytest.fixture(params=[CanvasPasteBackInvocation, CanvasV2MaskAndCropInvocation])
def canvas_composite(request: pytest.FixtureRequest):
    base = ImageField(image_name="base")
    overlay = ImageField(image_name="overlay")
    mask = ImageField(image_name="mask")
    if request.param is CanvasPasteBackInvocation:
        return CanvasPasteBackInvocation(source_image=base, target_image=overlay, mask=mask)
    return CanvasV2MaskAndCropInvocation(source_image=base, generated_image=overlay, mask=mask)


@pytest.mark.parametrize(
    ("base_alpha", "overlay_alpha", "expected"),
    [
        (255, 128, (64, 0, 191, 255)),
        (0, 128, (255, 0, 0, 64)),
        (64, 255, (128, 0, 127, 160)),
    ],
)
def test_canvas_composite_respects_overlay_alpha(canvas_composite, base_alpha, overlay_alpha, expected) -> None:
    base_color = (0, 0, 255, base_alpha)
    mask = Image.new("L", (2, 1), 127)
    mask.putpixel((1, 0), 255)
    context = _composite_context(
        base=Image.new("RGBA", (2, 1), base_color),
        overlay=Image.new("RGBA", (2, 1), (255, 0, 0, overlay_alpha)),
        mask=mask,
    )
    canvas_composite.invoke(context)
    result = context.images.save.call_args.kwargs["image"]
    assert numpy.asarray(result).tolist() == [[list(expected), list(base_color)]]


def test_canvas_composite_rejects_mask_size_mismatch(canvas_composite) -> None:
    context = _composite_context(
        base=Image.new("RGBA", (3, 2)),
        overlay=Image.new("RGBA", (2, 2), (255, 0, 0, 128)),
        mask=Image.new("L", (3, 2)),
    )
    with pytest.raises(ValueError):
        canvas_composite.invoke(context)
    context.images.save.assert_not_called()


def test_image_collection_invocation_preserves_existing_collection_values() -> None:
    images = [ImageField(image_name="first"), ImageField(image_name="second")]

    output = ImageCollectionInvocation(collection=images).invoke(MagicMock())

    assert output.collection == images


def test_image_collection_invocation_appends_direct_images_after_chained_collection() -> None:
    chained_images = [ImageField(image_name="chained")]
    direct_images = [ImageField(image_name="direct_1"), ImageField(image_name="direct_2")]

    output = ImageCollectionInvocation(collection=chained_images, images=direct_images).invoke(MagicMock())

    assert output.collection == [*chained_images, *direct_images]


def test_image_collection_invocation_supports_empty_direct_images() -> None:
    chained_images = [ImageField(image_name="chained")]

    output = ImageCollectionInvocation(collection=chained_images, images=None).invoke(MagicMock())

    assert output.collection == chained_images


def test_image_collection_invocation_outputs_empty_collection_when_inputs_are_empty() -> None:
    output = ImageCollectionInvocation(collection=None, images=None).invoke(MagicMock())

    assert output.collection == []


def test_oklab_unsharp_mask_invocation_preserves_alpha_and_sharpens_lightness_only() -> None:
    input_image = Image.new("RGBA", (3, 1))
    input_image.putdata(
        [
            (255, 0, 0, 32),
            (0, 255, 0, 128),
            (0, 0, 255, 224),
        ]
    )

    context = _build_context(input_image)

    invocation = OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), radius=1.0, strength=50.0)
    output = invocation.invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    assert output.image.image_name == "out"
    assert output.width == 3
    assert output.height == 1
    assert numpy.asarray(saved_image.getchannel("A")).reshape(-1).tolist() == [32, 128, 224]

    rgb = torch.from_numpy(numpy.asarray(input_image.convert("RGB"), dtype=numpy.float32) / 255.0).permute(2, 0, 1)
    blurred_rgb = torch.from_numpy(
        numpy.asarray(input_image.convert("RGB").filter(ImageFilter.GaussianBlur(radius=1.0)), dtype=numpy.float32)
        / 255.0
    ).permute(2, 0, 1)

    rgb_unsharp = torch.clamp(rgb + (rgb - blurred_rgb) * 0.5, 0.0, 1.0)
    rgb_oklab = oklab_from_linear_srgb(linear_srgb_from_srgb(rgb))
    blurred_oklab = oklab_from_linear_srgb(linear_srgb_from_srgb(blurred_rgb))
    expected_oklab = rgb_oklab.clone()
    expected_oklab[0, ...] = torch.clamp(
        rgb_oklab[0, ...] + (rgb_oklab[0, ...] - blurred_oklab[0, ...]) * 0.5,
        -1.0,
        1.0,
    )
    oklab_unsharp = srgb_from_linear_srgb(linear_srgb_from_oklab(expected_oklab))

    assert not torch.allclose(oklab_unsharp, rgb_unsharp, atol=1e-3)
    assert numpy.allclose(
        numpy.asarray(saved_image.convert("RGB"), dtype=numpy.float32) / 255.0,
        oklab_unsharp.permute(1, 2, 0).numpy(),
        atol=1 / 255.0,
    )


def test_oklch_hue_adjustment_invocation_preserves_alpha_and_rotates_hue_in_oklch() -> None:
    input_image = Image.new("RGBA", (2, 1))
    input_image.putdata(
        [
            (210, 80, 30, 64),
            (40, 160, 220, 192),
        ]
    )

    context = _build_context(input_image)

    invocation = OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=180)
    output = invocation.invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    rgb = torch.from_numpy(numpy.asarray(input_image.convert("RGB"), dtype=numpy.float32) / 255.0).permute(2, 0, 1)
    oklch = oklch_from_oklab(oklab_from_linear_srgb(linear_srgb_from_srgb(rgb)))
    rotated_oklch = oklch.clone()
    rotated_oklch[2, ...] = (rotated_oklch[2, ...] + 180.0) % 360.0
    expected_rgb = srgb_from_linear_srgb(linear_srgb_from_oklch(rotated_oklch))

    assert output.image.image_name == "out"
    assert output.width == 2
    assert output.height == 1
    assert numpy.asarray(saved_image.getchannel("A")).reshape(-1).tolist() == [64, 192]
    assert numpy.allclose(
        numpy.asarray(saved_image.convert("RGB"), dtype=numpy.float32) / 255.0,
        expected_rgb.permute(1, 2, 0).numpy(),
        atol=1 / 255.0,
    )


@pytest.mark.parametrize(
    "invocation",
    [
        OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=0),
        OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), strength=0),
    ],
    ids=["hue-0", "strength-0"],
)
def test_oklab_nodes_keep_every_pixel_when_nothing_is_adjusted(
    invocation: OklchImageHueAdjustmentInvocation | OklabUnsharpMaskInvocation,
) -> None:
    pixels = numpy.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=numpy.uint8)
    context = _build_context(Image.fromarray(pixels))

    invocation.invoke(context)

    saved_image = context.images.save.call_args.kwargs["image"]
    numpy.testing.assert_array_equal(numpy.asarray(saved_image), pixels)


def test_hue_adjustment_invocation_preserves_alpha() -> None:
    input_image = Image.new("RGBA", (2, 1))
    input_image.putdata(
        [
            (210, 80, 30, 0),
            (40, 160, 220, 128),
        ]
    )

    context = _build_context(input_image)
    ImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=90).invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    rgb_context = _build_context(input_image.convert("RGB"))
    ImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=90).invoke(rgb_context)
    rgb_saved_image = rgb_context.images.save.call_args.kwargs["image"]

    assert saved_image.mode == "RGBA"
    assert numpy.asarray(saved_image.getchannel("A")).reshape(-1).tolist() == [0, 128]
    assert _max_abs_diff_uint8(saved_image.convert("RGB"), rgb_saved_image.convert("RGB")) == 0


@pytest.mark.parametrize("hue", [0, 90, 180, 359, 360, -90])
def test_hue_adjustment_invocation_rotates_and_wraps_the_hsv_hue(hue: int) -> None:
    hsv = Image.new("HSV", (4, 1))
    hsv.putdata([(0, 255, 255), (100, 200, 200), (200, 150, 220), (255, 255, 128)])
    input_image = hsv.convert("RGB")

    context = _build_context(input_image)
    ImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=hue).invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    shift = int(256 * ((hue % 360) / 360))
    source_hsv = numpy.asarray(input_image.convert("HSV"), dtype=numpy.int64)
    expected_hsv = source_hsv.copy()
    expected_hsv[:, :, 0] = (source_hsv[:, :, 0] + shift) % 256
    expected = Image.fromarray(expected_hsv.astype(numpy.uint8), mode="HSV").convert("RGB")

    assert _max_abs_diff_uint8(saved_image.convert("RGB"), expected) == 0


def test_oklab_unsharp_mask_invocation_zero_strength_returns_original_image() -> None:
    input_image = Image.new("RGBA", (2, 2))
    input_image.putdata(
        [
            (12, 34, 56, 78),
            (90, 123, 45, 67),
            (210, 40, 80, 90),
            (255, 200, 10, 255),
        ]
    )
    context = _build_context(input_image)

    invocation = OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), radius=1.5, strength=0.0)
    invocation.invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]

    assert _max_abs_diff_uint8(saved_image, input_image) <= 1


def test_oklab_unsharp_mask_invocation_does_not_introduce_color_on_grayscale_image() -> None:
    input_image = Image.new("RGB", (3, 1))
    input_image.putdata([(32, 32, 32), (128, 128, 128), (224, 224, 224)])
    context = _build_context(input_image)

    invocation = OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), radius=1.0, strength=80.0)
    invocation.invoke(context)
    saved_image = context.images.save.call_args.kwargs["image"]
    saved_rgb = numpy.asarray(saved_image.convert("RGB"), dtype=numpy.uint8)

    assert numpy.abs(saved_rgb[..., 0].astype(numpy.int16) - saved_rgb[..., 1].astype(numpy.int16)).max() <= 1
    assert numpy.abs(saved_rgb[..., 1].astype(numpy.int16) - saved_rgb[..., 2].astype(numpy.int16)).max() <= 1


def test_oklab_unsharp_mask_invocation_clips_extreme_values_to_valid_rgb_range() -> None:
    input_image = Image.new("RGB", (3, 1))
    input_image.putdata([(255, 255, 255), (0, 0, 0), (255, 255, 255)])
    context = _build_context(input_image)

    invocation = OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), radius=2.0, strength=500.0)
    invocation.invoke(context)
    saved_rgb = numpy.asarray(context.images.save.call_args.kwargs["image"].convert("RGB"), dtype=numpy.uint8)

    assert saved_rgb.min() >= 0
    assert saved_rgb.max() <= 255


def test_oklch_hue_adjustment_invocation_wraps_hue_values_and_supports_rgb_input() -> None:
    input_image = Image.new("RGB", (2, 1))
    input_image.putdata([(210, 80, 30), (40, 160, 220)])

    base_context = _build_context(input_image)
    zero_output = OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=0).invoke(base_context)
    zero_saved = base_context.images.save.call_args.kwargs["image"]

    full_turn_context = _build_context(input_image)
    full_turn_output = OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=360).invoke(
        full_turn_context
    )
    full_turn_saved = full_turn_context.images.save.call_args.kwargs["image"]

    negative_context = _build_context(input_image)
    OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=-180).invoke(negative_context)
    negative_saved = negative_context.images.save.call_args.kwargs["image"]

    positive_context = _build_context(input_image)
    OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=180).invoke(positive_context)
    positive_saved = positive_context.images.save.call_args.kwargs["image"]

    assert zero_output.width == 2
    assert zero_output.height == 1
    assert full_turn_output.width == 2
    assert full_turn_output.height == 1
    assert _max_abs_diff_uint8(zero_saved, input_image) <= 1
    assert _max_abs_diff_uint8(full_turn_saved, input_image) <= 1
    assert _max_abs_diff_uint8(negative_saved, positive_saved) <= 1


def test_new_oklab_nodes_preserve_alpha_for_non_rgba_alpha_modes() -> None:
    la_image = Image.new("LA", (2, 1))
    la_image.putdata([(32, 64), (192, 224)])

    unsharp_context = _build_context(la_image)
    OklabUnsharpMaskInvocation(image=ImageField(image_name="in"), radius=1.0, strength=25.0).invoke(unsharp_context)
    unsharp_saved = unsharp_context.images.save.call_args.kwargs["image"]

    hue_context = _build_context(la_image)
    OklchImageHueAdjustmentInvocation(image=ImageField(image_name="in"), hue=45).invoke(hue_context)
    hue_saved = hue_context.images.save.call_args.kwargs["image"]

    assert unsharp_saved.mode == "LA"
    assert hue_saved.mode == "LA"
    assert numpy.asarray(unsharp_saved.getchannel("A")).reshape(-1).tolist() == [64, 224]
    assert numpy.asarray(hue_saved.getchannel("A")).reshape(-1).tolist() == [64, 224]


def test_hue_adjust_plus_oklch_uses_degree_based_oklch_contract() -> None:
    input_image = Image.new("RGB", (2, 1))
    input_image.putdata([(210, 80, 30), (40, 160, 220)])

    context = _build_context(input_image)
    invocation = InvokeAdjustImageHuePlusInvocation(
        image=ImageField(image_name="in"),
        space="*Oklch / Oklab",
        degrees=180.0,
        ok_adaptive_gamut=0.0,
    )

    output = invocation.invoke(context)
    saved_image = context.images.save.call_args.args[0]

    rgb = torch.from_numpy(numpy.asarray(input_image, dtype=numpy.float32) / 255.0).permute(2, 0, 1)
    oklch = oklch_from_oklab(oklab_from_linear_srgb(linear_srgb_from_srgb(rgb)))
    rotated_oklch = oklch.clone()
    rotated_oklch[2, ...] = (rotated_oklch[2, ...] + 180.0) % 360.0
    expected_rgb = srgb_from_linear_srgb(linear_srgb_from_oklch(rotated_oklch))

    assert output.width == 2
    assert output.height == 1
    assert numpy.allclose(
        numpy.asarray(saved_image.convert("RGB"), dtype=numpy.float32) / 255.0,
        expected_rgb.permute(1, 2, 0).numpy(),
        atol=1 / 255.0,
    )


def test_hue_adjust_plus_hsv_uses_degree_hue_contract() -> None:
    input_image = Image.new("RGB", (2, 1))
    input_image.putdata([(210, 80, 30), (40, 160, 220)])

    context = _build_context(input_image)
    invocation = InvokeAdjustImageHuePlusInvocation(
        image=ImageField(image_name="in"),
        space="HSV / HSL / RGB",
        degrees=90.0,
    )

    output = invocation.invoke(context)
    saved_image = context.images.save.call_args.args[0]

    hsv = numpy.asarray(input_image.convert("HSV"), dtype=numpy.float32) / 255.0
    hsv[..., 0] = ((hsv[..., 0] * 360.0) + 90.0) % 360.0 / 360.0
    expected_rgb = Image.fromarray((hsv * 255.0).astype(numpy.uint8), mode="HSV").convert("RGB")

    assert output.width == 2
    assert output.height == 1
    assert _max_abs_diff_uint8(saved_image.convert("RGB"), expected_rgb) <= 1


def test_hue_adjust_plus_okhsl_uses_degree_hue_contract() -> None:
    input_image = Image.new("RGB", (2, 1))
    input_image.putdata([(210, 80, 30), (40, 160, 220)])

    context = _build_context(input_image)
    invocation = InvokeAdjustImageHuePlusInvocation(
        image=ImageField(image_name="in"),
        space="Okhsl",
        degrees=90.0,
        ok_adaptive_gamut=0.0,
    )

    output = invocation.invoke(context)
    saved_image = context.images.save.call_args.args[0]

    rgb = torch.from_numpy(numpy.asarray(input_image, dtype=numpy.float32) / 255.0).permute(2, 0, 1)
    okhsl = okhsl_from_srgb(rgb)
    rotated_okhsl = okhsl.clone()
    rotated_okhsl[0, ...] = (rotated_okhsl[0, ...] + 90.0) % 360.0
    expected_rgb = srgb_from_okhsl(rotated_okhsl)

    assert output.width == 2
    assert output.height == 1
    assert numpy.allclose(
        numpy.asarray(saved_image.convert("RGB"), dtype=numpy.float32) / 255.0,
        expected_rgb.permute(1, 2, 0).numpy(),
        atol=1 / 255.0,
    )


def test_image_blend_oklch_subtract_wraps_hue_in_degrees() -> None:
    invocation = InvokeImageBlendInvocation(
        layer_upper=ImageField(image_name="upper"),
        layer_base=ImageField(image_name="base"),
        blend_mode="Subtract",
        color_space="Oklch (Oklab)",
        opacity=1.0,
        adaptive_gamut=0.0,
    )

    upper_oklch = torch.tensor([[[0.0]], [[0.0]], [[20.0]]], dtype=torch.float32)
    lower_oklch = torch.tensor([[[0.6]], [[0.18]], [[350.0]]], dtype=torch.float32)
    expected_linear_srgb = linear_srgb_from_oklch(torch.tensor([[[0.6]], [[0.18]], [[330.0]]], dtype=torch.float32))

    blank_rgb = torch.zeros((3, 1, 1), dtype=torch.float32)
    blank_alpha = torch.ones((1, 1), dtype=torch.float32)
    image_tensors = (
        blank_rgb,
        blank_rgb,
        blank_rgb,
        blank_rgb,
        blank_alpha,
        blank_alpha,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        upper_oklch,
        lower_oklch,
        None,
        None,
        None,
        None,
    )

    blended = invocation.apply_blend(image_tensors)

    assert torch.allclose(blended, expected_linear_srgb, atol=1e-5)


def test_image_blend_hsl_subtract_wraps_hue_in_degrees() -> None:
    invocation = InvokeImageBlendInvocation(
        layer_upper=ImageField(image_name="upper"),
        layer_base=ImageField(image_name="base"),
        blend_mode="Subtract",
        color_space="HSL (RGB)",
        opacity=1.0,
        adaptive_gamut=0.0,
    )

    upper_hsl = torch.tensor([[[20.0]], [[0.0]], [[0.0]]], dtype=torch.float32)
    lower_hsl = torch.tensor([[[350.0]], [[1.0]], [[0.5]]], dtype=torch.float32)
    expected_linear_srgb = linear_srgb_from_srgb(
        srgb_from_hsl(torch.tensor([[[330.0]], [[1.0]], [[0.5]]], dtype=torch.float32))
    )

    blank_rgb = torch.zeros((3, 1, 1), dtype=torch.float32)
    blank_alpha = torch.ones((1, 1), dtype=torch.float32)
    image_tensors = (
        blank_rgb,
        blank_rgb,
        blank_rgb,
        blank_rgb,
        blank_alpha,
        blank_alpha,
        None,
        None,
        None,
        upper_hsl,
        lower_hsl,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )

    blended = invocation.apply_blend(image_tensors)

    assert torch.allclose(blended, expected_linear_srgb, atol=1e-5)


def test_dilate_keeps_16_bit_grayscale_mode() -> None:
    pixels = numpy.zeros((5, 5), dtype=numpy.uint16)
    pixels[2, 2] = 40000
    input_image = Image.fromarray(pixels)
    assert input_image.mode == "I;16"

    context = _build_context(input_image)
    InvokeImageDilateOrErodeInvocation(image=ImageField(image_name="in"), radius_w=1, radius_h=1).invoke(context)
    saved_image = context.images.save.call_args.args[0]

    assert saved_image.mode == "I;16"
    saved = numpy.asarray(saved_image)
    assert saved[2, 1] == 40000 and saved[1, 2] == 40000 and saved[0, 0] == 0


@pytest.mark.parametrize("lightness_only", [False, True])
def test_value_thresholds_keeps_image_size_and_thresholds_every_pixel(lightness_only: bool) -> None:
    # 13x10: neither side is a multiple of 8. Left half dark, right half light.
    pixels = numpy.zeros((10, 13, 3), dtype=numpy.uint8)
    pixels[:, :6] = 40
    pixels[:, 6:] = 220
    input_image = Image.fromarray(pixels)

    context = _build_context(input_image)
    InvokeImageValueThresholdsInvocation(image=ImageField(image_name="in"), lightness_only=lightness_only).invoke(
        context
    )
    saved_image = context.images.save.call_args.args[0]

    assert saved_image.size == (13, 10)
    saved = numpy.asarray(saved_image.convert("L"))
    assert (saved[:, :6] == 0).all()
    assert (saved[:, 6:] == 255).all()


def _invoke_channel_node(node: ImageChannelOffsetInvocation | ImageChannelMultiplyInvocation, input_image: Image.Image):
    context = MagicMock()
    context.images.get_pil.side_effect = lambda image_name, mode=None: input_image.convert(mode)
    context.images.save.side_effect = lambda image: SimpleNamespace(
        image_name="out", width=image.width, height=image.height
    )
    node.invoke(context)
    return context.images.save.call_args.kwargs["image"]


def _pil_lab_channel(image: Image.Image, channel_number: int) -> list[int]:
    # Measured with PIL, independent of the node's conversion. PIL stores a* and b* as signed bytes.
    channel = numpy.asarray(image.convert("RGB").convert("LAB"))[0, :, channel_number]
    return (channel if channel_number == 0 else channel.view(numpy.int8)).tolist()


@pytest.mark.parametrize(
    ("channel", "channel_number", "negative_color", "positive_color"),
    [
        ("A (LAB)", 1, (0, 160, 0), (200, 0, 200)),  # green / magenta
        ("B (LAB)", 2, (40, 60, 200), (220, 200, 0)),  # blue / yellow
    ],
)
def test_channel_multiply_scales_signed_lab_channel_toward_neutral(
    channel: str,
    channel_number: int,
    negative_color: tuple[int, int, int],
    positive_color: tuple[int, int, int],
) -> None:
    input_image = Image.new("RGBA", (2, 1))
    input_image.putdata([(*negative_color, 255), (*positive_color, 255)])
    negative_value, positive_value = _pil_lab_channel(input_image, channel_number)
    assert negative_value < -40 and positive_value > 40

    node = ImageChannelMultiplyInvocation(image=ImageField(image_name="in"), channel=channel, scale=0.5)
    saved_image = _invoke_channel_node(node, input_image)

    out_negative, out_positive = _pil_lab_channel(saved_image, channel_number)
    assert negative_value < out_negative < 0
    assert 0 < out_positive < positive_value
    assert abs(out_negative - negative_value / 2) <= 6
    assert abs(out_positive - positive_value / 2) <= 6


@pytest.mark.parametrize(("channel", "channel_number"), [("A (LAB)", 1), ("B (LAB)", 2)])
@pytest.mark.parametrize("offset", [-20, 20])
def test_channel_offset_moves_neutral_signed_lab_channel_both_ways(
    channel: str, channel_number: int, offset: int
) -> None:
    input_image = Image.new("RGBA", (1, 1), (128, 128, 128, 255))
    assert _pil_lab_channel(input_image, channel_number) == [0]

    node = ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel=channel, offset=offset)
    saved_image = _invoke_channel_node(node, input_image)

    assert abs(_pil_lab_channel(saved_image, channel_number)[0] - offset) <= 2


@pytest.mark.parametrize("channel", ["Luminosity (LAB)", "A (LAB)", "B (LAB)"])
def test_channel_nodes_leave_pixels_unchanged_for_neutral_lab_edits(channel: str) -> None:
    rng = numpy.random.default_rng(0)
    input_image = Image.fromarray(rng.integers(0, 256, size=(16, 16, 4), dtype=numpy.uint8), mode="RGBA")

    offset_node = ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel=channel, offset=0)
    multiply_node = ImageChannelMultiplyInvocation(image=ImageField(image_name="in"), channel=channel, scale=1.0)

    for node in (offset_node, multiply_node):
        saved_image = _invoke_channel_node(node, input_image)
        assert numpy.array_equal(numpy.asarray(saved_image), numpy.asarray(input_image))


@pytest.mark.parametrize(
    ("channel", "channel_number", "color"),
    [("A (LAB)", 1, (0, 160, 0)), ("B (LAB)", 2, (40, 60, 200))],  # green has a* < 0, blue has b* < 0
)
def test_channel_nodes_clip_signed_lab_channel_at_its_range(
    channel: str, channel_number: int, color: tuple[int, int, int]
) -> None:
    # A large scale and the largest negative offset both push the channel past -128 and must stop at the same limit.
    input_image = Image.new("RGBA", (1, 1), (*color, 255))
    assert _pil_lab_channel(input_image, channel_number)[0] < -40

    multiplied = _invoke_channel_node(
        ImageChannelMultiplyInvocation(image=ImageField(image_name="in"), channel=channel, scale=50.0), input_image
    )
    offset = _invoke_channel_node(
        ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel=channel, offset=-255), input_image
    )

    assert numpy.array_equal(numpy.asarray(multiplied), numpy.asarray(offset))
    assert not numpy.array_equal(numpy.asarray(multiplied), numpy.asarray(input_image))


def test_channel_nodes_clip_and_invert_luminosity_in_its_range() -> None:
    gray = Image.new("RGBA", (1, 1), (128, 128, 128, 255))
    black = Image.new("RGBA", (1, 1), (0, 0, 0, 255))

    brightened = _invoke_channel_node(
        ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel="Luminosity (LAB)", offset=255), gray
    )
    darkened = _invoke_channel_node(
        ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel="Luminosity (LAB)", offset=-255), gray
    )
    inverted = _invoke_channel_node(
        ImageChannelMultiplyInvocation(
            image=ImageField(image_name="in"), channel="Luminosity (LAB)", scale=1.0, invert_channel=True
        ),
        black,
    )

    assert brightened.getpixel((0, 0)) == (255, 255, 255, 255)
    assert darkened.getpixel((0, 0)) == (0, 0, 0, 255)
    assert inverted.getpixel((0, 0)) == (255, 255, 255, 255)


@pytest.mark.parametrize("channel", ["Luminosity (LAB)", "A (LAB)", "B (LAB)"])
def test_channel_nodes_keep_alpha_for_lab_channels(channel: str) -> None:
    input_image = Image.new("RGBA", (4, 1))
    input_image.putdata([(0, 160, 0, 0), (200, 0, 200, 64), (40, 60, 200, 191), (128, 128, 128, 255)])

    offset_node = ImageChannelOffsetInvocation(image=ImageField(image_name="in"), channel=channel, offset=-30)
    multiply_node = ImageChannelMultiplyInvocation(image=ImageField(image_name="in"), channel=channel, scale=0.5)

    for node in (offset_node, multiply_node):
        saved_image = _invoke_channel_node(node, input_image)
        assert saved_image.mode == "RGBA"
        assert numpy.asarray(saved_image.getchannel("A")).tolist() == [[0, 64, 191, 255]]

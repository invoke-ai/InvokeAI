"""The BiRefNet background removal node, run with a fake model: what it does to the image, not what the model sees."""

from contextlib import contextmanager
from itertools import count
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image
from pydantic import ValidationError

from invokeai.app.invocations.birefnet import BiRefNetRemoveBackgroundInvocation
from invokeai.app.invocations.fields import ImageField
from invokeai.app.invocations.model import ModelIdentifierField
from invokeai.app.services.image_records.image_records_common import ImageCategory
from invokeai.app.services.session_processor.session_processor_common import CanceledException
from invokeai.backend.model_manager.configs.birefnet import BiRefNet_Checkpoint_Config
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType


class _FakeBiRefNet(torch.nn.Module):
    """Predicts a foreground that fades from the left (background) to the right (foreground), at any input size."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=torch.float16))
        self.input_dtypes: list[torch.dtype] = []
        self.input_sizes: list[tuple[int, ...]] = []

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        self.input_sizes.append(tuple(x.shape))
        self.input_dtypes.append(x.dtype)
        ramp = torch.linspace(-6, 6, x.shape[-1]).expand(x.shape[0], 1, x.shape[-2], x.shape[-1])
        return [torch.zeros_like(ramp), ramp.to(x.dtype)]  # the model's half precision, as a GPU model returns


class _Context:
    def __init__(
        self,
        source: Image.Image,
        resolution: int = 1024,
        canceled: list[bool] | None = None,
        config: object | None = None,
        failing_save: ImageCategory | None = None,
        failing_delete: bool = False,
    ) -> None:
        self.model = _FakeBiRefNet()
        self.images_by_name: dict[str, tuple[Image.Image, ImageCategory]] = {}
        self.working_memory = None
        self.failing_save = failing_save
        self.warnings: list[str] = []
        names = (f"saved{number}" for number in count(1))
        cancels = iter(canceled or [])
        outer = self

        class _Images:
            def get_pil(self, name: str, mode: str | None = None) -> Image.Image:
                return source.convert(mode) if mode else source

            def save(self, image: Image.Image, image_category: ImageCategory = ImageCategory.GENERAL):
                if image_category == outer.failing_save:
                    outer.failing_save = None  # a transient failure: the retry's save works
                    raise OSError("disk full")
                name = next(names)
                outer.images_by_name[name] = (image, image_category)
                return SimpleNamespace(image_name=name, width=image.width, height=image.height)

        def delete(image_name: str) -> None:
            if failing_delete:
                raise OSError("disk gone")
            del outer.images_by_name[image_name]

        class _Loaded:
            model = outer.model
            compute_device = torch.device("cpu")

            @contextmanager
            def model_on_device(self, working_memory=None):
                outer.working_memory = working_memory
                yield None, outer.model

        self.images = _Images()
        self.models = SimpleNamespace(
            get_config=lambda _identifier: config
            or BiRefNet_Checkpoint_Config.model_construct(name="BiRefNet", resolution=resolution),
            load=lambda _identifier: _Loaded(),
        )
        self.util = SimpleNamespace(is_canceled=lambda: next(cancels, False))
        self.logger = SimpleNamespace(warning=self.warnings.append)
        self._services = SimpleNamespace(images=SimpleNamespace(delete=delete))

    @property
    def saved(self) -> list[tuple[Image.Image, ImageCategory]]:
        """The images that exist, in the order they were saved."""
        return list(self.images_by_name.values())


def _node(**kwargs) -> BiRefNetRemoveBackgroundInvocation:
    return BiRefNetRemoveBackgroundInvocation(
        id="birefnet",
        image=ImageField(image_name="source"),
        model=ModelIdentifierField(key="k", hash="h", name="BiRefNet", base=BaseModelType.Any, type=ModelType.BiRefNet),
        **kwargs,
    )


def _rgba(size: tuple[int, int], alpha: int = 255) -> Image.Image:
    rng = np.random.default_rng(0)
    array = rng.integers(0, 256, size=(size[1], size[0], 4), dtype=np.uint8)
    array[..., 3] = alpha
    return Image.fromarray(array)


def test_an_odd_sized_image_comes_back_at_exactly_its_size_with_a_soft_alpha_and_the_same_colors() -> None:
    source = _rgba((517, 333))
    context = _Context(source, resolution=256)

    output = _node().invoke(context)  # type: ignore[arg-type]

    mask, cutout = context.saved[0][0], context.saved[1][0]
    assert (output.width, output.height) == (517, 333) and cutout.size == (517, 333) and mask.size == (517, 333)
    assert np.array_equal(np.asarray(cutout)[..., :3], np.asarray(source)[..., :3])
    alpha = np.asarray(cutout)[..., 3]
    assert alpha[:, 0].max() < 10 and alpha[:, -1].min() > 245
    assert ((alpha > 0) & (alpha < 255)).sum() > 1000  # soft values survive: nothing is thresholded


def test_the_mask_is_the_output_alpha_and_is_saved_as_a_mask() -> None:
    context = _Context(_rgba((64, 40)), resolution=256)

    output = _node().invoke(context)  # type: ignore[arg-type]

    (mask, mask_category), (cutout, cutout_category) = context.saved
    assert (cutout_category, mask_category) == (ImageCategory.GENERAL, ImageCategory.MASK)
    assert mask.mode == "L" and np.array_equal(np.asarray(mask), np.asarray(cutout)[..., 3])
    assert (output.image.image_name, output.mask.image_name) == ("saved2", "saved1")


def test_a_partly_transparent_source_keeps_its_transparency_as_a_product() -> None:
    context = _Context(_rgba((64, 40), alpha=100), resolution=256)

    _node().invoke(context)  # type: ignore[arg-type]

    alpha = np.asarray(context.saved[1][0])[..., 3]
    assert alpha.max() <= 100 and alpha[:, -1].min() >= 98


@pytest.mark.parametrize("mode", ["RGB", "L", "P", "RGBA"])
def test_every_input_mode_is_read_as_rgba(mode: str) -> None:
    source = _rgba((48, 32)).convert("RGB").convert(mode)
    context = _Context(source, resolution=256)

    _node().invoke(context)  # type: ignore[arg-type]

    cutout = context.saved[1][0]
    assert cutout.mode == "RGBA" and cutout.size == (48, 32)


def test_the_nodes_resolution_beats_the_models() -> None:
    context = _Context(_rgba((100, 60)), resolution=1024)

    _node(resolution=320).invoke(context)  # type: ignore[arg-type]

    assert context.model.input_sizes == [(1, 3, 320, 320)]


@pytest.mark.parametrize("unset", [0, None])
def test_an_unset_resolution_takes_the_models(unset: int | None) -> None:
    """The workflow editor sends 0 for a number field nobody touched."""
    context = _Context(_rgba((100, 60)), resolution=2048)

    _node(**({} if unset is None else {"resolution": unset})).invoke(context)  # type: ignore[arg-type]

    assert context.model.input_sizes == [(1, 3, 2048, 2048)]
    assert context.working_memory is not None and context.working_memory.features["pixels"] == 2048 * 2048


def test_the_input_is_cast_to_the_dtype_the_model_runs_in() -> None:
    context = _Context(_rgba((64, 40)), resolution=256)

    _node().invoke(context)  # type: ignore[arg-type]

    assert context.model.input_dtypes == [torch.float16]


@pytest.mark.parametrize("resolution", [0, 32, 256, 1024, 4096])
def test_a_resolution_from_zero_to_4096_in_steps_of_32_is_accepted(resolution: int) -> None:
    assert _node(resolution=resolution).resolution == resolution


@pytest.mark.parametrize("resolution", [-32, 1, 100, 255, 1025, 4097, 4128])
def test_a_resolution_the_model_cannot_run_is_refused(resolution: int) -> None:
    with pytest.raises(ValidationError):
        _node(resolution=resolution)


def test_the_schema_the_editor_reads_carries_the_resolutions_bounds_and_step() -> None:
    schema = BiRefNetRemoveBackgroundInvocation.model_json_schema()["properties"]["resolution"]

    assert (schema["minimum"], schema["maximum"], schema["multipleOf"]) == (0, 4096, 32)


def test_a_model_that_is_not_a_birefnet_is_refused_by_name() -> None:
    config = SimpleNamespace(name="Some VAE", type=ModelType.VAE)

    with pytest.raises(ValueError, match="'Some VAE' is a vae model, not a BiRefNet"):
        _node().invoke(_Context(_rgba((10, 10)), config=config))  # type: ignore[arg-type]


@pytest.mark.parametrize("failing_save", [ImageCategory.MASK, ImageCategory.GENERAL], ids=["mask", "cutout"])
def test_a_failed_save_leaves_nothing_and_the_retry_leaves_exactly_one_pair(failing_save: ImageCategory) -> None:
    context = _Context(_rgba((32, 32)), resolution=256, failing_save=failing_save)

    with pytest.raises(OSError, match="disk full"):
        _node().invoke(context)  # type: ignore[arg-type]
    assert context.saved == []

    output = _node().invoke(context)  # type: ignore[arg-type]

    assert {name: category for name, (_, category) in context.images_by_name.items()} == {
        output.mask.image_name: ImageCategory.MASK,
        output.image.image_name: ImageCategory.GENERAL,
    }


def test_a_mask_that_cannot_be_deleted_does_not_hide_why_the_cutout_was_not_saved() -> None:
    context = _Context(_rgba((32, 32)), resolution=256, failing_save=ImageCategory.GENERAL, failing_delete=True)

    with pytest.raises(OSError, match="disk full"):
        _node().invoke(context)  # type: ignore[arg-type]

    assert len(context.warnings) == 1 and "saved1" in context.warnings[0]


@pytest.mark.parametrize("canceled", [[True], [False, True]], ids=["before the forward", "after the forward"])
def test_a_canceled_session_saves_nothing(canceled: list[bool]) -> None:
    context = _Context(_rgba((32, 32)), resolution=256, canceled=canceled)

    with pytest.raises(CanceledException):
        _node().invoke(context)  # type: ignore[arg-type]

    assert context.saved == []

"""The MiniMax-H3-Image node chain against diffusers' own modular pipeline, end to end on tiny CPU components.

Prompt encoder node -> denoise node -> latents-to-image node must reproduce `MiniMaxH3ImageModularPipeline` for the
same components and seed: the conditioning of a prompt and of an edit with two differently shaped references, the
reference VAE encoding and the generator order, packing, the timestep plan, the six PDD steps, unpacking and the VAE
decode. The backend helpers are pinned block by block elsewhere; this pins their composition.

The reference runs with `min_generation_area=1024`, so it generates at exactly the requested size, as the denoise
node does (the node's graph builder owns the render-large-then-resize policy). Everything is float32 on the CPU.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from diffusers import (
    AutoencoderKLMiniMaxH3Image,
    MiniMaxH3ImageTransformer2DModel,
    MiniMaxH3Scheduler,
)
from diffusers.modular_pipelines.minimax_h3_image.modular_blocks_minimax_h3_image import MiniMaxH3ImageBlocks
from PIL import Image
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen3VLForConditionalGeneration, Qwen3VLProcessor
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLConfig
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

import invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise as denoise_module
from invokeai.app.invocations.fields import ImageField, LatentsField, MiniMaxH3ImageConditioningField
from invokeai.app.invocations.minimax_h3_image.minimax_h3_image_denoise import MiniMaxH3ImageDenoiseInvocation
from invokeai.app.invocations.model import (
    MiniMaxH3TextEncoderField,
    ModelIdentifierField,
    TransformerField,
    VAEField,
)
from invokeai.app.invocations.text_encoder.minimax_h3_image_text_encoder import MiniMaxH3ImageTextEncoderInvocation
from invokeai.app.invocations.vae.minimax_h3_image_latents_to_image import MiniMaxH3ImageLatentsToImageInvocation
from invokeai.backend.minimax_h3_image.constants import IMAGE_TAG, TEXT_ENCODER_LAYER
from invokeai.backend.model_manager.taxonomy import BaseModelType, ModelType, SubModelType
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import ConditioningFieldData

CHANNELS = 24
TEXT_DIM = 16
SIZE = 64
SEED = 11
# Conditioner stand-in: deeper than the layer the checkpoint reads (50), so that layer is mid-stack.
NUM_ENCODER_LAYERS = TEXT_ENCODER_LAYER + 2
VISION_TOKENS = ["<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"]
# With the 1024-pixel short edge of a reference, a 32-pixel vision patch keeps the vision tower at ~1k patches.
VISION_PATCH = 32


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(denoise_module.TorchDevice, "choose_torch_device", classmethod(lambda cls: torch.device("cpu")))


def _randomize(model: torch.nn.Module, seed: int) -> None:
    """Default init leaves parts of the model at zero, which would make the comparison vacuous."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.3)


@pytest.fixture(scope="module")
def transformer() -> MiniMaxH3ImageTransformer2DModel:
    model = MiniMaxH3ImageTransformer2DModel(
        num_attention_heads=2,
        attention_head_dim=8,
        hidden_size=8,
        num_layers=1,
        num_refiner_layers=1,
        ffn_dim=16,
        in_channels=CHANNELS,
        text_dim=TEXT_DIM,
        rope_freq_dim=1,
        num_pdd_heads=6,
        freq_dim=4,
        time_embed_hidden_dim=8,
        time_embed_dim=3,
    ).eval()
    _randomize(model, 1234)
    return model


@pytest.fixture(scope="module")
def vae() -> AutoencoderKLMiniMaxH3Image:
    torch.manual_seed(0)
    return AutoencoderKLMiniMaxH3Image(
        latent_channels=CHANNELS,
        block_out_channels=(8,) * 6,
        layers_per_block=1,
        norm_num_groups=4,
        decoder_num_layers=1,
        decoder_num_attention_heads=2,
        decoder_attention_head_dim=8,
        decoder_num_register_tokens=2,
        latents_mean=tuple(0.1 * (i % 5 - 2) for i in range(CHANNELS)),
        latents_std=tuple(1.0 + 0.1 * (i % 3) for i in range(CHANNELS)),
    ).eval()


@pytest.fixture(scope="module")
def scheduler() -> MiniMaxH3Scheduler:
    # The values of the checkpoint's scheduler/scheduler_config.json.
    return MiniMaxH3Scheduler(shift_provided_sigmas=False, euler_update_form="velocity")


@pytest.fixture(scope="module")
def tokenizer() -> PreTrainedTokenizerFast:
    """A character-level tokenizer: every character is one token, the vision markers are single special tokens."""
    vocab = {"<unk>": 0}
    for character in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 :<>.,-":
        vocab[character] = len(vocab)
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.add_special_tokens({"additional_special_tokens": VISION_TOKENS})
    return tokenizer


@pytest.fixture(scope="module")
def processor(tokenizer) -> Qwen3VLProcessor:
    image_processor = Qwen2VLImageProcessor(
        patch_size=VISION_PATCH, temporal_patch_size=2, merge_size=2, min_pixels=64, max_pixels=10**8
    )
    return Qwen3VLProcessor(
        image_processor=image_processor, tokenizer=tokenizer, video_processor=Qwen3VLVideoProcessor()
    )


@pytest.fixture(scope="module")
def text_encoder(tokenizer) -> Qwen3VLForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3VLConfig(
        text_config={
            "hidden_size": TEXT_DIM,
            "intermediate_size": 32,
            "num_hidden_layers": NUM_ENCODER_LAYERS,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "vocab_size": len(tokenizer),
            "max_position_embeddings": 8192,
        },
        vision_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "out_hidden_size": TEXT_DIM,
            "depth": 2,
            "num_heads": 2,
            "patch_size": VISION_PATCH,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [0],
        },
        image_token_id=tokenizer.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video_pad|>"),
        vision_start_token_id=tokenizer.convert_tokens_to_ids("<|vision_start|>"),
        tie_word_embeddings=True,
    )
    return Qwen3VLForConditionalGeneration(config).eval()


@pytest.fixture(scope="module")
def reference_pipeline(transformer, vae, scheduler, tokenizer, processor, text_encoder):
    pipeline = MiniMaxH3ImageBlocks().init_pipeline()
    pipeline.update_components(
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
        tokenizer=tokenizer,
        processor=processor,
        text_encoder=text_encoder,
    )
    return pipeline


def _reference_images() -> list[Image.Image]:
    """Two references of different aspect ratios whose short edges the VAE keeps (1056, 1024) and the vision tower
    rescales to exactly 1024."""
    rng = np.random.default_rng(0)
    return [
        Image.fromarray(rng.integers(0, 256, (1088, 1056, 3), dtype=np.uint8)),
        Image.fromarray(rng.integers(0, 256, (1280, 1024, 3), dtype=np.uint8)),
    ]


def _identifier(key: str, type_: ModelType, submodel: SubModelType | None = None) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key, hash=f"hash-{key}", name=key, base=BaseModelType.MiniMaxH3Image, type=type_, submodel_type=submodel
    )


class _Chain:
    """A fake invocation context serving the tiny models, images, tensors and conditioning of one chain."""

    def __init__(self, models_by_key: dict[str, Any], images: dict[str, Image.Image]) -> None:
        self.models_by_key = models_by_key
        self.images = images
        self.tensors: dict[str, torch.Tensor] = {}
        self.conditioning: dict[str, ConditioningFieldData] = {}
        self.saved_images: list[Image.Image] = []
        context = MagicMock()
        context.models.load.side_effect = self._load
        context.models.get_config.return_value = SimpleNamespace(format="diffusers")
        context.models.load_remote_model.side_effect = RuntimeError("offline")
        context.util.is_canceled.return_value = False
        context.images.get_pil.side_effect = images.__getitem__
        context.images.save.side_effect = self._save_image
        context.tensors.save.side_effect = self._save_tensor
        context.tensors.load.side_effect = self.tensors.__getitem__
        context.conditioning.save.side_effect = self._save_conditioning
        context.conditioning.load.side_effect = self.conditioning.__getitem__
        self.context = context

    def _load(self, identifier: ModelIdentifierField):
        if identifier.type == ModelType.Qwen3VLEncoder:
            model = self.models_by_key[identifier.submodel_type.value]
        else:
            model = self.models_by_key[identifier.key]

        @contextmanager
        def on_device(working_mem_bytes: int = 0, working_memory: Any = None):
            yield {}, model

        return SimpleNamespace(model=model, model_on_device=on_device, compute_device=torch.device("cpu"))

    def _save_image(self, image: Image.Image):
        self.saved_images.append(image)
        return SimpleNamespace(
            image_name="out", width=image.width, height=image.height, image_category="general", is_intermediate=False
        )

    def _save_tensor(self, tensor: torch.Tensor) -> str:
        name = f"tensor-{len(self.tensors)}"
        self.tensors[name] = tensor
        return name

    def _save_conditioning(self, data: ConditioningFieldData) -> str:
        name = f"cond-{len(self.conditioning)}"
        self.conditioning[name] = data
        return name

    def run(self, prompt: str, reference_names: list[str]) -> tuple[torch.Tensor, Image.Image]:
        """Prompt node -> denoise node -> latents-to-image node, as a graph would run them."""

        def part(submodel: SubModelType) -> ModelIdentifierField:
            return _identifier("encoder", ModelType.Qwen3VLEncoder, submodel)

        encoder_field = MiniMaxH3TextEncoderField(
            tokenizer=part(SubModelType.Tokenizer),
            processor=part(SubModelType.Processor),
            text_encoder=part(SubModelType.TextEncoder),
        )
        cond_name = (
            MiniMaxH3ImageTextEncoderInvocation(
                id="prompt",
                prompt=prompt,
                text_encoder=encoder_field,
                reference_images=[ImageField(image_name=name) for name in reference_names] or None,
            )
            .invoke(self.context)
            .conditioning.conditioning_name
        )
        vae_field = VAEField(vae=_identifier("vae", ModelType.VAE, SubModelType.VAE))
        latents_name = (
            MiniMaxH3ImageDenoiseInvocation(
                id="denoise",
                transformer=TransformerField(transformer=_identifier("transformer", ModelType.Main), loras=[]),
                positive_conditioning=MiniMaxH3ImageConditioningField(conditioning_name=cond_name),
                vae=vae_field,
                width=SIZE,
                height=SIZE,
                seed=SEED,
            )
            .invoke(self.context)
            .latents.latents_name
        )
        MiniMaxH3ImageLatentsToImageInvocation(
            id="l2i", latents=LatentsField(latents_name=latents_name), vae=vae_field
        ).invoke(self.context)
        return self.tensors[latents_name], self.saved_images[-1]


@pytest.fixture
def chain(transformer, vae, tokenizer, processor, text_encoder, monkeypatch) -> _Chain:
    monkeypatch.setattr(
        "invokeai.app.invocations.vae.minimax_h3_image_latents_to_image.MemoryManager.reclaim_unused_memory",
        lambda **_: None,
    )
    images = {f"reference-{index}": image for index, image in enumerate(_reference_images())}
    return _Chain(
        {
            "transformer": transformer,
            "vae": vae,
            "tokenizer": tokenizer,
            "processor": processor,
            "text_encoder": text_encoder,
        },
        images,
    )


def _reference_run(pipeline, prompt: str, images: list[Image.Image] | None) -> tuple[torch.Tensor, np.ndarray]:
    """The diffusers pipeline's latents before the decode, and its decoded image, from one seeded CPU generator."""
    common: dict[str, Any] = {
        "prompt": prompt,
        "height": SIZE,
        "width": SIZE,
        "min_generation_area": 1024,
        **({"image": images} if images else {}),
    }
    latents = pipeline(**common, generator=torch.Generator("cpu").manual_seed(SEED), output="latents")
    image = pipeline(**common, generator=torch.Generator("cpu").manual_seed(SEED), output_type="pil")
    return latents, np.asarray(image[0] if isinstance(image, list) else image.images[0])


def _assert_chain_equals_reference(chain: _Chain, pipeline, prompt: str, num_references: int) -> None:
    images = [chain.images[f"reference-{index}"] for index in range(num_references)]
    expected_latents, expected_image = _reference_run(pipeline, prompt, images or None)

    latents, image = chain.run(prompt, [f"reference-{index}" for index in range(num_references)])

    # Not vacuous: real, varied output, and the references reached both consumers.
    assert torch.isfinite(expected_latents).all() and expected_latents.std() > 0.1 and expected_image.std() > 1
    (cond,) = chain.conditioning["cond-0"].conditionings
    assert len(cond.reference_image_names) == num_references
    assert int((cond.text_token_tags == IMAGE_TAG).sum()) == (
        0
        if num_references == 0
        else sum(
            (1024 // VISION_PATCH // 2) * (round(max(image.size) * 1024 / min(image.size) / 64)) + 2 for image in images
        )
    )
    assert latents.shape == expected_latents.shape == (1, CHANNELS, SIZE // 16, SIZE // 16)
    assert torch.equal(latents, expected_latents.cpu().float()), (latents - expected_latents).abs().max()
    assert image.size == (SIZE, SIZE)
    assert np.array_equal(np.asarray(image), expected_image)


def test_text_to_image_chain_equals_the_diffusers_pipeline(chain, reference_pipeline) -> None:
    _assert_chain_equals_reference(chain, reference_pipeline, "A red fox, 2 tags.", num_references=0)


def test_edit_chain_with_two_references_equals_the_diffusers_pipeline(chain, reference_pipeline) -> None:
    _assert_chain_equals_reference(chain, reference_pipeline, "Swap Picture 1 and <Picture 2>", num_references=2)

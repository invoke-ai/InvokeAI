"""The Qwen-Image-2.1 denoise and model-loader nodes, run against stand-ins for the model and the context.

What the GPU parity run cannot see: the order the prefix cache is filled in when guidance changes per step, where
an image-to-image run starts on each variant's schedule, and which components the loader refuses.
"""

import itertools
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21ZeroCenterRMSNorm
from PIL import Image
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from invokeai.app.invocations.fields import ImageField, LatentsField, MetadataField, QwenImage21ConditioningField
from invokeai.app.invocations.model import (
    LoRAField,
    ModelIdentifierField,
    Qwen3VLEncoderField,
    TransformerField,
    VAEField,
)
from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_denoise import (
    LATENT_CHANNELS,
    PREFIX_CACHE_METADATA_KEY,
    QwenImage21DenoiseInvocation,
    clip_sigmas,
    kv_bytes_per_prefix_token,
    pack_latents,
    prefix_cache_fits,
    prefix_length,
    unpack_latents,
)
from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_lora_loader import (
    QwenImage21LoRACollectionLoader,
    QwenImage21LoRALoaderInvocation,
)
from invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_model_loader import QwenImage21ModelLoaderInvocation
from invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder import QwenImage21TextEncoderInvocation
from invokeai.app.invocations.vae.qwen_image_2_1_image_to_latents import QwenImage21ImageToLatentsInvocation
from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import weight_streaming
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen3VLVariantType,
    QwenImage21VariantType,
    SubModelType,
)
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    QwenImage21ConditioningInfo,
)
from invokeai.backend.util import devices

DENOISE = "invokeai.app.invocations.qwen_image_2_1.qwen_image_2_1_denoise"
# K and V of one prefix token in the released model: 32 blocks of 32 heads x 128, two bytes each in bf16.
RELEASED_KV_BYTES = 2 * 32 * 4096 * 2


def test_latents_pack_one_token_per_pixel_in_raster_order() -> None:
    latents = torch.randn(1, LATENT_CHANNELS, 2, 3)
    packed = pack_latents(latents)
    assert packed.shape == (1, 6, LATENT_CHANNELS)
    assert torch.equal(packed[0, 1 * 3 + 2], latents[0, :, 1, 2])
    assert torch.equal(unpack_latents(packed, 2, 3), latents)


class _Transformer:
    """Records each forward: which prompt it saw (by its fill value), the cache it got and the cache mode."""

    config = SimpleNamespace(causal_condition=True, num_attention_heads=2, attention_head_dim=4)
    transformer_blocks = [object(), object()]

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, str | None, float]] = []
        self.inputs: list[SimpleNamespace] = []

    def modules(self):
        return iter(())

    def __call__(
        self,
        *,
        hidden_states,
        encoder_hidden_states,
        timestep,
        kv_cache,
        kv_cache_mode,
        img_shapes,
        img_mask,
        **_kwargs,
    ):
        prompt = "pos" if float(encoder_hidden_states.mean()) > 0 else "neg"
        self.calls.append((prompt, id(kv_cache), kv_cache_mode, round(float(timestep[0]), 3)))
        self.inputs.append(
            SimpleNamespace(hidden_states=hidden_states.clone(), img_shapes=img_shapes, img_mask=img_mask)
        )
        # The transformer returns the joint sequence; the node keeps the image tokens at its end.
        return (torch.zeros(1, encoder_hidden_states.shape[1] + hidden_states.shape[1], hidden_states.shape[2]),)


class _TransformerInfo:
    def __init__(self, transformer: _Transformer, events: list[str]) -> None:
        self.model = transformer
        self.events = events

    @contextmanager
    def model_on_device(self, **_kwargs):
        self.events.append("lock")
        yield ({}, self.model)
        self.events.append("unlock")


def _context(
    transformer: _Transformer,
    variant: QwenImage21VariantType,
    init_latents: torch.Tensor | None = None,
    events: list[str] | None = None,
    *,
    infos: dict[str, QwenImage21ConditioningInfo] | None = None,
    tensors: dict[str, torch.Tensor] | None = None,
):
    events = [] if events is None else events
    infos = infos or {
        "pos": QwenImage21ConditioningInfo(prompt_embeds=torch.ones(1, 3, 8)),
        "neg": QwenImage21ConditioningInfo(prompt_embeds=-torch.ones(1, 2, 8)),
    }
    conditionings = {name: ConditioningFieldData(conditionings=[info]) for name, info in infos.items()}
    tensors = tensors or {}
    return SimpleNamespace(
        models=SimpleNamespace(
            load=lambda _identifier: _TransformerInfo(transformer, events),
            get_config=lambda _identifier: SimpleNamespace(variant=variant, format=ModelFormat.Diffusers),
        ),
        conditioning=SimpleNamespace(load=lambda name: conditionings[name]),
        tensors=SimpleNamespace(load=lambda name: tensors.get(name, init_latents)),
        util=SimpleNamespace(sd_step_callback=lambda *_args: events.append("preview")),
    )


def _denoise(**fields) -> QwenImage21DenoiseInvocation:
    model = ModelIdentifierField(key="m", hash="h", name="m", base=BaseModelType.QwenImage21, type=ModelType.Main)
    defaults = {
        "transformer": TransformerField(transformer=model, loras=[]),
        "positive_conditioning": QwenImage21ConditioningField(conditioning_name="pos"),
        "negative_conditioning": QwenImage21ConditioningField(conditioning_name="neg"),
        "latents": None,
        "denoise_mask": None,
        "reference_latents": None,
        "denoising_start": 0.0,
        "denoising_end": 1.0,
        "cfg_scale": 1.0,
        "width": 64,
        "height": 64,
        "steps": 3,
        "seed": 0,
    }
    return QwenImage21DenoiseInvocation.model_construct(**(defaults | fields))


@pytest.fixture(autouse=True)
def _cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{DENOISE}.TorchDevice.choose_torch_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(f"{DENOISE}.TorchDevice.choose_bfloat16_safe_dtype", lambda _device: torch.float32)


def test_each_guidance_branch_prefills_its_own_cache_on_the_first_step() -> None:
    transformer = _Transformer()
    # Guidance off at step 0: the negative branch must still prefill there, or step 1 decodes from an empty cache.
    _denoise(cfg_scale=[1.0, 4.0, 4.0])._run_diffusion(_context(transformer, QwenImage21VariantType.Base))

    branches = [(prompt, mode) for prompt, _cache, mode, _t in transformer.calls]
    assert branches == [
        ("pos", "extract"),
        ("neg", "extract"),
        ("pos", "cached"),
        ("neg", "cached"),
        ("pos", "cached"),
        ("neg", "cached"),
    ]
    caches = {prompt: {cache for p, cache, _m, _t in transformer.calls if p == prompt} for prompt in ("pos", "neg")}
    assert len(caches["pos"]) == len(caches["neg"]) == 1 and caches["pos"] != caches["neg"]


def test_every_preview_is_sent_while_the_transformer_is_locked() -> None:
    """A Tiny AutoEncoder preview places its TAE next to the locked model; before the lock there is none to fit."""
    events: list[str] = []

    _denoise(steps=3)._run_diffusion(_context(_Transformer(), QwenImage21VariantType.Base, events=events))

    assert events == ["lock", "preview", "preview", "preview", "preview", "unlock"]


def test_without_guidance_the_negative_prompt_is_never_run() -> None:
    transformer = _Transformer()
    _denoise(cfg_scale=1.0)._run_diffusion(_context(transformer, QwenImage21VariantType.Base))
    assert {prompt for prompt, *_ in transformer.calls} == {"pos"}


@pytest.mark.parametrize(
    ("cfg_scale", "negative_calls"),
    # One value per configured step; only the last two are reached from 0.5. Guidance on just those two runs the
    # negative prompt twice; guidance on just the skipped ones, never -- a slice off by one would run it once.
    [([1.0] * 6 + [4.0, 4.0], 2), ([4.0] * 6 + [1.0, 1.0], 0)],
    ids=["guided-tail", "guided-head"],
)
def test_image_to_image_on_turbo_starts_at_the_noise_level_of_its_strength(
    cfg_scale: list[float], negative_calls: int
) -> None:
    # Turbo's table is front-loaded (six of eight steps above 0.84). A strength of 0.5 must start at 0.5, not at
    # the table's fifth entry (0.895), which would all but discard the input image.
    transformer = _Transformer()
    init = torch.zeros(1, LATENT_CHANNELS, 4, 4)
    _denoise(
        steps=8, denoising_start=0.5, latents=LatentsField(latents_name="init"), cfg_scale=cfg_scale
    )._run_diffusion(_context(transformer, QwenImage21VariantType.Turbo, init_latents=init))

    positive = [(mode, t) for prompt, _cache, mode, t in transformer.calls if prompt == "pos"]
    assert positive == [("extract", 0.5), ("cached", 0.415)]
    assert sum(prompt == "neg" for prompt, *_ in transformer.calls) == negative_calls


def test_image_to_image_on_base_starts_at_the_step_its_strength_names() -> None:
    # Base picks by step index, as Qwen-Image and diffusers' image-to-image pipelines do: a strength of 0.5 skips
    # the first half of the steps. Its shifted schedule is still well above 0.5 there.
    from invokeai.backend.qwen_image_2_1.sampling import build_sigmas

    schedule = build_sigmas(QwenImage21VariantType.Base, 8, (64 // 16) * (64 // 16)).tolist()
    transformer = _Transformer()
    _denoise(steps=8, denoising_start=0.5, latents=LatentsField(latents_name="init"))._run_diffusion(
        _context(transformer, QwenImage21VariantType.Base, init_latents=torch.zeros(1, LATENT_CHANNELS, 4, 4))
    )

    starts = [t for prompt, _cache, _mode, t in transformer.calls if prompt == "pos"]
    assert starts == pytest.approx(schedule[4:8], abs=1e-3)
    assert starts[0] > 0.5


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (0.0, 1.0, (0, 8)),
        (0.5, 1.0, (4, 4)),
        # Rounded to the nearest step, as Qwen-Image's own denoise rounds: 5.6 -> 6, 4.8 -> 5.
        (0.7, 1.0, (6, 2)),
        (0.0, 0.6, (0, 5)),
        (0.99, 1.0, (7, 1)),
        (0.0, 0.01, (0, 1)),
        (0.25, 0.75, (2, 4)),
    ],
)
def test_a_strength_on_base_names_whole_steps_and_always_runs_one(
    start: float, end: float, expected: tuple[int, int]
) -> None:
    sigmas = [1.0 - i / 8 for i in range(9)]
    clipped, first_step = clip_sigmas(sigmas, start, end, by_noise_level=False)
    assert (first_step, len(clipped) - 1) == expected
    assert clipped == sigmas[first_step : first_step + len(clipped)]


def _released_transformer(num_blocks: int = 32) -> SimpleNamespace:
    return SimpleNamespace(
        config=SimpleNamespace(num_attention_heads=32, attention_head_dim=128), transformer_blocks=[None] * num_blocks
    )


def test_the_prefix_cache_is_priced_from_the_loaded_transformers_shape() -> None:
    assert kv_bytes_per_prefix_token(_released_transformer(), torch.bfloat16) == RELEASED_KV_BYTES == 2**19
    # A shallower model keeps fewer blocks of K and V; a float32 fallback keeps each at twice the width.
    assert kv_bytes_per_prefix_token(_released_transformer(16), torch.bfloat16) == RELEASED_KV_BYTES // 2
    assert kv_bytes_per_prefix_token(_released_transformer(), torch.float32) == 2 * RELEASED_KV_BYTES


def test_a_float32_fallback_reserves_twice_the_bfloat16_activations() -> None:
    estimate = QwenImage21DenoiseInvocation._estimate_working_memory
    base = 1024**3
    bf16_kv = kv_bytes_per_prefix_token(_released_transformer(), torch.bfloat16)
    fp32_kv = kv_bytes_per_prefix_token(_released_transformer(), torch.float32)
    bf16 = estimate(4096, 300, 300, True, True, 2, bf16_kv) - base
    assert estimate(4096, 300, 300, True, True, 4, fp32_kv) - base == 2 * bf16


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_estimate_is_priced_at_the_compute_dtypes_width(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A hard-coded width at the call site would halve the float32 estimate, or double the bf16 one CUDA runs.
    monkeypatch.setattr(f"{DENOISE}.TorchDevice.choose_bfloat16_safe_dtype", lambda _device: dtype)
    widths: list[int] = []
    estimate = QwenImage21DenoiseInvocation._estimate_working_memory

    def spy(*args):
        widths.append(args[5])
        return estimate(*args)

    monkeypatch.setattr(QwenImage21DenoiseInvocation, "_estimate_working_memory", staticmethod(spy))
    _denoise()._run_diffusion(_context(_Transformer(), QwenImage21VariantType.Base))
    assert widths == [dtype.itemsize]


class _DecodingVAE:
    """A bf16 VAE that records what it decodes and answers with a fixed opaque bf16 decode."""

    dtype = torch.bfloat16
    use_tiling = False
    tile_sample_min_height = tile_sample_min_width = 256
    tile_sample_stride_height = tile_sample_stride_width = 192

    def __init__(self, mean: list[float], std: list[float]) -> None:
        self.config = SimpleNamespace(latents_mean=mean, latents_std=std)
        self.decoded_from: torch.Tensor | None = None
        generator = torch.Generator().manual_seed(1)
        self.decode_output = (torch.rand(1, 4, 1, 64, 64, generator=generator) * 2.4 - 1.2).to(torch.bfloat16)
        self.decode_output[:, 3] = 1.0

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.bfloat16)])

    def disable_tiling(self) -> None:
        self.use_tiling = False

    def decode(self, z: torch.Tensor, return_dict: bool = False):
        self.decoded_from = z
        return (self.decode_output,)


def test_a_decode_reads_and_writes_exactly_what_the_pipeline_does() -> None:
    from diffusers.image_processor import VaeImageProcessor

    from invokeai.app.invocations.vae.qwen_image_2_1_latents_to_image import QwenImage21LatentsToImageInvocation

    generator = torch.Generator().manual_seed(0)
    latents = torch.randn(1, LATENT_CHANNELS, 4, 4, generator=generator)
    mean = torch.randn(LATENT_CHANNELS, generator=generator).tolist()
    std = (torch.rand(LATENT_CHANNELS, generator=generator) * 3).tolist()
    vae = _DecodingVAE(mean, std)
    saved: list = []

    @contextmanager
    def on_device(**_kwargs):
        yield None, vae

    def save(image):
        saved.append(image)
        return SimpleNamespace(image_name="out.png", width=image.width, height=image.height)

    context = SimpleNamespace(
        tensors=SimpleNamespace(load=lambda _name: latents),
        images=SimpleNamespace(save=save),
        models=SimpleNamespace(
            load=lambda _identifier: SimpleNamespace(
                compute_device=torch.device("cpu"), model=vae, model_on_device=on_device
            )
        ),
        config=SimpleNamespace(get=lambda: SimpleNamespace(force_tiled_decode=False, auto_tiled_decode=False)),
        util=SimpleNamespace(signal_progress=lambda _message: None),
    )
    node = QwenImage21LatentsToImageInvocation.model_construct(
        latents=LatentsField(latents_name="latents"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    )

    node.invoke(context)

    # In: the pipeline's order -- latents to bf16, the float32 statistics to bf16, the multiply-add in bf16. In
    # float32 first, a bf16 decode reads a different input for most elements.
    bf16_mean = torch.tensor(mean).view(1, -1, 1, 1, 1).to(torch.bfloat16)
    bf16_std = torch.tensor(std).view(1, -1, 1, 1, 1).to(torch.bfloat16)
    expected = latents.to(torch.bfloat16).unsqueeze(2) * bf16_std + bf16_mean
    float32_first = (
        latents.unsqueeze(2) * torch.tensor(std).view(1, -1, 1, 1, 1) + torch.tensor(mean).view(1, -1, 1, 1, 1)
    ).to(torch.bfloat16)
    assert not torch.equal(expected, float32_first)
    assert torch.equal(vae.decoded_from, expected)
    # Out: the pixels diffusers' own post-processing makes of the same bf16 decode.
    pipeline = VaeImageProcessor(vae_scale_factor=16).postprocess(vae.decode_output[:, :, 0], output_type="pil")[0]
    assert np.array_equal(np.asarray(saved[0]), np.asarray(pipeline.convert("RGB")))


META = torch.device("meta")


GIB = 1024**3


@pytest.fixture
def meta_is_miopen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Price a `meta` compute device as an AMD GPU, where decode and encode cost differently, without needing one; the
    session device stays the CPU."""
    from invokeai.backend.qwen_image_2_1 import vae
    from invokeai.backend.working_memory import spec
    from invokeai.backend.working_memory.platform import Platform

    real = spec.platform_for
    for module in (spec, vae):
        monkeypatch.setattr(
            module, "platform_for", lambda d: Platform("miopen", "native", "linux") if d.type == "meta" else real(d)
        )


class _Float32Params:
    """A stand-in VAE's float32 weights, so the element size the node reads is not the bf16 its compute dtype has."""

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.float32)])


def _vae_context(vae, reservations: list, **extra) -> SimpleNamespace:
    """The VAE's device holds 20 GiB of untiled working memory before the nodes tile."""

    @contextmanager
    def on_device(**kwargs):
        reservations.append(kwargs)
        yield None, vae

    return SimpleNamespace(
        models=SimpleNamespace(
            load=lambda _identifier: SimpleNamespace(
                compute_device=META,
                model=vae,
                model_on_device=on_device,
                untiled_pass_limit_bytes=lambda *_: 20 * GIB,
                pass_limit_after_lock_bytes=lambda *_: None,
            )
        ),
        config=SimpleNamespace(get=lambda: SimpleNamespace(force_tiled_decode=False, auto_tiled_decode=True)),
        util=SimpleNamespace(signal_progress=lambda _message: None),
        **extra,
    )


def test_a_decode_reserves_its_estimate_on_the_vaes_compute_device(meta_is_miopen) -> None:
    from invokeai.app.invocations.vae.qwen_image_2_1_latents_to_image import QwenImage21LatentsToImageInvocation
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    class _VAE(_Float32Params, _DecodingVAE):
        def enable_tiling(self, **_geometry) -> None:
            self.use_tiling = True

    vae = _VAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _vae_context(
        vae,
        reservations,
        tensors=SimpleNamespace(load=lambda _name: torch.zeros(1, LATENT_CHANNELS, 96, 96)),
        images=SimpleNamespace(save=lambda image: SimpleNamespace(image_name="out.png", width=64, height=64)),
    )
    QwenImage21LatentsToImageInvocation.model_construct(
        latents=LatentsField(latents_name="latents"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    ).invoke(context)

    # 96x96 latents are a 1536x1536 frame. Its fp32 decode measured ~35 GiB untiled, past the device's 20, so it is
    # tiled up front -- an encode of it measured ~10 GiB and would not be -- at the largest tile those 20 GiB hold, as
    # `meta` reports no memory of its own: a 1024px one prices at ~23.
    expected = estimate_working_memory("decode", 1536, 1536, 768, 4, META)
    assert reservations == [{"working_memory": expected}]
    assert expected != estimate_working_memory("encode", 1536, 1536, 768, 4, META)
    assert expected != estimate_working_memory("decode", 1536, 1536, 768, 4, torch.device("cpu"))


@pytest.mark.parametrize(
    ("tiled", "tile_size", "side", "tile"),
    # A 2560x2560 fp32 encode prices past the device's 20 GiB untiled: tiled up front at the largest tile, which fits.
    [(False, 0, 1536, None), (True, 512, 1536, 512), (False, 0, 2560, 1024)],
    ids=["whole", "tiled", "tiled_up_front"],
)
def test_an_encode_reserves_its_estimate_on_the_vaes_compute_device(
    meta_is_miopen, tiled: bool, tile_size: int, side: int, tile: int | None
) -> None:
    from PIL import Image

    from invokeai.app.invocations.fields import ImageField
    from invokeai.app.invocations.vae.qwen_image_2_1_image_to_latents import QwenImage21ImageToLatentsInvocation
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    class _EncodingVAE(_Float32Params):
        dtype = torch.bfloat16
        use_tiling = False
        tile_sample_min_height = tile_sample_min_width = 256
        tile_sample_stride_height = tile_sample_stride_width = 192
        config = SimpleNamespace(latents_mean=[0.0] * LATENT_CHANNELS, latents_std=[1.0] * LATENT_CHANNELS)

        def disable_tiling(self) -> None:
            self.use_tiling = False

        def enable_tiling(self, **_geometry) -> None:
            self.use_tiling = True

        def encode(self, pixels: torch.Tensor):
            latents = torch.zeros(1, LATENT_CHANNELS, 1, pixels.shape[-2] // 16, pixels.shape[-1] // 16)
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latents))

    reservations: list = []
    context = _vae_context(
        _EncodingVAE(),
        reservations,
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (side, side))),
        tensors=SimpleNamespace(save=lambda tensor: "latents"),
    )
    QwenImage21ImageToLatentsInvocation.model_construct(
        image=ImageField(image_name="in.png"), vae=SimpleNamespace(vae=None), tiled=tiled, tile_size=tile_size
    ).invoke(context)

    # An fp32 encode of 1536x1536 measured ~10 GiB untiled: it stays whole on the 20 GiB device, where a decode would
    # be tiled, unless the node asks for tiles; then it reserves its tile.
    expected = estimate_working_memory("encode", side, side, tile, 4, META)
    assert reservations == [{"working_memory": expected}]
    assert expected != estimate_working_memory("decode", side, side, tile, 4, META)
    assert expected != estimate_working_memory("encode", side, side, tile, 4, torch.device("cpu"))
    if tile is not None:
        assert (
            expected.reservation_bytes < estimate_working_memory("encode", side, side, None, 4, META).reservation_bytes
        )


def _loader(**fields) -> QwenImage21ModelLoaderInvocation:
    def ident(key: str, base: BaseModelType, type: ModelType) -> ModelIdentifierField:
        return ModelIdentifierField(key=key, hash=key, name=key, base=base, type=type)

    defaults = {
        "model": ident("main", BaseModelType.QwenImage21, ModelType.Main),
        "vae_model": None,
        "qwen3_vl_encoder_model": None,
        "qwen3_vl_vision_tower_model": None,
    }
    return QwenImage21ModelLoaderInvocation.model_construct(
        **(defaults | {k: ident(*v) if isinstance(v, tuple) else v for k, v in fields.items()})
    )


def _loader_context(
    main_format: ModelFormat,
    encoder_variant: Qwen3VLVariantType = Qwen3VLVariantType.Qwen3VL_8B,
    encoder_format: ModelFormat = ModelFormat.Checkpoint,
    tower_variant: Qwen3VLVariantType = Qwen3VLVariantType.Qwen3VL_8B,
):
    configs = {
        "main": SimpleNamespace(name="main", base=BaseModelType.QwenImage21, type=ModelType.Main, format=main_format),
        "vae": SimpleNamespace(name="vae", base=BaseModelType.QwenImage21, type=ModelType.VAE),
        "wan_vae": SimpleNamespace(name="wan_vae", base=BaseModelType.Wan, type=ModelType.VAE),
        "encoder": SimpleNamespace(
            name="encoder", type=ModelType.Qwen3VLEncoder, variant=encoder_variant, format=encoder_format
        ),
        "tower": SimpleNamespace(
            name="mmproj", type=ModelType.Qwen3VLVisionTower, variant=tower_variant, format=ModelFormat.GGUFQuantized
        ),
    }
    return SimpleNamespace(models=SimpleNamespace(get_config=lambda identifier: configs[identifier.key]))


def test_a_gguf_transformer_without_components_is_refused() -> None:
    with pytest.raises(ValueError, match="no VAE of its own"):
        _loader().invoke(_loader_context(ModelFormat.GGUFQuantized))


def test_a_gguf_transformer_takes_the_standalone_components() -> None:
    output = _loader(
        vae_model=("vae", BaseModelType.QwenImage21, ModelType.VAE),
        qwen3_vl_encoder_model=("encoder", BaseModelType.Any, ModelType.Qwen3VLEncoder),
    ).invoke(_loader_context(ModelFormat.GGUFQuantized))
    assert output.vae.vae.key == "vae"
    assert output.qwen3_vl_encoder.text_encoder.key == "encoder"


_VAE_ID = ("vae", BaseModelType.QwenImage21, ModelType.VAE)


def test_another_familys_vae_is_refused() -> None:
    loader = _loader(vae_model=("wan_vae", BaseModelType.Wan, ModelType.VAE))
    with pytest.raises(ValueError, match="not a Qwen-Image-2.1 VAE"):
        loader.invoke(_loader_context(ModelFormat.Diffusers))


def test_the_4b_encoder_is_refused() -> None:
    loader = _loader(qwen3_vl_encoder_model=("encoder", BaseModelType.Any, ModelType.Qwen3VLEncoder))
    with pytest.raises(ValueError, match="8B"):
        loader.invoke(_loader_context(ModelFormat.Diffusers, encoder_variant=Qwen3VLVariantType.Qwen3VL_4B))


_TOWER = ("tower", BaseModelType.Any, ModelType.Qwen3VLVisionTower)
_ENCODER = ("encoder", BaseModelType.Any, ModelType.Qwen3VLEncoder)


def test_a_gguf_encoder_takes_the_vision_tower_model() -> None:
    output = _loader(qwen3_vl_encoder_model=_ENCODER, qwen3_vl_vision_tower_model=_TOWER, vae_model=_VAE_ID).invoke(
        _loader_context(ModelFormat.GGUFQuantized, encoder_format=ModelFormat.GGUFQuantized)
    )

    tower = output.qwen3_vl_encoder.vision_tower
    assert tower is not None
    assert (tower.key, tower.submodel_type) == ("tower", None)


def test_without_a_vision_tower_model_the_encoder_field_carries_none() -> None:
    output = _loader(qwen3_vl_encoder_model=_ENCODER, vae_model=_VAE_ID).invoke(
        _loader_context(ModelFormat.GGUFQuantized, encoder_format=ModelFormat.GGUFQuantized)
    )
    assert output.qwen3_vl_encoder.vision_tower is None


@pytest.mark.parametrize("encoder_format", [ModelFormat.Checkpoint, ModelFormat.Qwen3VLEncoder])
def test_a_vision_tower_model_beside_an_encoder_with_its_own_tower_is_refused(encoder_format: ModelFormat) -> None:
    loader = _loader(qwen3_vl_encoder_model=_ENCODER, qwen3_vl_vision_tower_model=_TOWER, vae_model=_VAE_ID)
    with pytest.raises(ValueError, match="pairs only with a GGUF Qwen3-VL encoder"):
        loader.invoke(_loader_context(ModelFormat.GGUFQuantized, encoder_format=encoder_format))


def test_a_vision_tower_model_on_a_diffusers_model_without_an_encoder_is_refused() -> None:
    loader = _loader(qwen3_vl_vision_tower_model=_TOWER)
    with pytest.raises(ValueError, match="pairs only with a GGUF Qwen3-VL encoder"):
        loader.invoke(_loader_context(ModelFormat.Diffusers))


def test_the_4b_vision_tower_is_refused() -> None:
    loader = _loader(qwen3_vl_encoder_model=_ENCODER, qwen3_vl_vision_tower_model=_TOWER, vae_model=_VAE_ID)
    context = _loader_context(
        ModelFormat.GGUFQuantized, encoder_format=ModelFormat.GGUFQuantized, tower_variant=Qwen3VLVariantType.Qwen3VL_4B
    )
    with pytest.raises(ValueError, match="4B vision tower"):
        loader.invoke(context)


def test_another_model_as_the_vision_tower_is_refused() -> None:
    loader = _loader(qwen3_vl_encoder_model=_ENCODER, qwen3_vl_vision_tower_model=("encoder", *_ENCODER[1:]))
    # The 8B encoder has the right size and is no tower: the message must not call it one.
    with pytest.raises(ValueError, match=r"'encoder' is not a Qwen3-VL vision tower") as raised:
        loader.invoke(_loader_context(ModelFormat.Diffusers, encoder_format=ModelFormat.GGUFQuantized))
    assert "8B vision tower" not in str(raised.value)


def _edit_prompt(sign: float, grids: list[tuple[int, int]]) -> QwenImage21ConditioningInfo:
    """A prompt encoded with references: a token, then one run of image slots per reference, then a token."""
    mask = [False]
    for rows, columns in grids:
        mask += [True] * (rows * columns) + [False]
    return QwenImage21ConditioningInfo(
        prompt_embeds=sign * torch.ones(1, len(mask), 8),
        image_pad_mask=torch.tensor([mask]),
        reference_grids=tuple(grids),
    )


def _edit_context(transformer, prompt_grids, references: dict[str, torch.Tensor], negative=None):
    infos = {"pos": _edit_prompt(1.0, prompt_grids), "neg": negative or _edit_prompt(-1.0, prompt_grids)}
    return _context(transformer, QwenImage21VariantType.Base, infos=infos, tensors=references)


def test_references_lead_the_image_tokens_and_fill_the_prompts_slots() -> None:
    transformer = _Transformer()
    # A 4x8 reference is 32 latent tokens in 2x4 slots; the 64x64 target is 4x4.
    reference = torch.randn(1, LATENT_CHANNELS, 4, 8)
    _denoise(reference_latents=[LatentsField(latents_name="ref")], steps=1)._run_diffusion(
        _edit_context(transformer, [(2, 4)], {"ref": reference})
    )

    seen = transformer.inputs[0]
    assert seen.img_shapes == [[(1, 4, 8), (1, 4, 4)]]
    assert seen.hidden_states.shape[1] == 32 + 16
    assert torch.equal(seen.hidden_states[:, :32], pack_latents(reference))
    # The prompt's own mask, then one slot per 2x2 group of the target's 4x4 latents.
    assert seen.img_mask.tolist() == [[False] + [True] * 8 + [False] + [True] * 4]


def test_references_that_do_not_fill_the_slots_are_refused() -> None:
    context = _edit_context(_Transformer(), [(2, 2)], {"ref": torch.zeros(1, LATENT_CHANNELS, 4, 8)})
    with pytest.raises(ValueError, match=r"positive prompt was encoded with 1 reference image\(s\) \(64x64\)"):
        _denoise(reference_latents=LatentsField(latents_name="ref"))._run_diffusion(context)


def test_two_references_of_one_size_in_swapped_order_are_refused() -> None:
    # Landscape then portrait in the prompt; portrait then landscape as latents. The slot counts agree.
    context = _edit_context(
        _Transformer(),
        [(2, 4), (4, 2)],
        {"portrait": torch.zeros(1, LATENT_CHANNELS, 8, 4), "landscape": torch.zeros(1, LATENT_CHANNELS, 4, 8)},
    )
    latents = [LatentsField(latents_name="portrait"), LatentsField(latents_name="landscape")]
    with pytest.raises(ValueError, match="in reference mode, from the same images and in the same order"):
        _denoise(reference_latents=latents)._run_diffusion(context)


def test_latents_from_another_vae_are_refused() -> None:
    context = _edit_context(_Transformer(), [(2, 4)], {"ref": torch.zeros(1, 16, 4, 8)})
    with pytest.raises(ValueError, match="64 channels"):
        _denoise(reference_latents=LatentsField(latents_name="ref"))._run_diffusion(context)


def test_a_negative_prompt_encoded_without_the_references_is_refused() -> None:
    context = _edit_context(
        _Transformer(),
        [(2, 4)],
        {"ref": torch.zeros(1, LATENT_CHANNELS, 4, 8)},
        negative=QwenImage21ConditioningInfo(prompt_embeds=-torch.ones(1, 2, 8)),
    )
    with pytest.raises(ValueError, match="negative prompt was encoded with 0"):
        _denoise(reference_latents=LatentsField(latents_name="ref"), cfg_scale=4.0)._run_diffusion(context)


def test_the_prefix_counts_each_reference_slot_as_four_latent_tokens() -> None:
    # A 1 MP reference is 32x32 slots: 1024 slots in the prompt, 4096 tokens in the joint sequence.
    info = _edit_prompt(1.0, [(32, 32)])
    assert prefix_length(info) == info.prompt_embeds.shape[1] + 3 * 1024


def test_the_prefix_caches_are_reserved_only_when_they_are_kept() -> None:
    estimate = QwenImage21DenoiseInvocation._estimate_working_memory
    prefix = 4200
    cached = estimate(4096, prefix, prefix, True, True, 2, RELEASED_KV_BYTES)
    recomputed = estimate(4096, prefix, prefix, True, False, 2, RELEASED_KV_BYTES)
    # K and V of every prefix token in all 32 blocks, per guidance branch: ~2 GiB per 1 MP reference.
    assert cached - recomputed == 2 * prefix * RELEASED_KV_BYTES


def test_caches_larger_than_half_the_card_are_not_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _device: SimpleNamespace(total_memory=24 * 2**30))
    cuda = torch.device("cuda")
    # Two references at CFG fit a 24 GB card; four do not.
    assert prefix_cache_fits(2 * 2 * 4200 * RELEASED_KV_BYTES, cuda)
    assert not prefix_cache_fits(2 * 4 * 4200 * RELEASED_KV_BYTES, cuda)


@pytest.mark.parametrize(
    ("platform", "cuda_gib", "host_gib", "pending_gib", "usable_gib"),
    [("linux", 32, 22, 2, 20), ("win32", 32, 22, 2, 20), ("win32", 18, 22, 2, 18), ("linux", 32, 2, 2, 0)],
    ids=["host-after-pins", "commit-after-pins", "cuda-pool", "exhausted"],
)
def test_integrated_cuda_prefix_cache_uses_host_headroom(
    monkeypatch: pytest.MonkeyPatch, platform: str, cuda_gib: int, host_gib: int, pending_gib: int, usable_gib: int
) -> None:
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(is_integrated=True))
    monkeypatch.setattr(devices, "sys", SimpleNamespace(platform=platform, maxsize=devices.sys.maxsize))
    monkeypatch.setattr(devices, "_host_memory_available", lambda: host_gib * GIB)
    monkeypatch.setattr(devices, "_windows_commit_available", lambda: host_gib * GIB)
    monkeypatch.setattr(devices.TorchDevice, "cuda_mem_get_info", lambda _: (cuda_gib * GIB, 32 * GIB))
    registry = weight_streaming.PinnedStorageRegistry()
    registry._host_reserved_bytes = pending_gib * GIB
    monkeypatch.setattr(weight_streaming, "PINNED_STORAGES", registry)

    # Registrations consume host or commit headroom only. Windows independently caps CUDA allocations.
    cuda = torch.device("cuda:1")
    assert prefix_cache_fits(usable_gib * GIB // 2, cuda)
    assert not prefix_cache_fits(usable_gib * GIB // 2 + 1, cuda)


@pytest.mark.parametrize("backend", ["cuda", "xpu"])
def test_an_unknown_card_size_does_not_disable_prefix_caching(monkeypatch: pytest.MonkeyPatch, backend: str) -> None:
    monkeypatch.setattr(devices, "xpu_device_is_integrated", lambda _: False)
    monkeypatch.setattr(
        getattr(torch, backend), "get_device_properties", lambda _: SimpleNamespace(is_integrated=False, total_memory=0)
    )
    assert prefix_cache_fits(16 * GIB, torch.device(backend, 1))


@pytest.mark.parametrize(("integrated", "fits"), [(False, False), (True, True)], ids=["discrete", "integrated"])
def test_a_discrete_xpu_card_is_limited_like_any_dedicated_card(
    monkeypatch: pytest.MonkeyPatch, integrated: bool, fits: bool
) -> None:
    # Four references at CFG hold ~16 GiB: more than half a 16 GB Arc card. An integrated GPU shares system RAM,
    # which the cache does not budget as a card.
    monkeypatch.setattr("invokeai.backend.util.devices.xpu_device_is_integrated", lambda _device: integrated)
    monkeypatch.setattr(torch.xpu, "get_device_properties", lambda _device: SimpleNamespace(total_memory=16 * 2**30))
    assert prefix_cache_fits(2 * 4 * 4200 * RELEASED_KV_BYTES, torch.device("xpu")) is fits
    assert prefix_cache_fits(2 * 4 * 4200 * RELEASED_KV_BYTES, torch.device("cpu"))


def test_without_room_for_the_caches_every_step_runs_the_whole_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{DENOISE}.prefix_cache_fits", lambda _bytes, _device: False)
    transformer = _Transformer()
    _denoise(reference_latents=LatentsField(latents_name="ref"), cfg_scale=4.0)._run_diffusion(
        _edit_context(transformer, [(2, 4)], {"ref": torch.zeros(1, LATENT_CHANNELS, 4, 8)})
    )
    assert {(cache, mode) for _prompt, cache, mode, _t in transformer.calls} == {(id(None), None)}


def test_a_later_step_decodes_from_the_cache_its_prefill_filled_with_the_references() -> None:
    transformer = _Transformer()
    reference = torch.randn(1, LATENT_CHANNELS, 4, 8)
    _denoise(reference_latents=[LatentsField(latents_name="ref")], steps=2)._run_diffusion(
        _edit_context(transformer, [(2, 4)], {"ref": reference})
    )

    assert [(prompt, mode) for prompt, _cache, mode, _t in transformer.calls] == [("pos", "extract"), ("pos", "cached")]
    # One cache for the run: the cached step reads what the prefill wrote.
    assert len({cache for _prompt, cache, _mode, _t in transformer.calls}) == 1
    # The transformer rebuilds the joint sequence on every step, so the cached step still needs the references in
    # front of the target, and the same layout.
    for seen in transformer.inputs:
        assert seen.img_shapes == [[(1, 4, 8), (1, 4, 4)]]
        assert torch.equal(seen.hidden_states[:, :32], pack_latents(reference))
        assert seen.img_mask.tolist() == [[False] + [True] * 8 + [False] + [True] * 4]


def test_large_references_before_a_small_target_price_the_last_references_attention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sides: list[int] = []

    def score_bytes(*, seq_len: int, **_kwargs) -> int:
        sides.append(seq_len)
        return 0

    monkeypatch.setattr(f"{DENOISE}.sdpa_score_matrix_bytes", score_bytes)
    # Four 1 MP references (32x32 slots, 64x64 latents each) before a 256x256 target (16x16 latents).
    grids = [(32, 32)] * 4
    references = {f"ref{i}": torch.zeros(1, LATENT_CHANNELS, 64, 64) for i in range(4)}
    _denoise(
        reference_latents=[LatentsField(latents_name=name) for name in references], width=256, height=256, steps=1
    )._run_diffusion(_edit_context(_Transformer(), grids, references))

    # The prompt's layout: one text token, then each reference's 4096 latent tokens and one text token. The last
    # reference's 4096 queries attend over every key up to its end: 4 * 4096 + 4 of them. The target's call is
    # 256 x (16389 + 256), a sixteenth of that.
    largest = 4096 * (4 * 4096 + 4)
    assert len(sides) == 1
    assert (sides[0] - 1) ** 2 < largest <= sides[0] ** 2


@pytest.mark.parametrize("cache_fits", [True, False], ids=["cached", "recomputed"])
def test_the_metadata_records_whether_the_prefix_was_cached(cache_fits: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(f"{DENOISE}.prefix_cache_fits", lambda _bytes, _device: cache_fits)
    context = _edit_context(_Transformer(), [(2, 4)], {"ref": torch.zeros(1, LATENT_CHANNELS, 4, 8)})
    context.tensors.save = lambda tensor: "out"
    node = _denoise(
        reference_latents=LatentsField(latents_name="ref"),
        cfg_scale=4.0,
        seed=7,
        steps=3,
        metadata=MetadataField.model_validate({"positive_prompt": "a cat"}),
    )

    output = node.invoke(context)

    # What the graph recorded passes through, with the denoise fields and cache mode beside it.
    assert output.metadata.root["positive_prompt"] == "a cat"
    assert output.metadata.root["seed"] == 7
    assert output.metadata.root["steps"] == 3
    assert output.metadata.root["cfg_scale"] == 4.0
    assert output.metadata.root[PREFIX_CACHE_METADATA_KEY] is cache_fits
    assert (output.latents.latents_name, output.width, output.height) == ("out", 64, 64)


def _standalone_encoder_node(*, tokenizer_from=None, vision_tower=None) -> QwenImage21TextEncoderInvocation:
    encoder = ModelIdentifierField(
        key="enc", hash="h", name="qwen3vl_8b", base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder
    )
    return QwenImage21TextEncoderInvocation.model_construct(
        prompt="swap them",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=tokenizer_from or encoder, text_encoder=encoder, vision_tower=vision_tower, loras=[]
        ),
        reference_images=[ImageField(image_name="ref.png")],
    )


def _encoder_config(model_format: ModelFormat):
    return SimpleNamespace(
        name="qwen3vl_8b", base=BaseModelType.Any, type=ModelType.Qwen3VLEncoder, format=model_format
    )


def test_a_standalone_checkpoint_encoder_brings_the_tower_and_the_processor() -> None:
    context = SimpleNamespace(
        models=SimpleNamespace(get_config=lambda _identifier: _encoder_config(ModelFormat.Checkpoint))
    )
    tower, processor = _standalone_encoder_node()._edit_identifiers(context)
    assert (tower.key, tower.submodel_type) == ("enc", SubModelType.VisionEncoder)
    assert (processor.key, processor.submodel_type) == ("enc", SubModelType.Processor)


def test_a_gguf_encoder_cannot_read_references() -> None:
    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (64, 64))),
        models=SimpleNamespace(get_config=lambda _identifier: _encoder_config(ModelFormat.GGUFQuantized)),
    )
    with pytest.raises(ValueError, match="'qwen3vl_8b' has none.*non-GGUF Qwen3-VL 8B encoder.*vision tower model"):
        _standalone_encoder_node().invoke(context)


def test_a_gguf_encoder_reads_references_through_the_vision_tower_model() -> None:
    mmproj = ModelIdentifierField(
        key="mmproj", hash="h", name="mmproj", base=BaseModelType.Any, type=ModelType.Qwen3VLVisionTower
    )
    context = SimpleNamespace(
        models=SimpleNamespace(get_config=lambda _identifier: _encoder_config(ModelFormat.GGUFQuantized))
    )

    tower, processor = _standalone_encoder_node(vision_tower=mmproj)._edit_identifiers(context)

    # The mmproj file is the tower itself, loaded whole; the processor still comes from the encoder's tokenizer.
    assert (tower.key, tower.submodel_type) == ("mmproj", None)
    assert (processor.key, processor.submodel_type) == ("enc", SubModelType.Processor)


def test_a_tower_and_an_encoder_on_different_devices_are_refused_with_the_fix() -> None:
    mmproj = ModelIdentifierField(
        key="mmproj", hash="h", name="mmproj", base=BaseModelType.Any, type=ModelType.Qwen3VLVisionTower
    )
    devices = {"enc": torch.device("meta"), "mmproj": torch.device("cpu")}
    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (64, 64))),
        models=SimpleNamespace(
            get_config=lambda _identifier: _encoder_config(ModelFormat.GGUFQuantized),
            load=lambda identifier: SimpleNamespace(compute_device=devices[identifier.key]),
        ),
        util=SimpleNamespace(signal_progress=lambda _message: None),
    )

    with pytest.raises(RuntimeError, match="same CPU Only setting in the Model Manager"):
        _standalone_encoder_node(vision_tower=mmproj).invoke(context)


def test_a_vision_tower_model_does_not_replace_the_tower_an_encoder_already_has() -> None:
    mmproj = ModelIdentifierField(
        key="mmproj", hash="h", name="mmproj", base=BaseModelType.Any, type=ModelType.Qwen3VLVisionTower
    )
    context = SimpleNamespace(
        models=SimpleNamespace(get_config=lambda _identifier: _encoder_config(ModelFormat.Checkpoint))
    )

    tower, _processor = _standalone_encoder_node(vision_tower=mmproj)._edit_identifiers(context)

    assert (tower.key, tower.submodel_type) == ("enc", SubModelType.VisionEncoder)


def _pipeline_encoder_node(num_references: int) -> QwenImage21TextEncoderInvocation:
    main = ModelIdentifierField(
        key="qwen21", hash="h", name="Qwen-Image-2.1", base=BaseModelType.QwenImage21, type=ModelType.Main
    )
    return QwenImage21TextEncoderInvocation.model_construct(
        prompt="Combine the subjects of all reference images.",
        qwen3_vl_encoder=Qwen3VLEncoderField(
            tokenizer=main.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
            text_encoder=main.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
            loras=[],
        ),
        reference_images=[ImageField(image_name=f"ref{i}.png") for i in range(num_references)],
    )


def test_the_processor_comes_from_the_qwen_image_2_1_pipeline_the_tokenizer_is_from() -> None:
    context = SimpleNamespace(
        models=SimpleNamespace(
            get_config=lambda _identifier: SimpleNamespace(
                base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Diffusers
            )
        )
    )
    tower, processor = _pipeline_encoder_node(1)._edit_identifiers(context)
    assert (tower.key, tower.submodel_type) == ("qwen21", SubModelType.VisionEncoder)
    assert (processor.key, processor.submodel_type) == ("qwen21", SubModelType.Processor)


def _mixed_node(encoder_key: str) -> QwenImage21TextEncoderInvocation:
    """The pipeline's tokenizer beside a standalone encoder, the way a graph can pair them."""
    node = _pipeline_encoder_node(1)
    encoder = ModelIdentifierField(
        key=encoder_key,
        hash="h",
        name="qwen3vl_8b",
        base=BaseModelType.Any,
        type=ModelType.Qwen3VLEncoder,
        submodel_type=SubModelType.TextEncoder,
    )
    return node.model_copy(
        update={
            "qwen3_vl_encoder": Qwen3VLEncoderField(
                tokenizer=node.qwen3_vl_encoder.tokenizer, text_encoder=encoder, loras=[]
            )
        }
    )


def _by_key(configs: dict):
    return SimpleNamespace(models=SimpleNamespace(get_config=lambda identifier: configs[identifier.key]))


_PIPELINE_CONFIG = SimpleNamespace(
    name="pipe", base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Diffusers
)


def test_a_gguf_encoder_beside_the_pipelines_tokenizer_cannot_read_references() -> None:
    # The tokenizer passes; the encoder, whose tower the pipeline does not bring, does not.
    context = _by_key({"qwen21": _PIPELINE_CONFIG, "enc": _encoder_config(ModelFormat.GGUFQuantized)})

    with pytest.raises(ValueError, match="has none"):
        _mixed_node("enc")._edit_identifiers(context)


@pytest.mark.parametrize("model_format", [ModelFormat.Checkpoint, ModelFormat.Qwen3VLEncoder])
def test_a_standalone_encoder_beside_the_pipelines_tokenizer_brings_the_tower(model_format: ModelFormat) -> None:
    # The HF-folder format (`Qwen3VLEncoder`) serves the tower too.
    context = _by_key({"qwen21": _PIPELINE_CONFIG, "enc": _encoder_config(model_format)})
    tower, processor = _mixed_node("enc")._edit_identifiers(context)

    assert (tower.key, tower.submodel_type) == ("enc", SubModelType.VisionEncoder)
    assert (processor.key, processor.submodel_type) == ("qwen21", SubModelType.Processor)


def test_more_references_than_the_architecture_reads_are_refused_before_anything_loads() -> None:
    # The context has no images or models: reaching either would fail with another error.
    with pytest.raises(ValueError, match="at most 4 reference images; this prompt has 5"):
        _pipeline_encoder_node(5).invoke(SimpleNamespace())


class _ReservationRecorded(Exception):
    pass


def _encode_until_reservation(num_references: int, image_size: int = 1024) -> tuple[list[int], list[SubModelType]]:
    """Runs the node until the encoder would move to the device; returns what it reserved and what it loaded."""
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer

    reserved: list[int] = []
    loaded: list[SubModelType] = []

    @contextmanager
    def on_device(*, working_mem_bytes: int):
        reserved.append(working_mem_bytes)
        raise _ReservationRecorded
        yield  # pragma: no cover

    text_encoder = torch.nn.Module()
    text_encoder.language_model = torch.nn.Linear(2, 2)
    text_encoder.visual = torch.nn.Identity()
    tower = torch.nn.Linear(2, 2)
    # The released tower's attention geometry.
    tower.config = SimpleNamespace(num_heads=16, hidden_size=1152)
    infos = {
        SubModelType.TextEncoder: SimpleNamespace(
            model=text_encoder, compute_device=torch.device("cpu"), model_on_device=on_device
        ),
        SubModelType.VisionEncoder: SimpleNamespace(
            model=tower, compute_device=torch.device("cpu"), model_on_device=lambda: nullcontext((None, tower))
        ),
        SubModelType.Tokenizer: nullcontext(load_bundled_qwen3_vl_tokenizer()),
        SubModelType.Processor: SimpleNamespace(model_on_device=lambda: nullcontext((None, None))),
    }

    def load(identifier):
        loaded.append(identifier.submodel_type)
        return infos[identifier.submodel_type]

    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (image_size, image_size))),
        models=SimpleNamespace(
            get_config=lambda _identifier: SimpleNamespace(
                base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Diffusers
            ),
            load=load,
        ),
        util=SimpleNamespace(signal_progress=lambda _message: None),
    )
    with pytest.raises(_ReservationRecorded):
        _pipeline_encoder_node(num_references).invoke(context)
    return reserved, loaded


@pytest.mark.parametrize("num_references", [0, 2], ids=["text-only", "edit"])
def test_only_an_edit_loads_the_vision_tower(num_references: int) -> None:
    _, loaded = _encode_until_reservation(num_references, image_size=64)
    # The encoder is the tower-less one either way: its language model is cached once for both.
    assert loaded[0] is SubModelType.TextEncoder and SubModelType.TextEncoder not in loaded[1:]
    assert (SubModelType.VisionEncoder in loaded) is bool(num_references)
    assert (SubModelType.Processor in loaded) is bool(num_references)


class _EncodeFailed(Exception):
    pass


@pytest.mark.parametrize("fail", [False, True], ids=["encoded", "failed"])
def test_an_edit_encodes_with_the_tower_attached_and_detaches_it(fail: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end through the node with a tiny Qwen3-VL split the way the pipeline loader caches it."""
    import copy

    from transformers import Qwen2VLImageProcessor, Qwen3VLModel, Qwen3VLProcessor
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

    from invokeai.app.invocations.text_encoder import qwen_image_2_1_text_encoder as node_module
    from invokeai.backend.model_manager.util.qwen3_vl import drop_qwen3vl_visual_tower
    from invokeai.backend.qwen3_vl.qwen3_vl_assets import load_bundled_qwen3_vl_tokenizer
    from invokeai.backend.qwen_image_2_1.text_encoding import encode_prompt
    from invokeai.backend.qwen_image_2_1.vae import to_reference
    from tests.backend.model_manager.load.qwen3vl_gguf_fixture import tiny_qwen3vl_config

    monkeypatch.setattr(f"{node_module.__name__}.TorchDevice.choose_bfloat16_safe_dtype", lambda _d: torch.float32)
    tokenizer = load_bundled_qwen3_vl_tokenizer()
    processor = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(patch_size=16, merge_size=2, temporal_patch_size=2),
        tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(),
    )
    config = tiny_qwen3vl_config()
    config.text_config.vocab_size = len(tokenizer)
    torch.manual_seed(0)
    built_in = Qwen3VLModel(config).float().eval()
    tower = copy.deepcopy(built_in.visual)
    encoder = copy.deepcopy(built_in)
    drop_qwen3vl_visual_tower(encoder)

    def info(model):
        return SimpleNamespace(
            model=model, compute_device=torch.device("cpu"), model_on_device=lambda **_kw: nullcontext((None, model))
        )

    infos = {
        SubModelType.TextEncoder: info(encoder),
        SubModelType.VisionEncoder: info(tower),
        SubModelType.Tokenizer: nullcontext(tokenizer),
        SubModelType.Processor: info(processor),
    }
    saved: list[ConditioningFieldData] = []
    reference = Image.new("RGB", (64, 64), (200, 30, 30))
    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name: reference),
        models=SimpleNamespace(
            get_config=lambda _identifier: SimpleNamespace(
                base=BaseModelType.QwenImage21, type=ModelType.Main, format=ModelFormat.Diffusers
            ),
            load=lambda identifier: infos[identifier.submodel_type],
        ),
        conditioning=SimpleNamespace(save=lambda data: saved.append(data) or "cond"),
        util=SimpleNamespace(signal_progress=lambda _message: None),
    )
    node = _pipeline_encoder_node(1)
    if fail:

        def failing_encode(*_args, **_kwargs):
            raise _EncodeFailed

        monkeypatch.setattr(node_module, "encode_prompt", failing_encode)
        with pytest.raises(_EncodeFailed):
            node.invoke(context)
    else:
        node.invoke(context)
        expected = encode_prompt(
            built_in, tokenizer, node.prompt, torch.device("cpu"), processor=processor, images=[to_reference(reference)]
        )
        info_out = saved[0].conditionings[0]
        assert torch.equal(info_out.prompt_embeds, expected.embeds)
        assert torch.equal(info_out.image_pad_mask, expected.image_pad_mask)

    # The cached encoder is left as it was loaded, whether the encode finished or not.
    assert isinstance(encoder.visual, torch.nn.Identity)


@pytest.mark.parametrize("num_references", [0, 4])
def test_the_encoder_reserves_room_for_the_attention_its_references_need(
    num_references: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The measurement below is a bf16 one; on a CPU without bf16 the node would price float32, twice as much.
    monkeypatch.setattr(
        "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.TorchDevice.choose_bfloat16_safe_dtype",
        lambda _device: torch.bfloat16,
    )
    reserved, _ = _encode_until_reservation(num_references)

    if num_references:
        # Measured on an RTX 4090: four 1-megapixel references peak 5.44 GiB above the weights, and the allocator
        # reserves about a fifth more. Less than that and the driver spills the encode to system memory.
        assert reserved[0] >= 1.2 * 5.44 * 2**30
    else:
        assert reserved[0] < 2**28


def test_a_float32_encoder_reserves_twice_the_bfloat16_room(monkeypatch: pytest.MonkeyPatch) -> None:
    # The encoder runs in float32 where the device has no bf16 (CPU, older MPS); its activations are twice as wide.
    reserved = {}
    for dtype in (torch.bfloat16, torch.float32):
        monkeypatch.setattr(
            "invokeai.app.invocations.text_encoder.qwen_image_2_1_text_encoder.TorchDevice.choose_bfloat16_safe_dtype",
            lambda _device, dtype=dtype: dtype,
        )
        reserved[dtype] = _encode_until_reservation(4)[0][0]
    assert reserved[torch.float32] == pytest.approx(2 * reserved[torch.bfloat16], rel=1e-6)


class _VAE:
    """Records what it encodes and answers with bf16 latents, as the real VAE runs in bf16."""

    dtype = torch.bfloat16
    config = SimpleNamespace(latents_mean=[0.3] * LATENT_CHANNELS, latents_std=[1.7] * LATENT_CHANNELS)

    def __init__(self) -> None:
        self.pixels: torch.Tensor | None = None
        self.z: torch.Tensor | None = None

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.bfloat16)])

    def encode(self, pixels: torch.Tensor):
        self.pixels = pixels
        _, _, frames, height, width = pixels.shape
        generator = torch.Generator().manual_seed(0)
        self.z = torch.randn(1, LATENT_CHANNELS, frames, height // 16, width // 16, generator=generator).bfloat16()
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: self.z))


def test_a_reference_encodes_at_its_reading_size_with_its_alpha_normalized_in_bf16(monkeypatch) -> None:
    from invokeai.app.invocations.vae import qwen_image_2_1_image_to_latents as i2l_module

    monkeypatch.setattr(i2l_module, "patch_qwen_image_vae_tiling", lambda *_args: nullcontext())
    vae = _VAE()
    saved: dict[str, torch.Tensor] = {}

    @contextmanager
    def on_device(**_kwargs):
        yield ({}, vae)

    context = SimpleNamespace(
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGBA", (500, 300), (255, 0, 0, 64))),
        models=SimpleNamespace(
            load=lambda _identifier: SimpleNamespace(
                compute_device=torch.device("cpu"), model=vae, model_on_device=on_device
            )
        ),
        config=SimpleNamespace(get=lambda: SimpleNamespace(force_tiled_decode=False, auto_tiled_decode=False)),
        tensors=SimpleNamespace(save=lambda tensor: saved.update(latents=tensor) or "latents"),
    )
    vae_field = VAEField(
        vae=ModelIdentifierField(key="v", hash="h", name="v", base=BaseModelType.QwenImage21, type=ModelType.VAE)
    )
    output = QwenImage21ImageToLatentsInvocation.model_construct(
        image=ImageField(image_name="ref.png"), vae=vae_field, tiled=False, tile_size=0, reference=True
    ).invoke(context)

    # 500x300 reads at 1312x800; the alpha is the image's own (64/255), not the canvas encode's 1.
    assert (output.width, output.height) == (1312, 800)
    assert vae.pixels is not None and vae.pixels.shape == (1, 4, 1, 800, 1312)
    assert vae.pixels[0, 3].unique().tolist() == [torch.tensor(64 / 255 * 2 - 1).bfloat16().item()]
    # Normalized in bf16, as the pipeline normalizes it -- which differs from normalizing in fp32.
    mean, std = torch.tensor(0.3).bfloat16(), torch.tensor(1.7).bfloat16()
    expected = ((vae.z - mean) / std).float()[:, :, 0]
    assert torch.equal(saved["latents"], expected)
    assert not torch.equal(expected, ((vae.z.float() - 0.3) / 1.7)[:, :, 0])


_LORA_NAME = "Manga to Photo"


def _lora_context(base: BaseModelType, model_type: ModelType = ModelType.LoRA):
    configs = {"lora": SimpleNamespace(name=_LORA_NAME, base=base, type=model_type)}
    return SimpleNamespace(
        models=SimpleNamespace(exists=lambda key: key in configs, get_config=lambda key: configs[key])
    )


def _lora_field(weight: float = 0.8, key: str = "lora") -> LoRAField:
    return LoRAField(
        lora=ModelIdentifierField(
            key=key, hash="h", name=_LORA_NAME, base=BaseModelType.QwenImage21, type=ModelType.LoRA
        ),
        weight=weight,
    )


def _transformer_field() -> TransformerField:
    model = ModelIdentifierField(key="m", hash="h", name="m", base=BaseModelType.QwenImage21, type=ModelType.Main)
    return TransformerField(transformer=model, loras=[])


def _lora_loader(node_class: str, lora: LoRAField):
    if node_class == "single":
        return QwenImage21LoRALoaderInvocation.model_construct(
            lora=lora.lora, weight=lora.weight, transformer=_transformer_field()
        )
    return QwenImage21LoRACollectionLoader.model_construct(loras=[lora], transformer=_transformer_field())


def test_a_lora_collection_is_added_to_the_transformer_once() -> None:
    node = QwenImage21LoRACollectionLoader.model_construct(
        loras=[_lora_field(0.8), _lora_field(0.5)], transformer=_transformer_field()
    )
    output = node.invoke(_lora_context(BaseModelType.QwenImage21))
    assert output.transformer is not None
    assert [(lora.lora.key, lora.weight) for lora in output.transformer.loras] == [("lora", 0.8)]


@pytest.mark.parametrize("node_class", ["single", "collection"])
def test_a_qwen_image_lora_is_refused(node_class: str) -> None:
    # Its keys would match no layer, or the wrong ones, in Qwen-Image-2.1's transformer.
    with pytest.raises(ValueError, match="not Qwen-Image-2.1"):
        _lora_loader(node_class, _lora_field()).invoke(_lora_context(BaseModelType.QwenImage))


@pytest.mark.parametrize("node_class", ["single", "collection"])
def test_a_lora_that_is_not_installed_is_refused(node_class: str) -> None:
    with pytest.raises(ValueError) as refused:
        _lora_loader(node_class, _lora_field(key="gone")).invoke(_lora_context(BaseModelType.QwenImage21))
    assert "gone" in str(refused.value) and "Unknown" in str(refused.value)


@pytest.mark.parametrize("node_class", ["single", "collection"])
def test_a_model_that_is_not_a_lora_is_refused(node_class: str) -> None:
    # A Qwen-Image-2.1 model of another type, so the base alone would let it through.
    with pytest.raises(ValueError) as refused:
        _lora_loader(node_class, _lora_field()).invoke(_lora_context(BaseModelType.QwenImage21, ModelType.Main))
    message = str(refused.value)
    assert _LORA_NAME in message and ModelType.Main.value in message and "not a LoRA" in message


class _LinearTransformer(torch.nn.Module):
    """A transformer with real Linears and norms a LoRA can target; each forward reads to_q and the norms."""

    config = SimpleNamespace(causal_condition=True, num_attention_heads=2, attention_head_dim=4)

    def __init__(self) -> None:
        super().__init__()
        block = torch.nn.Module()
        block.attn = torch.nn.Module()
        block.attn.to_q = torch.nn.Linear(8, 8, bias=False)
        torch.nn.init.zeros_(block.attn.to_q.weight)
        block.attn.to_k = torch.nn.Linear(8, 8, bias=False)
        block.attn.norm_q = DiffusersRMSNorm(8, eps=1e-6)
        self.transformer_blocks = torch.nn.ModuleList([block])
        # Reads the timestep embedding, as 2.1's shared modulation does.
        self.modulation = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(8, 32, bias=False))
        # The text norm has no custom wrapper, so only a forced direct patch can reach it.
        self.txt_in = torch.nn.Module()
        self.txt_in.text_norm = QwenImage21ZeroCenterRMSNorm(8)
        self.seen: list[tuple[str | None, torch.Tensor]] = []
        self.norm_seen: list[torch.Tensor] = []
        self.text_norm_seen: list[torch.Tensor] = []

    def forward(self, *, hidden_states, encoder_hidden_states, kv_cache_mode, **_kwargs):
        to_q = self.transformer_blocks[0].attn.to_q
        self.seen.append((kv_cache_mode, to_q(torch.ones(1, 8)).detach().clone()))
        self.weight_was_patched = bool(to_q.weight.any())
        self.norm_seen.append(self.transformer_blocks[0].attn.norm_q.weight.detach().clone())
        self.text_norm_seen.append(self.txt_in.text_norm.weight.detach().clone())
        return (torch.zeros(1, encoder_hidden_states.shape[1] + hidden_states.shape[1], hidden_states.shape[2]),)


class _ReservingTransformerInfo(_TransformerInfo):
    """Records the working memory the transformer is loaded with."""

    def __init__(self, transformer) -> None:
        super().__init__(transformer, events=[])
        self.reserved: list[int] = []

    @contextmanager
    def model_on_device(self, *, working_mem_bytes: int, **_kwargs):
        self.reserved.append(working_mem_bytes)
        yield ({}, self.model)


_UP, _DOWN = torch.full((8, 2), 0.5), torch.full((2, 8), 0.25)


def _run_with_a_lora(
    model_format: ModelFormat, weight: float | None, monkeypatch: pytest.MonkeyPatch
) -> tuple[_LinearTransformer, int]:
    """Two steps on a `_LinearTransformer` as the model cache holds it, with a LoRA on its to_q and both norms at
    `weight` (None: no LoRA). Returns the transformer and the working memory it was loaded with."""
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )
    from invokeai.backend.patches.layer_patcher import LayerPatcher

    # As if the layer were on the GPU: on the CPU every LoRA runs as a sidecar, whatever the format.
    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _module: False))
    transformer = _LinearTransformer()
    # As the model cache holds it: GGUF's sidecar path wraps these layers.
    apply_custom_layers_to_model(transformer)
    patch = _toy_patch(
        {
            "transformer_blocks.0.attn.to_q": {"lora_A.weight": _DOWN, "lora_B.weight": _UP},
            "transformer_blocks.0.attn.norm_q": {"diff": torch.full((8,), 0.25)},
            "txt_in.text_norm": {"diff": torch.full((8,), -0.5)},
        }
    )
    lora_info = SimpleNamespace(model=patch, model_in_ram=nullcontext)
    transformer_info = _ReservingTransformerInfo(transformer)
    context = _context(_Transformer(), QwenImage21VariantType.Base)
    context.models = SimpleNamespace(
        load=lambda identifier: lora_info if identifier.key == "lora" else transformer_info,
        get_config=lambda _identifier: SimpleNamespace(variant=QwenImage21VariantType.Base, format=model_format),
    )
    node = _denoise(steps=2)
    if weight is not None:
        node.transformer.loras.append(_lora_field(weight))

    node._run_diffusion(context)
    return transformer, transformer_info.reserved[0]


@pytest.mark.parametrize("model_format", [ModelFormat.Diffusers, ModelFormat.GGUFQuantized], ids=["merged", "sidecar"])
def test_loras_reach_the_transformer_from_the_first_step_and_leave_it_unchanged(
    model_format: ModelFormat, monkeypatch: pytest.MonkeyPatch
) -> None:
    transformer, _ = _run_with_a_lora(model_format, 0.5, monkeypatch)

    # The zero base weight plus the LoRA at weight 0.5 (scale 1, as no alpha is given), on both steps -- the prefill
    # that fills the prefix cache included.
    expected = (_UP @ _DOWN * 0.5) @ torch.ones(8)
    assert [mode for mode, _ in transformer.seen] == ["extract", "cached"]
    for _, out in transformer.seen:
        torch.testing.assert_close(out[0], expected)
    # Merged into the weight for a plain model; beside it, the weight untouched, for a GGUF one.
    assert transformer.weight_was_patched is (model_format is ModelFormat.Diffusers)
    assert not transformer.transformer_blocks[0].attn.to_q.weight.any()
    # A norm diff is merged in both, as no sidecar patches a norm, and taken back out afterwards.
    for weight in transformer.norm_seen:
        torch.testing.assert_close(weight, torch.full((8,), 1.125))
    for weight in transformer.text_norm_seen:
        torch.testing.assert_close(weight, torch.full((8,), -0.25))
    assert torch.equal(transformer.transformer_blocks[0].attn.norm_q.weight, torch.ones(8))
    assert not transformer.txt_in.text_norm.weight.any()


def test_a_sidecar_lora_widens_the_room_the_transformer_is_loaded_with(monkeypatch: pytest.MonkeyPatch) -> None:
    _, without = _run_with_a_lora(ModelFormat.GGUFQuantized, None, monkeypatch)
    _, at_zero = _run_with_a_lora(ModelFormat.GGUFQuantized, 0.0, monkeypatch)
    _, applied = _run_with_a_lora(ModelFormat.GGUFQuantized, 0.5, monkeypatch)
    # A LoRA at weight 0 is never applied, so it holds nothing.
    assert at_zero == without
    assert applied > without


def _toy_patch(layers: dict[str, dict[str, torch.Tensor]]):
    """A LoRA patch on the toy transformers here, keyed and built as the Qwen-Image-2.1 conversion builds one: each
    module path a layer of its parameters. Built directly, as the conversion refuses every shape but the real model's.
    """
    from invokeai.backend.patches.layers.utils import any_lora_layer_from_state_dict
    from invokeai.backend.patches.lora_conversions.qwen_image_2_1_lora_constants import (
        QWEN_IMAGE_21_LORA_NORM_PREFIX,
        QWEN_IMAGE_21_LORA_TRANSFORMER_PREFIX,
        is_norm,
        split_key,
    )
    from invokeai.backend.patches.model_patch_raw import ModelPatchRaw

    patches = {}
    for module, values in layers.items():
        layer = {split_key(f"diffusion_model.{module}.{name}")[1]: value for name, value in values.items()}
        prefix = QWEN_IMAGE_21_LORA_NORM_PREFIX if is_norm(module) else QWEN_IMAGE_21_LORA_TRANSFORMER_PREFIX
        patches[prefix + module] = any_lora_layer_from_state_dict(layer)
    return ModelPatchRaw(layers=patches)


def _patch(module: str = "transformer_blocks.0.attn.to_q", **values: torch.Tensor):
    """A LoRA patch with the given values on one module; to_q and to_k are 8 x 8 in `_LinearTransformer`."""
    return _toy_patch({module: values})


def _low_rank(rank: int, module: str = "transformer_blocks.0.attn.to_q", out_features: int = 8):
    return _patch(module, **{"lora_A.weight": torch.zeros(rank, 8), "lora_B.weight": torch.zeros(out_features, rank)})


def _reserve(
    patch,
    transformer: torch.nn.Module,
    model_format: ModelFormat = ModelFormat.GGUFQuantized,
    seq_len: int = 100,
    dtype: torch.dtype = torch.float32,
    weight: float = 1.0,
) -> int:
    """What the denoise reserves for one LoRA, or for each of a list of them, on `transformer`."""
    patches = patch if isinstance(patch, list) else [patch]
    node = _denoise()
    node.transformer.loras.extend(_lora_field(weight, key=f"lora{i}") for i in range(len(patches)))
    context = SimpleNamespace(
        models=SimpleNamespace(load=lambda identifier: SimpleNamespace(model=patches[int(identifier.key[4:])]))
    )
    return node._lora_working_memory(context, transformer, model_format, seq_len, dtype)


def test_a_sidecar_lora_reserves_its_tensors_and_an_update_per_token() -> None:
    transformer = _LinearTransformer()
    for dtype in (torch.float32, torch.bfloat16):
        # Beside the weights, the LoRA's 64 elements (8 x 4 twice), at the compute dtype's width: they are stored in
        # float32, and the patcher casts a sidecar to the compute dtype.
        assert _reserve(_low_rank(4), transformer, seq_len=0, dtype=dtype) == 64 * dtype.itemsize
        # And each forward adds, per token, a row of to_q's 8 outputs and one of the LoRA's 4 ranks.
        longer = _reserve(_low_rank(4), transformer, seq_len=300, dtype=dtype)
        assert longer - _reserve(_low_rank(4), transformer, seq_len=100, dtype=dtype) == 200 * (8 + 4) * dtype.itemsize
    # Not applied at weight 0; and a norm diff is merged on every format.
    assert _reserve(_low_rank(4), transformer, weight=0.0) == 0
    assert _reserve(_patch("transformer_blocks.0.attn.norm_q", diff=torch.zeros(8)), transformer) == 0


def test_a_linear_that_reads_the_timestep_embedding_adds_two_rows_however_long_the_sequence() -> None:
    transformer = _LinearTransformer()
    modulation = _low_rank(4, "modulation.1", out_features=32)
    assert _reserve(modulation, transformer, seq_len=300) == _reserve(modulation, transformer, seq_len=100)
    # Its 160 elements (4 x 8 and 32 x 4), and two rows of its 32 outputs and 4 ranks: the embedding of the sampled
    # timestep and, under `causal_condition`, of t = 0.
    assert _reserve(modulation, transformer) == (160 + 2 * (32 + 4)) * 4


def test_sidecars_hold_every_modules_tensors_but_one_modules_update_at_a_time() -> None:
    transformer = _LinearTransformer()
    to_q, to_k = _low_rank(4), _low_rank(4, "transformer_blocks.0.attn.to_k")
    # to_k's 64 elements join to_q's; its update, as large as to_q's, comes only after to_q's is gone.
    assert _reserve([to_q, to_k], transformer) - _reserve(to_q, transformer) == 64 * 4


def test_a_merged_format_reserves_one_modules_sidecar_for_partial_loading() -> None:
    # The patcher wraps a layer partial loading leaves on the CPU whatever the format; that sidecar copies its tensors
    # to the device for each forward, one module after another.
    transformer = _LinearTransformer()
    to_q, to_k = _low_rank(4), _low_rank(4, "transformer_blocks.0.attn.to_k")
    merged = _reserve([to_q, to_k], transformer, ModelFormat.Diffusers)
    assert 0 < merged < _reserve([to_q, to_k], transformer, ModelFormat.GGUFQuantized)
    assert merged == _reserve(to_q, transformer, ModelFormat.Diffusers)


def test_an_fp8_transformer_reserves_every_sidecars_tensors() -> None:
    # fp8 weights cannot take an update in place, so the patcher wraps every layer on them, as on a GGUF.
    transformer = _LinearTransformer()
    loras = [_low_rank(4), _low_rank(4, "transformer_blocks.0.attn.to_k")]
    plain = _reserve(loras, transformer, ModelFormat.Checkpoint)
    for to in (transformer.transformer_blocks[0].attn.to_q, transformer.transformer_blocks[0].attn.to_k):
        to.weight = torch.nn.Parameter(to.weight.to(torch.float8_e4m3fn), requires_grad=False)
    fp8 = _reserve(loras, transformer, ModelFormat.Checkpoint)
    assert fp8 > plain
    assert fp8 == _reserve(loras, transformer, ModelFormat.GGUFQuantized)


class _PeakAllocation(TorchDispatchMode):
    """The most bytes that tensors made while `counting` is on -- and views of them -- hold at once."""

    def __init__(self) -> None:
        super().__init__()
        self.counting = True
        self.peak = 0
        self._made: set[int] = set()
        self._tensors: weakref.WeakValueDictionary[int, torch.Tensor] = weakref.WeakValueDictionary()
        self._ids = itertools.count()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        inputs = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        out = func(*args, **(kwargs or {}))
        if self.counting:
            for tensor in (t for t in tree_leaves(out) if isinstance(t, torch.Tensor)):
                storage = tensor.untyped_storage().data_ptr()
                if storage not in inputs:
                    self._made.add(storage)
                # A view keeps its storage alive after the tensor it was taken from is gone.
                if storage in self._made:
                    self._tensors[next(self._ids)] = tensor
            live = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in self._tensors.values()}
            self.peak = max(self.peak, sum(live.values()))
        return out


_W = 64  # A Linear wide enough that only weight-sized tensors count against half a copy of its weight.
# Weight copies priced above what a CPU forward allocates: the CUDA column norm of LyCORIS's DoRA, priced for both
# orientations (see `_SIDECAR_WEIGHT_COPIES`).
_CUDA_ONLY_COPIES = {"peft-dora": 1, "lycoris-dora": 1}


def _sidecar_kind(kind: str):
    r = 2
    values = {
        "low-rank": {"lora_A.weight": torch.randn(r, _W), "lora_B.weight": torch.randn(_W, r)},
        "full": {"diff": torch.randn(_W, _W)},
        "lokr": {
            "lokr_w1": torch.randn(4, 4),
            "lokr_w2_a": torch.randn(_W // 4, r),
            "lokr_w2_b": torch.randn(r, _W // 4),
        },
        "loha": {
            f"hada_w{i}_{s}": torch.randn(_W, r) if s == "a" else torch.randn(r, _W) for i in (1, 2) for s in "ab"
        },
        "peft-dora": {
            "lora_A.weight": torch.randn(r, _W),
            "lora_B.weight": torch.randn(_W, r),
            "lora_magnitude_vector.weight": torch.rand(_W) + 1,
        },
        "lycoris-dora": {
            "lora_A.weight": torch.randn(r, _W),
            "lora_B.weight": torch.randn(_W, r),
            "dora_scale": torch.rand(1, _W) + 1,
        },
    }[kind]
    return _patch(**values)


@pytest.mark.parametrize(
    "kinds",
    [
        ["low-rank"],
        ["full"],
        ["lokr"],
        ["loha"],
        ["peft-dora"],
        ["lycoris-dora"],
        ["lokr", "lokr"],
        ["low-rank", "lokr"],
        ["full", "full", "full"],
        ["lokr", "lokr", "lokr"],
        ["full", "lokr", "loha"],
    ],
    ids=lambda kinds: "+".join(kinds),
)
def test_a_sidecar_reserves_what_its_forward_allocates(kinds: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    """Measured: what a sidecar forward on an fp8 weight allocates for its LoRAs -- the layer's own forward aside,
    which the activation estimate covers -- is what the denoise reserves for them, within half a weight copy."""
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )
    from invokeai.backend.patches.layer_patcher import LayerPatcher
    from invokeai.backend.patches.lora_conversions.qwen_image_2_1_lora_conversion_utils import (
        QWEN_IMAGE_21_LORA_TRANSFORMER_PREFIX,
    )

    torch.manual_seed(0)
    transformer = torch.nn.Module()
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.to_q = torch.nn.Linear(_W, _W, bias=False)
    block.attn.to_q.weight = torch.nn.Parameter(torch.randn(_W, _W).to(torch.float8_e4m3fn), requires_grad=False)
    transformer.transformer_blocks = torch.nn.ModuleList([block])
    apply_custom_layers_to_model(transformer)
    to_q = transformer.transformer_blocks[0].attn.to_q
    patches = [_sidecar_kind(kind) for kind in kinds]
    seq_len = 2

    mode = _PeakAllocation()
    own_forward = to_q._autocast_forward

    def uncounted_forward(x: torch.Tensor) -> torch.Tensor:
        mode.counting = False
        try:
            return own_forward(x)
        finally:
            mode.counting = True

    monkeypatch.setattr(to_q, "_autocast_forward", uncounted_forward)
    x = torch.randn(1, seq_len, _W)
    with (
        torch.no_grad(),
        LayerPatcher.apply_smart_model_patches(
            model=transformer,
            patches=[(patch, 1.0) for patch in patches],
            prefix=QWEN_IMAGE_21_LORA_TRANSFORMER_PREFIX,
            dtype=torch.float32,
        ),
    ):
        with mode:
            to_q(x)

    reserved = _reserve(patches, transformer, ModelFormat.Checkpoint, seq_len=seq_len) - sum(
        patch.calc_size() for patch in patches
    )
    weight_copy = _W * _W * torch.float32.itemsize
    beyond_cpu = max(_CUDA_ONLY_COPIES.get(kind, 0) for kind in kinds) * weight_copy
    assert abs(reserved - beyond_cpu - mode.peak) < weight_copy / 2, (reserved / weight_copy, mode.peak / weight_copy)


@pytest.mark.parametrize("kind", ["peft-dora", "lycoris-dora"])
@torch.no_grad()
def test_bfloat16_sidecar_reserves_promoted_dora_workspace(kind: str) -> None:
    # The base cast lives alongside the FP32 DoRA calculation. Measure that calculation with
    # actual BF16 factors and base, and include the already-materialized BF16 base in the bound.
    transformer = torch.nn.Module()
    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.attn.to_q = torch.nn.Linear(_W, _W, bias=False, dtype=torch.bfloat16)
    transformer.transformer_blocks = torch.nn.ModuleList([block])
    patch = _sidecar_kind(kind)
    patch.to(dtype=torch.bfloat16)
    layer = next(iter(patch.layers.values()))
    base = block.attn.to_q.weight
    mode = _PeakAllocation()
    with mode:
        layer.get_parameters({"weight": base}, 1.0)

    reserved = _reserve(patch, transformer, seq_len=2, dtype=torch.bfloat16)
    assert reserved >= patch.calc_size() + base.nbytes + mode.peak


def test_a_dora_lora_runs_on_an_int8_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast.torch_module_autocast import (
        apply_custom_layers_to_model,
    )
    from invokeai.backend.patches.layer_patcher import LayerPatcher
    from invokeai.backend.quantization.int8_convrot import Int8ConvrotLinear

    monkeypatch.setattr(LayerPatcher, "_is_any_part_of_layer_on_cpu", staticmethod(lambda _module: False))
    transformer = _LinearTransformer()
    transformer.transformer_blocks[0].attn.to_q = Int8ConvrotLinear(
        torch.ones(8, 8, dtype=torch.int8), torch.full((8, 1), 0.125), convrot=False
    )
    apply_custom_layers_to_model(transformer)
    magnitude = torch.arange(1, 9, dtype=torch.float32) / 4
    dora = _patch(
        "transformer_blocks.0.attn.to_q",
        **{"lora_A.weight": _DOWN, "lora_B.weight": _UP, "lora_magnitude_vector.weight": magnitude},
    )
    transformer_info = _ReservingTransformerInfo(transformer)
    context = _context(_Transformer(), QwenImage21VariantType.Base)
    loaded = {"lora": SimpleNamespace(model=dora, model_in_ram=nullcontext)}
    context.models = SimpleNamespace(
        load=lambda identifier: loaded.get(identifier.key, transformer_info),
        get_config=lambda _identifier: SimpleNamespace(
            variant=QwenImage21VariantType.Base, format=ModelFormat.Checkpoint
        ),
    )
    node = _denoise(steps=1)
    node.transformer.loras.append(_lora_field(1.0))

    node._run_diffusion(context)

    # DoRA of the dequantized weight (0.125 everywhere): the updated rows, rescaled to the magnitude.
    updated = torch.full((8, 8), 0.125) + _UP @ _DOWN
    expected = (magnitude[:, None] * updated / updated.norm(dim=1, keepdim=True)) @ torch.ones(8)
    torch.testing.assert_close(transformer.seen[0][1][0], expected)
    assert len(transformer_info.reserved) == 1


def test_a_lora_already_on_the_transformer_is_not_applied_again() -> None:
    applied = _transformer_field()
    applied.loras.append(_lora_field(0.3))
    output = QwenImage21LoRACollectionLoader.model_construct(loras=[_lora_field(0.8)], transformer=applied).invoke(
        _lora_context(BaseModelType.QwenImage21)
    )
    assert output.transformer is not None
    assert [(lora.lora.key, lora.weight) for lora in output.transformer.loras] == [("lora", 0.3)]

    single = QwenImage21LoRALoaderInvocation.model_construct(lora=_lora_field().lora, weight=1.0, transformer=applied)
    with pytest.raises(ValueError, match="already applied"):
        single.invoke(_lora_context(BaseModelType.QwenImage21))


@pytest.mark.parametrize(
    ("base", "hinted"),
    [(BaseModelType.StableDiffusionXL, False), (BaseModelType.QwenImage, True)],
    ids=["sdxl", "qwen"],
)
def test_another_familys_lora_is_named_with_the_qwen_image_hint_only_for_qwen_image(
    base: BaseModelType, hinted: bool
) -> None:
    with pytest.raises(ValueError) as refused:
        _lora_loader("single", _lora_field()).invoke(_lora_context(base))
    message = str(refused.value)
    assert f"for {base.value} models" in message
    assert ("Qwen Image LoRAs" in message) is hinted


@pytest.fixture
def vae_beside_another_program(vae_on, windows_nvidia_card, monkeypatch: pytest.MonkeyPatch):
    """`vae_beside_another_program(*free_gib)` is a VAE's loaded handle, whose limit the model cache answers, on a 24 GiB
    NVIDIA card under Windows with another program next to us. NVML reads those GiB free one after the other, and the
    last from then on (None: it fails). Prices a CUDA device as cuDNN with the native allocator."""
    from invokeai.backend.qwen_image_2_1 import vae
    from invokeai.backend.working_memory import spec
    from invokeai.backend.working_memory.platform import Platform

    real = spec.platform_for
    for module in (spec, vae):
        monkeypatch.setattr(
            module, "platform_for", lambda d: Platform("cudnn", "native", "windows") if d.type == "cuda" else real(d)
        )

    # The card is faked, so the nodes' moves of tensors onto it stay on the CPU.
    real_to = torch.Tensor.to

    def to(self, *args, **kwargs):
        args = [torch.device("cpu") if arg == torch.device("cuda") else arg for arg in args]
        if kwargs.get("device") == torch.device("cuda"):
            kwargs["device"] = torch.device("cpu")
        return real_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)

    def load(*free_gib: float | None):
        readings = itertools.chain(free_gib[:-1], itertools.repeat(free_gib[-1]))

        def free_memory(_device: torch.device) -> int | None:
            free = next(readings)
            return None if free is None else int(free * GIB)

        monkeypatch.setattr(devices.nvml, "free_memory", free_memory)
        return vae_on("cuda")

    return load


class _GeometryRecordingVAE(_DecodingVAE):
    """A bf16 VAE that remembers the tile edge it decoded or encoded with (None: one pass)."""

    ran_tile: int | None = -1

    def enable_tiling(self, **geometry) -> None:
        self.use_tiling = True
        self.tile_sample_min_height = geometry["tile_sample_min_height"]

    def decode(self, z: torch.Tensor, return_dict: bool = False):
        self.ran_tile = self.tile_sample_min_height if self.use_tiling else None
        return super().decode(z, return_dict)

    def encode(self, pixels: torch.Tensor):
        self.ran_tile = self.tile_sample_min_height if self.use_tiling else None
        latents = torch.zeros(1, LATENT_CHANNELS, 1, pixels.shape[-2] // 16, pixels.shape[-1] // 16)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latents))


def _cuda_vae_context(handle, vae, reservations: list, **extra) -> SimpleNamespace:
    @contextmanager
    def on_device(**kwargs):
        reservations.append(kwargs)
        yield None, vae

    info = SimpleNamespace(
        compute_device=torch.device("cuda"),
        model=vae,
        model_on_device=on_device,
        untiled_pass_limit_bytes=handle.untiled_pass_limit_bytes,
        pass_limit_after_lock_bytes=handle.pass_limit_after_lock_bytes,
    )
    return SimpleNamespace(
        models=SimpleNamespace(load=lambda _identifier: info),
        config=SimpleNamespace(get=lambda: SimpleNamespace(force_tiled_decode=False, auto_tiled_decode=True)),
        util=SimpleNamespace(signal_progress=lambda _message: None),
        **extra,
    )


def _assert_ran_the_largest_default_tile_that_fits(
    operation, side: int, limit_gib: float, tile: int, vae: _GeometryRecordingVAE, reservations: list
) -> None:
    """The bf16 frame ran in `tile`, on the reservation of these tiles, and no larger default tile fits the limit."""
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    in_tiles = {
        size: estimate_working_memory(operation, side, side, size, 2, torch.device("cuda")) for size in (1024, 768, 512)
    }
    assert vae.ran_tile == tile
    assert reservations == [{"working_memory": in_tiles[tile]}]
    assert tile == max(size for size, needed in in_tiles.items() if needed.reservation_bytes <= limit_gib * GIB)


@pytest.mark.parametrize(
    ("side", "free_gib", "tiled", "saved", "tile"),
    [
        # As one pass it reserves 8.80 GiB, and one 1024px tile would be that pass.
        (1024, (7.0,), False, 0, 768),
        # Without a reading the limit is 90% of the card. That holds the pass, and the 9.09 GiB of a saved 1024.
        (1024, (7.0, None), False, 0, 768),
        (1536, (7.0, None), False, 1024, 768),
        # 768px tiles need 5.72 GiB here, where a 1536px frame needs 5.51 GiB in them.
        (4096, (5.75,), False, 0, 768),
        (4096, (5.6,), False, 0, 512),
        (4096, (5.6,), True, 0, 512),
    ],
    ids=[
        "small-frame",
        "nvml-fails-after-one-reading",
        "nvml-fails-and-a-saved-tile-size",
        "large-frame",
        "large-frame-with-less-room",
        "large-frame-in-requested-tiles",
    ],
)
def test_a_decode_beside_another_program_runs_the_largest_tile_that_fits(
    vae_beside_another_program, side: int, free_gib: tuple, tiled: bool, saved: int, tile: int
) -> None:
    from invokeai.app.invocations.vae.qwen_image_2_1_latents_to_image import QwenImage21LatentsToImageInvocation

    vae = _GeometryRecordingVAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _cuda_vae_context(
        vae_beside_another_program(*free_gib),
        vae,
        reservations,
        tensors=SimpleNamespace(load=lambda _name: torch.zeros(1, LATENT_CHANNELS, side // 16, side // 16)),
        images=SimpleNamespace(save=lambda image: SimpleNamespace(image_name="out.png", width=64, height=64)),
    )
    QwenImage21LatentsToImageInvocation.model_construct(
        latents=LatentsField(latents_name="latents"), vae=SimpleNamespace(vae=None), tiled=tiled, tile_size=saved
    ).invoke(context)

    _assert_ran_the_largest_default_tile_that_fits("decode", side, free_gib[0], tile, vae, reservations)


def test_a_decode_the_lock_left_less_room_for_than_it_needs_runs_in_smaller_tiles(vae_beside_another_program) -> None:
    """NVML reads 9 GiB free when the tiling check counts the room, so the 1024px frame is decoded in one pass and the
    lock reserves it. After the lock the driver has 7 GiB: the pass would page, and 768px tiles run instead."""
    from invokeai.app.invocations.vae.qwen_image_2_1_latents_to_image import QwenImage21LatentsToImageInvocation
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    vae = _GeometryRecordingVAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _cuda_vae_context(
        vae_beside_another_program(9.0, 7.0),
        vae,
        reservations,
        tensors=SimpleNamespace(load=lambda _name: torch.zeros(1, LATENT_CHANNELS, 64, 64)),
        images=SimpleNamespace(save=lambda image: SimpleNamespace(image_name="out.png", width=64, height=64)),
    )
    QwenImage21LatentsToImageInvocation.model_construct(
        latents=LatentsField(latents_name="latents"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    ).invoke(context)

    one_pass = estimate_working_memory("decode", 1024, 1024, None, 2, torch.device("cuda"))
    assert vae.ran_tile == 768
    assert reservations == [{"working_memory": one_pass}]


def test_a_one_pass_decode_that_still_fits_what_the_lock_left_stays_one_pass(vae_beside_another_program) -> None:
    """The 1024px decode peaks at 8.38 GiB and reserves 8.80. NVML reads 9.0 GiB before the lock and 8.5 after it: the
    pass fits by the peak it was kept by, so it runs whole. By its reservation it would not fit, and would run in
    tiles."""
    from invokeai.app.invocations.vae.qwen_image_2_1_latents_to_image import QwenImage21LatentsToImageInvocation
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    vae = _GeometryRecordingVAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _cuda_vae_context(
        vae_beside_another_program(9.0, 8.5),
        vae,
        reservations,
        tensors=SimpleNamespace(load=lambda _name: torch.zeros(1, LATENT_CHANNELS, 64, 64)),
        images=SimpleNamespace(save=lambda image: SimpleNamespace(image_name="out.png", width=64, height=64)),
    )
    QwenImage21LatentsToImageInvocation.model_construct(
        latents=LatentsField(latents_name="latents"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    ).invoke(context)

    one_pass = estimate_working_memory("decode", 1024, 1024, None, 2, torch.device("cuda"))
    assert one_pass.reservation_bytes > 8.5 * GIB
    assert vae.ran_tile is None
    assert reservations == [{"working_memory": one_pass}]


def test_an_encode_the_lock_left_less_room_for_than_it_needs_runs_in_smaller_tiles(vae_beside_another_program) -> None:
    """The decode test's case for the encode node: NVML reads 9 GiB free when the tiling check counts the room, so the
    1024px frame is encoded in one pass and the lock reserves it. After the lock the driver has 7 GiB, and 768px tiles
    run instead."""
    from invokeai.backend.qwen_image_2_1.vae import estimate_working_memory

    vae = _GeometryRecordingVAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _cuda_vae_context(
        vae_beside_another_program(9.0, 7.0),
        vae,
        reservations,
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (1024, 1024))),
        tensors=SimpleNamespace(save=lambda tensor: "latents"),
    )
    QwenImage21ImageToLatentsInvocation.model_construct(
        image=ImageField(image_name="in.png"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    ).invoke(context)

    one_pass = estimate_working_memory("encode", 1024, 1024, None, 2, torch.device("cuda"))
    assert vae.ran_tile == 768
    assert reservations == [{"working_memory": one_pass}]


@pytest.mark.parametrize(
    ("side", "free_gib", "tile"),
    [
        # As one pass it reserves 8.41 GiB.
        (1024, (7.0,), 768),
        (1024, (7.0, None), 768),
        # 768px tiles need 5.50 GiB here, where a 1536px frame needs 5.29 GiB in them.
        (4096, (5.4,), 512),
    ],
    ids=["small-frame", "nvml-fails-after-one-reading", "large-frame"],
)
def test_an_encode_beside_another_program_runs_the_largest_tile_that_fits(
    vae_beside_another_program, side: int, free_gib: tuple, tile: int
) -> None:
    vae = _GeometryRecordingVAE([0.0] * LATENT_CHANNELS, [1.0] * LATENT_CHANNELS)
    reservations: list = []
    context = _cuda_vae_context(
        vae_beside_another_program(*free_gib),
        vae,
        reservations,
        images=SimpleNamespace(get_pil=lambda _name: Image.new("RGB", (side, side))),
        tensors=SimpleNamespace(save=lambda tensor: "latents"),
    )
    QwenImage21ImageToLatentsInvocation.model_construct(
        image=ImageField(image_name="in.png"), vae=SimpleNamespace(vae=None), tiled=False, tile_size=0
    ).invoke(context)

    _assert_ran_the_largest_default_tile_that_fits("encode", side, free_gib[0], tile, vae, reservations)

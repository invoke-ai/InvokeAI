"""Tests for the Wan GGUF and Diffusers loaders and the native -> diffusers key conversion."""

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import gguf
import pytest
import torch

from invokeai.backend.model_manager.configs.base import Diffusers_Config_Base
from invokeai.backend.model_manager.load.model_loaders.wan import (
    WanDiffusersModel,
    WanGGUFCheckpointModel,
    _convert_wan_native_to_diffusers,
)
from invokeai.backend.model_manager.taxonomy import ModelRepoVariant, SubModelType, WanVariantType
from invokeai.backend.quantization.gguf.ggml_tensor import GGMLTensor
from invokeai.backend.util.devices import TorchDevice
from tests.fixtures.loader_seams import admission_cache
from tests.fixtures.safetensors_files import needs_mapping_that_shows_file_writes, overwrite_payloads


def test_converts_text_and_time_embedders():
    sd = {
        "text_embedding.0.weight": "a",
        "text_embedding.0.bias": "b",
        "text_embedding.2.weight": "c",
        "time_embedding.0.weight": "d",
        "time_embedding.2.weight": "e",
        "time_projection.1.weight": "f",
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert "condition_embedder.text_embedder.linear_1.weight" in out
    assert "condition_embedder.text_embedder.linear_1.bias" in out
    assert "condition_embedder.text_embedder.linear_2.weight" in out
    assert "condition_embedder.time_embedder.linear_1.weight" in out
    assert "condition_embedder.time_embedder.linear_2.weight" in out
    assert "condition_embedder.time_proj.weight" in out


def test_converts_attention_blocks():
    sd = {
        "blocks.0.self_attn.q.weight": 1,
        "blocks.0.self_attn.k.weight": 2,
        "blocks.0.self_attn.v.weight": 3,
        "blocks.0.self_attn.o.weight": 4,
        "blocks.0.self_attn.norm_q.weight": 5,
        "blocks.0.self_attn.norm_k.weight": 6,
        "blocks.0.cross_attn.q.weight": 7,
        "blocks.0.cross_attn.k.weight": 8,
        "blocks.0.cross_attn.v.weight": 9,
        "blocks.0.cross_attn.o.weight": 10,
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert "blocks.0.attn1.to_q.weight" in out
    assert "blocks.0.attn1.to_k.weight" in out
    assert "blocks.0.attn1.to_v.weight" in out
    assert "blocks.0.attn1.to_out.0.weight" in out
    assert "blocks.0.attn1.norm_q.weight" in out
    assert "blocks.0.attn1.norm_k.weight" in out
    assert "blocks.0.attn2.to_q.weight" in out
    assert "blocks.0.attn2.to_out.0.weight" in out


def test_converts_ffn_and_modulation():
    sd = {
        "blocks.0.ffn.0.weight": 1,
        "blocks.0.ffn.0.bias": 2,
        "blocks.0.ffn.2.weight": 3,
        "blocks.0.modulation": 4,
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert "blocks.0.ffn.net.0.proj.weight" in out
    assert "blocks.0.ffn.net.0.proj.bias" in out
    assert "blocks.0.ffn.net.2.weight" in out
    assert "blocks.0.scale_shift_table" in out


def test_swaps_norm2_and_norm3():
    """Native norm3 has params (cross-attn norm in diffusers norm2 slot)
    while native norm2 is the elementwise-affine-False norm. The swap
    via placeholder must not collide."""
    sd = {
        "blocks.0.norm2.weight": "native_norm2",
        "blocks.0.norm3.weight": "native_norm3",
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert out["blocks.0.norm3.weight"] == "native_norm2"
    assert out["blocks.0.norm2.weight"] == "native_norm3"


def test_converts_head_keys():
    sd = {
        "head.head.weight": 1,
        "head.head.bias": 2,
        "head.modulation": 3,
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert "proj_out.weight" in out
    assert "proj_out.bias" in out
    assert "scale_shift_table" in out


def test_diffusers_keys_pass_through_unchanged():
    """If a state dict is already in diffusers form, the substring rules
    must be no-ops — none of the native fingerprints are present."""
    sd = {
        "patch_embedding.weight": 1,
        "condition_embedder.text_embedder.linear_1.weight": 2,
        "blocks.0.attn1.to_q.weight": 3,
        "blocks.0.ffn.net.0.proj.weight": 4,
        "scale_shift_table": 5,
        "proj_out.weight": 6,
    }
    out = _convert_wan_native_to_diffusers(sd)
    assert set(out.keys()) == set(sd.keys())
    assert all(out[k] == sd[k] for k in sd)


def test_does_not_mutate_input():
    sd = {"text_embedding.0.weight": 1}
    snapshot = dict(sd)
    _convert_wan_native_to_diffusers(sd)
    assert sd == snapshot


def test_non_string_keys_pass_through():
    sd = {0: "ignored", "text_embedding.0.weight": "renamed"}
    out = _convert_wan_native_to_diffusers(sd)
    assert out[0] == "ignored"
    assert "condition_embedder.text_embedder.linear_1.weight" in out


def _run_gguf_loader(extra_keys: list[str], native_layout: bool = False) -> dict:
    """Drive WanGGUFCheckpointModel over a state dict carrying `extra_keys`.

    The extras go into the *state dict*, not into a mocked `unexpected_keys`, so the
    loader's own classification runs. Returns the dict actually handed to
    `load_state_dict`, which is what proves a key was dropped rather than merely
    tolerated.

    With `native_layout`, the base keys use the upstream ComfyUI/QuantStack naming so
    `_convert_wan_native_to_diffusers` runs first — a different path to the same gate,
    and the one where an unmapped key is possible at all.
    """
    if native_layout:
        state_dict = {
            "patch_embedding.weight": torch.zeros(128, 16, 1, 2, 2),
            "text_embedding.0.weight": torch.zeros(128, 4096),
            "blocks.0.ffn.0.weight": torch.zeros(256, 128),
            "head.head.weight": torch.zeros(64, 128),
        }
    else:
        state_dict = {
            "patch_embedding.weight": torch.zeros(128, 16, 1, 2, 2),
            "blocks.0.ffn.net.0.proj.weight": torch.zeros(256, 128),
            "proj_out.weight": torch.zeros(64, 128),
        }
    for key in extra_keys:
        state_dict[key] = torch.zeros(4, 4)
    model = MagicMock()
    # Report as unexpected whatever the loader still hands over that isn't a real param.
    # Named post-conversion, since that is what reaches `load_state_dict`.
    real_params = {
        "patch_embedding.weight",
        "condition_embedder.text_embedder.linear_1.weight",
        "blocks.0.ffn.net.0.proj.weight",
        "proj_out.weight",
    }
    model.load_state_dict.side_effect = lambda sd, **_: SimpleNamespace(
        missing_keys=[], unexpected_keys=[k for k in sd if k not in real_params]
    )
    config = SimpleNamespace(path="/models/wan.gguf", variant=WanVariantType.T2V_A14B)
    loader = object.__new__(WanGGUFCheckpointModel)
    loader._ram_cache = MagicMock()

    with (
        patch("invokeai.backend.model_manager.load.model_loaders.wan.gguf_sd_loader", return_value=state_dict),
        patch("invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_torch_device"),
        patch(
            "invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_bfloat16_safe_dtype",
            return_value=torch.bfloat16,
        ),
        patch("accelerate.init_empty_weights", return_value=nullcontext()),
        patch("diffusers.WanTransformer3DModel", return_value=model),
    ):
        loader._load_from_singlefile(config)

    return model.load_state_dict.call_args.args[0]


def _tiny_wan_state_dict() -> dict[str, torch.Tensor]:
    """Random weights of a one-block, one-head Wan transformer the config inference can size."""
    from diffusers import WanTransformer3DModel

    torch.manual_seed(0)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2),
        in_channels=16,
        out_channels=16,
        num_layers=1,
        attention_head_dim=128,
        num_attention_heads=1,
        ffn_dim=256,
        text_dim=64,
    )
    return {key: torch.randn_like(value) * 0.1 for key, value in model.state_dict().items()}


def _q8_0(weight: torch.Tensor) -> GGMLTensor:
    packed = gguf.quants.quantize(weight.numpy(), gguf.GGMLQuantizationType.Q8_0)
    return GGMLTensor(
        torch.from_numpy(packed),
        ggml_quantization_type=gguf.GGMLQuantizationType.Q8_0,
        tensor_shape=weight.shape,
        compute_dtype=torch.float32,
    )


def test_gguf_loader_unpacks_bf16_and_quantized_condition_embedder_weights() -> None:
    """A release storing the embedders as BF16 (or Q8_0) loaded them packed, and their uint8 storage dtype leaked out.

    diffusers' `WanTimeTextImageEmbedding` reads the time embedder's dtype off its first weight and casts the
    timestep to it, so a packed weight turned the timestep into uint8 and the linear failed with "mat1 and mat2
    must have the same dtype, but got Byte and ...". The block Linears must stay packed.
    """
    reference = _tiny_wan_state_dict()
    time_1 = "condition_embedder.time_embedder.linear_1.weight"
    time_2 = "condition_embedder.time_embedder.linear_2.weight"
    text_1 = "condition_embedder.text_embedder.linear_1.weight"
    block_q = "blocks.0.attn1.to_q.weight"

    sd: dict[str, torch.Tensor] = dict(reference)
    bf16_values = {key: reference[key].to(torch.bfloat16) for key in (time_1, text_1)}
    for key, values in bf16_values.items():
        sd[key] = GGMLTensor(
            values.contiguous().view(torch.uint8).reshape(values.shape[0], -1),
            ggml_quantization_type=gguf.GGMLQuantizationType.BF16,
            tensor_shape=values.shape,
            compute_dtype=torch.float32,
        )
    sd[time_2] = _q8_0(reference[time_2])
    sd[block_q] = _q8_0(reference[block_q])
    # QuantStack-style files store the Conv3d patch embedding, the modulation table and the norms unquantized (F16/F32).
    # conv3d is not in GGMLTensor's dispatch table, so an F16 bias reaching it crashed against the latents' dtype.
    unquantized = {
        key: GGMLTensor(
            value.to(storage),
            ggml_quantization_type=qtype,
            tensor_shape=value.shape,
            compute_dtype=torch.float32,
        )
        for key, value in reference.items()
        for storage, qtype in [
            (torch.float16, gguf.GGMLQuantizationType.F16)
            if key.startswith("patch_embedding.") or key == "scale_shift_table"
            else (torch.float32, gguf.GGMLQuantizationType.F32)
        ]
        if key.startswith("patch_embedding.") or key == "scale_shift_table" or ".norm" in key
    }
    assert "patch_embedding.bias" in unquantized and any(".norm" in key for key in unquantized)
    sd.update(unquantized)

    config = SimpleNamespace(path="/models/wan.gguf", variant=WanVariantType.T2V_A14B)
    loader = object.__new__(WanGGUFCheckpointModel)
    loader._ram_cache = MagicMock()
    with (
        patch("invokeai.backend.model_manager.load.model_loaders.wan.gguf_sd_loader", return_value=sd),
        patch("invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_torch_device"),
        patch(
            "invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_bfloat16_safe_dtype",
            return_value=torch.float32,
        ),
    ):
        model = loader._load_from_singlefile(config)

    params = dict(model.named_parameters())
    for key in (time_1, time_2, text_1):
        assert not isinstance(params[key], GGMLTensor), key
        assert params[key].dtype == torch.float32, key
    assert torch.equal(params[time_1].detach(), bf16_values[time_1].float())
    assert torch.equal(params[text_1].detach(), bf16_values[text_1].float())
    q8_expected = torch.from_numpy(
        gguf.quants.dequantize(
            gguf.quants.quantize(reference[time_2].numpy(), gguf.GGMLQuantizationType.Q8_0),
            gguf.GGMLQuantizationType.Q8_0,
        )
    )
    torch.testing.assert_close(params[time_2].detach(), q8_expected, rtol=0, atol=5e-4)
    assert isinstance(params[block_q], GGMLTensor)

    temb, timestep_proj, encoder_hidden_states, _ = model.condition_embedder(
        torch.tensor([500.0]), torch.randn(1, 3, 64)
    )
    assert torch.isfinite(temb).all() and torch.isfinite(timestep_proj).all()
    assert encoder_hidden_states.dtype == torch.float32

    for key in unquantized:
        assert not isinstance(params[key], GGMLTensor), key
        assert params[key].dtype == torch.float32, key
    output = model(torch.randn(1, 16, 1, 4, 4), torch.tensor([500.0]), torch.randn(1, 3, 64)).sample
    assert output.shape == (1, 16, 1, 4, 4)
    assert torch.isfinite(output).all()


def test_gguf_loader_drops_all_in_one_bundled_components_before_loading() -> None:
    """The "all-in-one" GGUF convention bundles the VAE and text encoder alongside the
    transformer — befox/WAN2.2-14B-Rapid-AllInOne-GGUF ships ~110 such files, converted
    from Phr00t/WAN2.2-14B-Rapid-AllInOne.

    They must load (refusing them regressed a path that worked before the unexpected-key
    backstop existed) *and* the bundled weights must be gone before the compute-dtype
    cast and the RAM-cache reservation, not merely tolerated at load_state_dict — the
    bundled UMT5-XXL alone is several GB that would otherwise be upcast and reserved.
    """
    bundled = ["vae.decoder.conv_in.weight", "text_encoders.umt5xxl.shared.weight", "model_ema.patch_embedding.weight"]

    handed_over = _run_gguf_loader(bundled)

    assert [key for key in bundled if key in handed_over] == []


def test_gguf_loader_still_refuses_an_unknown_conditioning_branch() -> None:
    """The allowlist must not switch the backstop off — an unenumerated Wan derivative
    still has to fail loudly rather than generate with its conditioning branch absent."""
    with pytest.raises(RuntimeError, match="audio_injector"):
        _run_gguf_loader(["vae.decoder.conv_in.weight", "audio_injector.0.proj.weight"])


def test_gguf_loader_refuses_a_native_layout_key_the_rename_table_does_not_map() -> None:
    """Pins the intended outcome for the one case the unexpected-key backstop newly
    changes for GGUF: a native-layout key that survives `_convert_wan_native_to_diffusers`
    unrenamed. Before the backstop the GGUF loader checked `missing_keys` only, so such a
    key was silently discarded by `load_state_dict(strict=False)`.

    The branch here is deliberately one the probe does *not* enumerate. Every family
    `_find_unsupported_wan_variant_marker` knows about — Animate, S2V, Fun-Control, VACE —
    is turned away with `NotAMatchError` at identification time and can never reach a
    loader, so using one of those names would pin a scenario that cannot occur. This
    backstop exists for the families nobody has enumerated yet, which is exactly what an
    unmapped native key looks like.

    The blast radius is narrower than the change looks: an unmapped key that *should*
    have become a real parameter also leaves that parameter unfilled, which the
    pre-existing `missing_keys` check already caught. What is new is a whole extra
    conditioning branch riding along, and generating with it quietly absent is worse
    than refusing.
    """
    with pytest.raises(RuntimeError, match="pose_adapter"):
        _run_gguf_loader(["pose_adapter.0.proj.weight"], native_layout=True)


def test_gguf_loader_accepts_a_native_layout_all_in_one_bundle() -> None:
    """The benign-extras drop has to keep working on the native-layout path.

    It runs *before* the rename table (`wan.py`: `_drop_benign_extra_keys` at the top of
    `_load_from_singlefile`, `_convert_wan_native_to_diffusers` several lines later), so
    the bundled names never reach the rewrite at all — the two passes do not interact.
    What this pins is the whole native-layout pipeline end to end: it is the test that
    fails if the rename table stops producing the diffusers names, because then the
    genuine transformer keys arrive unrenamed and trip the backstop.
    """
    bundled = ["vae.decoder.conv_in.weight", "text_encoders.umt5xxl.shared.weight"]

    handed_over = _run_gguf_loader(bundled, native_layout=True)

    assert [key for key in bundled if key in handed_over] == []


def test_gguf_loader_rejects_missing_model_parameter() -> None:
    state_dict = {
        "patch_embedding.weight": torch.zeros(128, 16, 1, 2, 2),
        "blocks.0.ffn.net.0.proj.weight": torch.zeros(256, 128),
        "proj_out.weight": torch.zeros(64, 128),
    }
    model = MagicMock()
    model.load_state_dict.return_value = SimpleNamespace(
        missing_keys=["blocks.0.attn1.to_q.weight"],
        unexpected_keys=[],
    )
    config = SimpleNamespace(path="/models/wan.gguf", variant=WanVariantType.T2V_A14B)
    loader = object.__new__(WanGGUFCheckpointModel)
    loader._ram_cache = MagicMock()

    with (
        patch("invokeai.backend.model_manager.load.model_loaders.wan.gguf_sd_loader", return_value=state_dict),
        patch("invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_torch_device"),
        patch(
            "invokeai.backend.model_manager.load.model_loaders.wan.TorchDevice.choose_bfloat16_safe_dtype",
            return_value=torch.bfloat16,
        ),
        patch("accelerate.init_empty_weights", return_value=nullcontext()),
        patch("diffusers.WanTransformer3DModel", return_value=model),
        pytest.raises(RuntimeError, match="missing"),
    ):
        loader._load_from_singlefile(config)


class TestDiffusersFolderLoad:
    """`WanDiffusersModel` against real tiny transformer folders, read through diffusers' own memory mapping."""

    @staticmethod
    def _model():
        from diffusers import WanTransformer3DModel

        return WanTransformer3DModel(
            patch_size=(1, 2, 2),
            in_channels=16,
            out_channels=16,
            num_layers=1,
            attention_head_dim=128,
            num_attention_heads=1,
            ffn_dim=64,
            text_dim=32,
        )

    @staticmethod
    def _config(root: Path, repo_variant: ModelRepoVariant | None = None) -> Diffusers_Config_Base:
        config = MagicMock(spec=Diffusers_Config_Base)
        config.path = str(root)
        config.repo_variant = repo_variant
        return config

    @staticmethod
    def _load(config: Diffusers_Config_Base) -> tuple[torch.nn.Module, dict[str, int]]:
        """The loaded model, and where each of its tensors lived when `from_pretrained` handed it over."""
        from diffusers import WanTransformer3DModel

        as_loaded: dict[str, int] = {}

        class Recorded(WanTransformer3DModel):
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                model = WanTransformer3DModel.from_pretrained(*args, **kwargs)
                as_loaded.update({name: value.data_ptr() for name, value in model.state_dict().items()})
                return model

        loader = object.__new__(WanDiffusersModel)
        loader._ram_cache = admission_cache()
        loader._torch_device = torch.device("cpu")
        loader.get_hf_load_class = lambda *_args, **_kwargs: Recorded
        loader._apply_fp8_layerwise_casting = lambda model, _config, _submodel: model
        return loader._load_model(config, SubModelType.Transformer), as_loaded

    def test_transformer_accepts_the_device_inference_dtype(self, tmp_path, monkeypatch):
        """Patch embedding is Conv3d: unlike wrapped Linear layers, it cannot cast mismatched inputs."""
        monkeypatch.setattr(TorchDevice, "choose_bfloat16_safe_dtype", lambda *_args: torch.float16)
        self._model().save_pretrained(tmp_path / "transformer")

        model, _ = self._load(self._config(tmp_path))
        result = model.patch_embedding(torch.zeros(1, 16, 1, 4, 4, dtype=torch.float16))

        assert result.dtype is torch.float16
        assert result.shape == (1, 128, 1, 2, 2)
        loader = object.__new__(WanDiffusersModel)
        assert (
            loader._select_model_dtype(self._config(tmp_path), SubModelType.VAE, torch.device("cuda:0"))
            is torch.bfloat16
        )

    @staticmethod
    def _tensors_reading_the_file(root: Path, model: torch.nn.Module) -> set[str]:
        """The state dict entries that change when the folder's weight files are rewritten underneath them."""
        loaded = {name: value.clone() for name, value in model.state_dict().items()}
        for file in (root / "transformer").glob("*.safetensors"):
            overwrite_payloads(file)
        return {name for name, value in model.state_dict().items() if not torch.equal(value, loaded[name])}

    @needs_mapping_that_shows_file_writes
    @pytest.mark.parametrize("repo_variant", [None, ModelRepoVariant.FP16], ids=["default", "fp16-variant-fallback"])
    def test_an_fp32_folder_leaves_nothing_reading_the_file(
        self, tmp_path: Path, repo_variant: ModelRepoVariant | None
    ) -> None:
        """Wan ships fp32. Everything is cast to bf16 except `_keep_in_fp32_modules`, whose cast is a no-op: left as
        they come out of `from_pretrained`, those tensors are views of the mapping and hold every shard mapped.

        The fp16 variant is absent, so with it requested the fallback does the loading."""
        from diffusers import WanTransformer3DModel

        self._model().save_pretrained(tmp_path / "transformer")

        model, _ = self._load(self._config(tmp_path, repo_variant))

        keep_fp32 = set(WanTransformer3DModel._keep_in_fp32_modules)
        for name, value in model.state_dict().items():
            expected = torch.float32 if keep_fp32 & set(name.split(".")) else torch.bfloat16
            assert value.dtype == expected, name
        assert self._tensors_reading_the_file(tmp_path, model) == set()

    @needs_mapping_that_shows_file_writes
    @pytest.mark.parametrize("norms_on_disk", ["bf16", "fp32"])
    def test_a_bf16_folder_keeps_its_weights_on_the_mapping(self, tmp_path: Path, norms_on_disk: str) -> None:
        """A bf16 file needs no cast: its weights stay on the file's pages, as upstream loads them, with no second copy.
        Only what is kept in fp32 gets memory of its own -- cast from a bf16 norm, or copied off an fp32 one, the way
        `save_pretrained` writes a model loaded in bf16."""
        from diffusers import WanTransformer3DModel

        if norms_on_disk == "bf16":
            self._model().to(torch.bfloat16).save_pretrained(tmp_path / "transformer")
        else:
            self._model().save_pretrained(tmp_path / "fp32")
            mixed = WanTransformer3DModel.from_pretrained(tmp_path / "fp32", torch_dtype=torch.bfloat16)
            mixed.save_pretrained(tmp_path / "transformer")

        model, as_loaded = self._load(self._config(tmp_path))

        bf16 = {name for name, value in model.state_dict().items() if value.dtype == torch.bfloat16}
        assert bf16 and len(bf16) < len(model.state_dict())
        assert self._tensors_reading_the_file(tmp_path, model) == bf16
        # Upcast from a bf16 norm, the fp32 tensors already have memory of their own and are not copied again.
        copied = {name for name, value in model.state_dict().items() if value.data_ptr() != as_loaded[name]}
        assert copied == (set() if norms_on_disk == "bf16" else set(model.state_dict()) - bf16)

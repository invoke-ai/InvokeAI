"""Tests for the state-dict side of the int8_convrot scheme: which layers a loader picks up,
and which scale layouts it will act on.

The per-tensor mathematics is covered by ``test_int8_convrot.py``. What is pinned here is the
part a loader can get wrong without anything raising — every failure below would otherwise
surface as a model that loads cleanly and generates noise.
"""

import math
import weakref
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file

from invokeai.backend.model_manager.load.model_cache.memory_manager import MemoryManager
from invokeai.backend.quantization import int8_convrot
from invokeai.backend.quantization.int8_convrot import (
    CONVROT_GROUP_SIZE,
    DEQUANTIZE_ROWS_PER_PASS,
    Int4ConvrotLinear,
    Int8ConvrotLinear,
    _predict_int8_dequant_peak,
    cast_unquantized,
    check_int8_scale_layout,
    drop_unconsumed_quantization_sidecars,
    extract_int8_convrot_markers,
    install_int8_convrot_layers,
    predict_int8_cast_size,
    read_comfy_quant_markers,
    reject_foreign_quantization_scales,
    reject_unmarked_int8_weights,
    split_int8_convrot_layers,
    swap_in_int8_linears,
)
from tests.fixtures.device_allocations import PeakDeviceBytes
from tests.fixtures.quantized_payloads import (
    comfy_quant_marker,
    convrot_w4a4_marker,
    int4_tensorwise_marker,
    quantize_convrot_int4,
)

MARKER = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": CONVROT_GROUP_SIZE}

# What decoding a 256-wide rotation allocates for its matrix: the 4x4 float64 seed, two 256x256 float64 tensors and
# the float32 result.
HADAMARD_BUILD_BYTES = 4 * 4 * 8 + 2 * 256 * 256 * 8 + 256 * 256 * 4


class TestWhichLayersAreClaimed:
    def test_an_int8_marker_is_claimed_and_removed(self) -> None:
        sd = {
            "blocks.0.attn.wq.weight": torch.zeros(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "blocks.0.attn.wq.weight_scale": torch.ones(4, 1),
            "blocks.0.attn.wq.comfy_quant": comfy_quant_marker(MARKER),
        }
        markers = extract_int8_convrot_markers(sd)

        assert markers == {"blocks.0.attn.wq": MARKER}
        # The marker is consumed; the weight and its scale stay for the loader to install.
        assert set(sd) == {"blocks.0.attn.wq.weight", "blocks.0.attn.wq.weight_scale"}

    def test_a_marker_for_another_format_is_left_untouched(self) -> None:
        """ComfyUI's fp8_scaled repacks share this key layout and belong to the fp8 path."""
        sd = {
            "layer.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "layer.weight_scale": torch.ones(1),
            "layer.comfy_quant": comfy_quant_marker({"format": "float8_e4m3fn"}),
        }
        assert extract_int8_convrot_markers(sd) == {}
        assert "layer.comfy_quant" in sd

    def test_unmarked_weights_are_not_claimed(self) -> None:
        """Mixed precision is the norm, not the exception: one Krea-2 build leaves 40 weights in
        bf16 with no marker, and the two Qwen3-VL encoders leave over 200 each. A decision made
        per file rather than per tensor would be wrong on all of them."""
        sd = {
            "txtfusion.0.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
            "blocks.0.attn.wq.weight": torch.zeros(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "blocks.0.attn.wq.weight_scale": torch.ones(4, 1),
            "blocks.0.attn.wq.comfy_quant": comfy_quant_marker(MARKER),
        }
        assert set(extract_int8_convrot_markers(sd)) == {"blocks.0.attn.wq"}

    def test_a_state_dict_with_no_markers_is_unchanged(self) -> None:
        sd = {"a.weight": torch.zeros(2, 2)}
        assert extract_int8_convrot_markers(sd) == {}
        assert set(sd) == {"a.weight"}

    def test_the_group_size_travels_with_each_marker(self) -> None:
        """Every marker in the Krea-2 build says 256, but the flag is per tensor and another
        producer may vary it, so it is read rather than assumed."""
        sd = {"layer.comfy_quant": comfy_quant_marker({"format": "int8_tensorwise", "convrot_groupsize": 64})}
        assert extract_int8_convrot_markers(sd)["layer"]["convrot_groupsize"] == 64


class TestTheScaleLayoutsSeenInRealCheckpoints:
    """Three appear across the checkpoints this was tested against, so none is hypothetical."""

    def test_per_output_channel(self) -> None:
        check_int8_scale_layout("layer", torch.zeros(64, 256, dtype=torch.int8), torch.ones(64, 1))

    def test_per_output_channel_without_the_trailing_axis(self) -> None:
        check_int8_scale_layout("layer", torch.zeros(64, 256, dtype=torch.int8), torch.ones(64))

    def test_a_scalar_scale(self) -> None:
        """One Qwen3-VL encoder stores every scale as a bare scalar, and Krea-2's
        `txtfusion.projector` does the same."""
        check_int8_scale_layout("layer", torch.zeros(1, 12, dtype=torch.int8), torch.tensor(0.01))

    def test_a_blockwise_grid_is_refused_by_name(self) -> None:
        """Also observed: a 6144x6144 weight with a [48, 48] scale, i.e. a 128x128 block grid.
        Broadcasting would either raise somewhere uninformative or, for an unlucky shape,
        silently scale the wrong axis."""
        with pytest.raises(ValueError, match=r"Blockwise scale grids"):
            check_int8_scale_layout("last.up", torch.zeros(512, 512, dtype=torch.int8), torch.ones(4, 4))

    def test_the_message_names_the_layer_and_both_shapes(self) -> None:
        with pytest.raises(ValueError, match=r"'last\.up' has a \(4, 4\) scale for a \(512, 512\) weight"):
            check_int8_scale_layout("last.up", torch.zeros(512, 512, dtype=torch.int8), torch.ones(4, 4))


class TestCastUnquantized:
    """The cast that runs over an int8 state dict, and what it must leave alone.

    Two kinds of tensor must survive it unchanged: the quantized payloads, which
    `Int8ConvrotLinear` reads as stored, and every integer payload, which is not a weight at all.
    """

    def test_an_ordinary_float_weight_is_cast(self) -> None:
        sd = {"dense.weight": torch.ones(4, 4, dtype=torch.float32)}

        cast_unquantized(sd, torch.bfloat16, {})

        assert sd["dense.weight"].dtype is torch.bfloat16

    def test_the_pinned_int8_weight_and_its_scale_are_left_as_stored(self) -> None:
        """An int8 weight cast to bf16 is no longer int8, and an fp32 scale rounded to bf16 is a
        different scale."""
        sd = {
            "q.weight": torch.ones(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "q.weight_scale": torch.full((4, 1), 0.1, dtype=torch.float32),
        }

        cast_unquantized(sd, torch.bfloat16, {"q": MARKER})

        assert sd["q.weight"].dtype is torch.int8
        assert sd["q.weight_scale"].dtype is torch.float32

    @pytest.mark.parametrize(
        ("label", "tensor"),
        [
            ("index_buffer", torch.arange(5, dtype=torch.int64)),
            ("packed_uint8_buffer", torch.zeros(8, dtype=torch.uint8)),
            ("bool_mask", torch.tensor([True, False, True])),
        ],
    )
    def test_an_integer_payload_keeps_its_dtype(self, label, tensor) -> None:
        """Not weights. An index buffer installed as a float raises `IndexError: tensors used as
        indices must be long, byte or bool` inside the forward; a bool mask cast to bf16 changes
        what the mask means and raises nothing at all."""
        sd = {f"module.{label}": tensor}

        cast_unquantized(sd, torch.bfloat16, {})

        assert sd[f"module.{label}"].dtype is tensor.dtype


class TestWhichMarkedLayersMayStayInt8:
    """The int8 branch skips the whole fp8 pipeline, so every filter that pipeline applies before
    leaving a weight quantized has to exist here too, or the int8 path is the lenient one."""

    @staticmethod
    def _model() -> torch.nn.Module:
        model = torch.nn.Module()
        model.t_embedder = torch.nn.Module()
        model.t_embedder.mlp = torch.nn.ModuleList([torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)])
        model.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        return model

    @staticmethod
    def _sd() -> dict:
        return {
            "t_embedder.mlp.0.weight": torch.ones(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "t_embedder.mlp.0.weight_scale": torch.full((4, 1), 0.5),
            "proj.weight": torch.ones(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "proj.weight_scale": torch.full((4, 1), 0.5),
        }

    def test_a_precision_sensitive_layer_is_dequantized_and_dropped_from_the_swap(self) -> None:
        """Diffusers models declare these because their forwards *read their own weight's dtype*.
        On an `Int8ConvrotLinear` that reads `torch.int8`, and the branch that follows has no idea
        what to do with it."""
        sd = self._sd()
        markers = {"t_embedder.mlp.0": dict(MARKER, convrot=False), "proj": dict(MARKER, convrot=False)}

        surviving = split_int8_convrot_layers(
            sd, markers, torch.float32, model=self._model(), skip_patterns=("t_embedder",)
        )

        assert set(surviving) == {"proj"}
        assert sd["t_embedder.mlp.0.weight"].dtype is torch.float32
        assert torch.allclose(sd["t_embedder.mlp.0.weight"], torch.full((4, CONVROT_GROUP_SIZE), 0.5))
        # Its scale is consumed by the dequantization, not left behind as an orphan key.
        assert "t_embedder.mlp.0.weight_scale" not in sd
        assert sd["proj.weight"].dtype is torch.int8

    def test_a_one_dimensional_quantized_weight_is_dequantized_rather_than_refused(self) -> None:
        """Repacks that quantize everything ship 1-D norms. There is no linear for those to become,
        but the scale is right there, so the decode is unambiguous -- the fp8 path makes the same
        call for the same reason."""
        sd = {
            "norm.weight": torch.ones(CONVROT_GROUP_SIZE, dtype=torch.int8),
            "norm.weight_scale": torch.tensor(0.25),
        }
        markers = {"norm": {"format": "int8_tensorwise", "convrot": False}}

        surviving = split_int8_convrot_layers(sd, markers, torch.float32, model=self._model())

        assert surviving == {}
        assert torch.allclose(sd["norm.weight"], torch.full((CONVROT_GROUP_SIZE,), 0.25))

    def test_the_rotation_matrices_are_admitted_before_the_split_builds_them(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The first matrix stays cached while the second is built, so both count. The layers are one row each, to
        leave no slack that would hide a missing matrix."""
        monkeypatch.setattr(int8_convrot, "_HADAMARD_CACHE", {})
        model = torch.nn.Module()
        sd: dict[str, Any] = {}
        markers = {}
        for name, group_size in (("first", 64), ("second", 256)):
            setattr(model, name, torch.nn.Linear(256, 1, bias=False))
            sd[f"{name}.weight"] = torch.ones(1, 256, dtype=torch.int8)
            sd[f"{name}.weight_scale"] = torch.ones(1, 1)
            markers[name] = dict(MARKER, convrot_groupsize=group_size)
        admitted: list[int] = []

        with PeakDeviceBytes(torch.device("cpu")) as allocations:
            install_int8_convrot_layers(
                model,
                sd,
                markers,
                torch.float32,
                architecture="MiniMax H3",
                reserve=lambda _bytes, *, host_bytes_needed: admitted.append(host_bytes_needed),
                skip_patterns=("first", "second"),
                source_tensors_mapped=True,
            )

        assert {size for size, _device, _dtype in int8_convrot._HADAMARD_CACHE} == {256, 64}
        assert allocations.peak <= admitted[0]

    @pytest.mark.parametrize("group_size", [512, 100], ids=["not-a-power-of-4", "does-not-divide"])
    def test_an_impossible_rotation_is_refused_before_anything_is_reserved(self, group_size: int) -> None:
        """Its matrix would be charged like a real one, and the refusal would then blame the host's memory."""
        model = torch.nn.Module()
        model.head = torch.nn.Linear(1024, 4, bias=False)
        sd = {"head.weight": torch.ones(4, 1024, dtype=torch.int8), "head.weight_scale": torch.ones(4, 1)}
        reserved: list[int] = []

        with pytest.raises(ValueError, match=f"'head' is rotated in groups of {group_size}"):
            install_int8_convrot_layers(
                model,
                sd,
                {"head": dict(MARKER, convrot_groupsize=group_size)},
                torch.float32,
                architecture="test",
                reserve=lambda amount, **_kwargs: reserved.append(amount),
                skip_patterns=("head",),
            )

        assert reserved == []

    def test_a_one_dimensional_weight_marked_convrot_is_refused_by_name(self) -> None:
        """The rotation is defined over a weight's input dimension. A 1-D weight claiming it is a
        marker this decode cannot honor either way, and the shape unpack alone said nothing."""
        sd = {"norm.weight": torch.ones(CONVROT_GROUP_SIZE, dtype=torch.int8), "norm.weight_scale": torch.tensor(0.25)}

        with pytest.raises(ValueError, match=r"'norm' is marked convrot but its weight is \(256,\)"):
            split_int8_convrot_layers(sd, {"norm": dict(MARKER, convrot=True)}, torch.float32, model=self._model())

    def test_a_marker_on_a_non_linear_is_dequantized_rather_than_installed(self) -> None:
        """An `Int8ConvrotLinear` cannot stand in for an Embedding: the swap would succeed and the
        failure would surface much later, inside that module's forward."""
        model = self._model()
        model.embed = torch.nn.Embedding(8, CONVROT_GROUP_SIZE)
        sd = {
            "embed.weight": torch.ones(8, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "embed.weight_scale": torch.tensor(0.5),
        }

        surviving = split_int8_convrot_layers(sd, {"embed": dict(MARKER, convrot=False)}, torch.float32, model=model)

        assert surviving == {}
        assert sd["embed.weight"].dtype is torch.float32

    def test_the_reservation_charges_what_the_split_and_the_cast_will_leave_behind(self) -> None:
        """Reserving happens before the split, so the prediction has to apply the same filters:
        a layer the split widens but the prediction charged one byte for is a reservation short by
        exactly that layer, and the widening transient lands on an unreserved cache."""
        sd = self._sd()
        markers = {"t_embedder.mlp.0": dict(MARKER, convrot=False), "proj": dict(MARKER, convrot=False)}

        reserved = predict_int8_cast_size(
            sd, torch.bfloat16, markers, model=self._model(), skip_patterns=("t_embedder",)
        )
        surviving = split_int8_convrot_layers(
            sd, markers, torch.bfloat16, model=self._model(), skip_patterns=("t_embedder",)
        )
        cast_unquantized(sd, torch.bfloat16, surviving)

        assert reserved == sum(t.nelement() * t.element_size() for t in sd.values())

    def test_a_pinned_float32_scale_is_charged_at_float32(self) -> None:
        """`cast_unquantized` pins the scale as stored, so charging it the compute dtype's width
        under-counts it by half."""
        sd = {"proj.weight": torch.ones(4, 8, dtype=torch.int8), "proj.weight_scale": torch.ones(4, 1)}

        reserved = predict_int8_cast_size(sd, torch.bfloat16, {"proj": dict(MARKER, convrot=False)})

        assert reserved == 4 * 8 * 1 + 4 * 1 * 4


class TestWhatTheSwapRefuses:
    """Its preconditions, each of which used to fail somewhere that named neither the layer nor
    the cause. Everything refused here is something `split_int8_convrot_layers` dequantizes, so a
    loader that runs the split never reaches these."""

    @staticmethod
    def _model() -> torch.nn.Module:
        model = torch.nn.Module()
        model.proj = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        model.embed = torch.nn.Embedding(8, CONVROT_GROUP_SIZE)
        return model

    def test_a_one_dimensional_weight_is_named(self) -> None:
        sd = {"norm.weight": torch.ones(8, dtype=torch.int8), "norm.weight_scale": torch.tensor(0.5)}

        with pytest.raises(ValueError, match=r"'norm'.*\(8,\), not 2-D"):
            swap_in_int8_linears(self._model(), sd, {"norm": dict(MARKER, convrot=False)})

    def test_a_marker_naming_a_module_the_model_lacks_is_named(self) -> None:
        sd = {"absent.weight": torch.ones(4, 8, dtype=torch.int8), "absent.weight_scale": torch.ones(4, 1)}

        with pytest.raises(ValueError, match=r"'absent'.*no such module"):
            swap_in_int8_linears(self._model(), sd, {"absent": dict(MARKER, convrot=False)})

    def test_a_marker_on_a_non_linear_is_named(self) -> None:
        sd = {
            "embed.weight": torch.ones(8, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "embed.weight_scale": torch.ones(8, 1),
        }

        with pytest.raises(ValueError, match=r"'embed'.*Embedding, not an nn\.Linear"):
            swap_in_int8_linears(self._model(), sd, {"embed": dict(MARKER, convrot=False)})

    def test_the_scale_layout_check_is_reached(self) -> None:
        """Nothing else asserted that the swap consults it: deleting the call left every test green
        while a blockwise grid broadcast against the weight."""
        sd = {
            "proj.weight": torch.ones(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            "proj.weight_scale": torch.ones(2, 2),
        }

        with pytest.raises(ValueError, match=r"Blockwise scale grids"):
            swap_in_int8_linears(self._model(), sd, {"proj": dict(MARKER, convrot=False)})


class TestTheKeysTheOrphanCheckAndTheSidecarDropActOn:
    """Both used to match by substring or by a blind suffix slice, which is wrong in both
    directions: it exempts keys it should flag and drops keys it should keep."""

    def test_an_int8_tensor_whose_suffix_merely_has_the_right_length_is_an_orphan(self) -> None:
        """Seven characters came off every int8 key, so `foo.qkv.scales` read as `foo.qkv` -- and
        the marker on the *weight* at `foo.qkv` then exempted a packed sidecar nothing decodes."""
        sd = {"foo.qkv.scales": torch.zeros(4, 4, dtype=torch.int8)}

        with pytest.raises(ValueError, match=r"foo\.qkv\.scales"):
            reject_unmarked_int8_weights(sd, {"foo.qkv": MARKER}, "Krea-2")

    def test_an_int8_key_shorter_than_the_suffix_is_an_orphan(self) -> None:
        """It collapsed to the empty string, which a stray marker on the model's own root matches."""
        sd = {"w": torch.zeros(4, 4, dtype=torch.int8)}

        with pytest.raises(ValueError, match=r"'w'"):
            reject_unmarked_int8_weights(sd, {"": MARKER}, "Krea-2")

    @pytest.mark.parametrize("where", ["per-tensor marker", "header entry"])
    def test_an_int4_layer_on_a_loader_that_did_not_opt_in_is_named_as_int4(self, where: str) -> None:
        """Not as an int8 weight with no marker: it has one, the loader just does not decode that format."""
        sd = {"foo.weight": torch.zeros(4, 4, dtype=torch.int8)}
        header = {}
        if where == "per-tensor marker":
            sd["foo.comfy_quant"] = comfy_quant_marker(convrot_w4a4_marker())
        else:
            header = {"foo": convrot_w4a4_marker()}

        with pytest.raises(ValueError, match=r"1 int8 weight\(s\) marked 'convrot_w4a4'.*which Z-Image does not load"):
            reject_unmarked_int8_weights(sd, extract_int8_convrot_markers(sd), "Z-Image", header_layers=header)

    def test_a_claimed_weight_is_not_an_orphan(self) -> None:
        reject_unmarked_int8_weights({"foo.weight": torch.zeros(4, 4, dtype=torch.int8)}, {"foo": MARKER}, "Krea-2")

    def test_a_module_whose_name_merely_contains_input_scale_is_kept(self) -> None:
        """`"input_scale" in k` is a substring test, so `...input_scaler.weight` was dropped -- and
        under Z-Image's strict load that surfaces as a missing key, not as a dropped sidecar."""
        sd = {
            "blocks.0.input_scaler.weight": torch.ones(4, 4),
            "blocks.0.attn.input_scale": torch.ones(1),
            "blocks.0.attn.comfy_quant": comfy_quant_marker({"format": "float8_e4m3fn"}),
        }

        assert set(drop_unconsumed_quantization_sidecars(sd)) == {"blocks.0.input_scaler.weight"}


class TestTheForeignScaleCheck:
    """`reject_foreign_quantization_scales` decides which unclaimed `weight_scale` is fatal.

    Inside the int8 branch the fp8 pipeline is skipped, so a scaled-fp8 layer that came along would
    be cast without its scale -- off by `1/weight_scale`, silently. Both filters below exist because
    the failure is fatal and a false positive costs a user a checkpoint that worked.
    """

    @staticmethod
    def _model() -> torch.nn.Module:
        model = torch.nn.Module()
        model.proj = torch.nn.Linear(4, 4)
        model.other = torch.nn.Linear(4, 4)
        return model

    def test_an_fp8_weight_this_model_consumes_is_fatal(self) -> None:
        sd = {
            "proj.weight": torch.zeros(4, 4, dtype=torch.int8),
            "proj.weight_scale": torch.ones(4, 1),
            "other.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "other.weight_scale": torch.ones(()),
        }

        with pytest.raises(ValueError, match=r"other\.weight_scale"):
            reject_foreign_quantization_scales(sd, {"proj": MARKER}, "Ideogram 4", self._model())

    def test_a_scale_on_a_dense_weight_is_not(self) -> None:
        """A merged single file carries a bundled encoder too, and these loaders do not prefix-filter
        it out. The weight's dtype is what tells a foreign *quantized* layer from a foreign dense
        one; a dense weight loads correctly whatever sits beside it."""
        sd = {"other.weight": torch.zeros(4, 4), "other.weight_scale": torch.ones(())}

        reject_foreign_quantization_scales(sd, {}, "Ideogram 4", self._model())

    def test_a_scale_on_a_module_this_model_does_not_have_is_not(self) -> None:
        """An all-in-one export bundles a scaled-fp8 *submodel* beside the int8 transformer. Those
        keys are discarded by the load rather than cast, so they cannot load unscaled."""
        sd = {
            "text_encoder.fc.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn),
            "text_encoder.fc.weight_scale": torch.ones(()),
        }

        reject_foreign_quantization_scales(sd, {}, "Ideogram 4", self._model())


class TestInt8ScaleValuesOnLoad:
    @staticmethod
    def _load(
        layer: torch.nn.Module,
        codes: torch.Tensor,
        scale: torch.Tensor,
        *,
        dtype: torch.dtype = torch.float32,
        group_size: int | None = None,
        reserve=None,
        dense: bool = False,
    ) -> torch.nn.Module:
        model = torch.nn.Module()
        model.layer = layer
        sd = {"layer.weight": codes, "layer.weight_scale": scale}
        marker = {"format": "int8_tensorwise"}
        if group_size is not None:
            marker.update(convrot=True, convrot_groupsize=group_size)
        install_int8_convrot_layers(
            model,
            sd,
            {"layer": marker},
            dtype,
            architecture="Scale fixture model",
            reserve=reserve if reserve is not None else lambda _bytes, **_kwargs: None,
            dense=dense,
        )
        if isinstance(model.layer, Int8ConvrotLinear):
            assert model.layer.weight is sd["layer.weight"] is codes
            if scale.dtype is torch.float32:
                assert model.layer.weight_scale is sd["layer.weight_scale"] is scale
        model.load_state_dict(sd, assign=True)
        return model.layer

    @staticmethod
    def _invalid_payload(detail: str) -> str:
        return f"Scale fixture model INT8 layer 'layer' {detail}. Download the checkpoint again or use another build."

    @pytest.mark.parametrize("mode", ["retained", "widened", "dense"])
    @pytest.mark.parametrize("scale", [float("nan"), float("inf"), 3e38], ids=["nan", "inf", "overflow"])
    def test_bad_scales_are_refused_before_loading(self, mode: str, scale: float) -> None:
        layer = torch.nn.Embedding(48, 32) if mode == "widened" else torch.nn.Linear(32, 48, bias=False)
        codes = torch.full((48, 32), 2, dtype=torch.int8)

        with pytest.raises(ValueError) as error:
            self._load(layer, codes, torch.tensor(scale), dense=mode == "dense")

        if mode == "retained":
            expected = (
                "has non-finite scaled weights in torch.float32"
                if math.isfinite(scale)
                else "has a non-finite weight_scale for torch.float32 decoding"
            )
        else:
            storage = "in Dense storage" if mode == "dense" else "when widened"
            expected = f"does not decode to finite torch.float32 weights {storage}"
        assert str(error.value) == self._invalid_payload(expected)

    @pytest.mark.parametrize("packed", [True, False], ids=["projection", "embedding"])
    def test_a_complex_scale_is_refused_before_it_can_lose_its_imaginary_part(self, packed: bool, tmp_path) -> None:
        layer = torch.nn.Linear(2, 1, bias=False) if packed else torch.nn.Embedding(1, 2)
        codes = torch.full((1, 2), 2, dtype=torch.int8)
        path = tmp_path / "complex.safetensors"
        save_file({"layer.weight_scale": torch.tensor([complex(0.125, float("nan"))])}, path)

        with pytest.raises(ValueError) as error:
            self._load(layer, codes, load_file(path)["layer.weight_scale"], dtype=torch.float16)
        assert str(error.value) == self._invalid_payload("requires a real weight_scale, got torch.complex64")

    @pytest.mark.parametrize("packed", [True, False], ids=["projection", "embedding"])
    def test_an_empty_weight_does_not_hide_a_nonfinite_scale(self, packed: bool) -> None:
        codes = torch.empty(1, 0, dtype=torch.int8)
        if packed:
            with pytest.warns(UserWarning, match="zero-element tensors"):
                layer = torch.nn.Linear(0, 1, bias=False)
        else:
            layer = torch.nn.Embedding(1, 0)

        with pytest.raises(ValueError) as error:
            self._load(layer, codes, torch.tensor(float("nan")))
        assert str(error.value) == self._invalid_payload("has a non-finite weight_scale of dtype torch.float32")

    @pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64], ids=["u16", "u32", "u64"])
    def test_empty_weights_accept_unsigned_scales(self, dtype: torch.dtype) -> None:
        codes = torch.empty(3, 0, dtype=torch.int8)
        scale = torch.ones(3, dtype=dtype)
        with pytest.warns(UserWarning, match="zero-element tensors"):
            projection = torch.nn.Linear(0, 3, bias=False)

        packed = self._load(projection, codes, scale)
        widened = self._load(torch.nn.Embedding(3, 0), codes, scale)
        assert packed.weight_scale is scale
        assert widened.weight.shape == codes.shape

    def test_valid_scale_preserves_packed_storage_and_embedding_values(self) -> None:
        codes = torch.full((48, 32), 2, dtype=torch.int8)
        scale = torch.tensor(0.125)
        projection = self._load(torch.nn.Linear(32, 48, bias=False), codes, scale)
        embedding = self._load(torch.nn.Embedding(48, 32), codes, scale)

        assert isinstance(projection, Int8ConvrotLinear)
        assert projection.weight is codes
        assert projection.weight_scale is scale
        torch.testing.assert_close(projection(torch.ones(1, 32)), torch.full((1, 48), 8.0))
        assert embedding.weight.dtype is torch.float32
        torch.testing.assert_close(embedding(torch.tensor([1, 4, 7, 2, 3])), torch.full((5, 32), 0.25))

    @pytest.mark.parametrize("column", [False, True], ids=["vector", "column"])
    def test_signed_row_scales_are_matched_only_to_their_own_codes(self, column: bool) -> None:
        codes = torch.tensor([[1, -128, -128], [0, 124, 127]], dtype=torch.int8).T
        scale = torch.tensor([[3e38, 0], [-0.25, 0], [0, 0]])[:, 0]
        projection = self._load(torch.nn.Linear(2, 3, bias=False), codes, scale[:, None] if column else scale)

        expected = torch.tensor([[3e38, 32, 0], [0, -31, 0]])
        torch.testing.assert_close(projection(torch.eye(2)), expected, rtol=0, atol=0)

    def test_a_late_row_with_the_negative_int8_extreme_can_overflow(self) -> None:
        # Only the last row needs the oversized scale. It sits in a later tile of a later scale chunk.
        # 127 * 2**121 fits in FP32, while -128 * 2**121 overflows.
        rows = 4400
        codes = torch.zeros((rows, 2), dtype=torch.int8)
        codes[-1, -1] = 127
        scales = torch.ones(rows)
        scales[-1] = 2.0**121
        projection = self._load(torch.nn.Linear(2, rows, bias=False), codes, scales)
        expected = torch.zeros(rows)
        expected[-1] = 127 * 2.0**121
        torch.testing.assert_close(projection(torch.tensor([0.0, 1.0])), expected, rtol=0, atol=0)

        invalid_codes = codes.clone()
        invalid_codes[-1, -1] = -128
        with pytest.raises(ValueError) as error:
            self._load(torch.nn.Linear(2, rows, bias=False), invalid_codes, scales)
        assert str(error.value) == self._invalid_payload("has non-finite scaled weights in torch.float32")

    def test_a_widened_vector_checks_elementwise_scales(self) -> None:
        codes = torch.tensor([1, -128, 0], dtype=torch.int8)
        scale = torch.tensor([3e38, -0.25, 0.0])
        norm = self._load(torch.nn.LayerNorm(3, bias=False), codes, scale)
        torch.testing.assert_close(norm.weight, torch.tensor([3e38, 32, 0]))

        scale[1] = 2.0**121
        with pytest.raises(ValueError, match=r"layer.*finite"):
            self._load(torch.nn.LayerNorm(3, bias=False), codes, scale)

    @pytest.mark.parametrize("packed", [True, False], ids=["projection", "embedding"])
    def test_fp16_decode_accepts_the_last_rounding_step_below_overflow(self, packed: bool) -> None:
        codes = torch.ones((1, 2), dtype=torch.int8)
        midpoint = torch.tensor(65520.0)
        finite = torch.nextafter(midpoint, torch.tensor(0.0))

        def load(scale: torch.Tensor) -> torch.nn.Module:
            layer = torch.nn.Linear(2, 1, bias=False) if packed else torch.nn.Embedding(1, 2)
            return self._load(layer, codes, scale, dtype=torch.float16)

        layer = load(finite)
        actual = layer(torch.eye(2, dtype=torch.float16)).T if packed else layer(torch.tensor([0]))
        torch.testing.assert_close(actual, torch.full((1, 2), 65504.0, dtype=torch.float16))
        for invalid in (midpoint, torch.nextafter(midpoint, torch.tensor(float("inf")))):
            with pytest.raises(ValueError, match=r"layer.*finite"):
                load(invalid)

    def test_fp16_packed_decode_accounts_for_float64_row_scale_promotion(self) -> None:
        # Multiplying in float64 rounds back to 65520 in float32, the overflow tie for fp16.
        # Rounding the scale to float32 first puts the product one float32 step below the tie.
        scale = torch.tensor(3854.1175380514705, dtype=torch.float64)
        codes = torch.full((1, 2), 17, dtype=torch.int8)
        projection = self._load(torch.nn.Linear(2, 1, bias=False), codes, scale, dtype=torch.float16)
        torch.testing.assert_close(projection(torch.eye(2, dtype=torch.float16)), torch.full((2, 1), 65504.0).half())

        with pytest.raises(ValueError, match=r"layer.*finite"):
            self._load(torch.nn.Linear(2, 1, bias=False), codes, scale[None, None], dtype=torch.float16)

    def test_bf16_packed_decode_checks_scale_conversion_before_multiplying(self) -> None:
        # The retained path rounds the scale to bf16 before multiplying, whereas an embedding
        # multiplies these zero codes in fp32 and only then rounds the result.
        codes = torch.zeros((1, 2), dtype=torch.int8)
        scale = torch.tensor(3.4e38)
        embedding = self._load(torch.nn.Embedding(1, 2), codes, scale, dtype=torch.bfloat16)
        torch.testing.assert_close(embedding.weight, torch.zeros(1, 2, dtype=torch.bfloat16))

        with pytest.raises(ValueError, match=r"layer.*finite"):
            self._load(torch.nn.Linear(2, 1, bias=False), codes, scale, dtype=torch.bfloat16)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["fp32", "fp16"])
    def test_rotated_packed_weights_refuse_overflow_in_scaling(self, dtype: torch.dtype) -> None:
        codes = torch.tensor([[2, 0, 0, 0]], dtype=torch.int8)
        with pytest.raises(ValueError, match=r"layer.*finite"):
            self._load(torch.nn.Linear(4, 1, bias=False), codes, torch.tensor(3e38), dtype=dtype, group_size=4)

    def test_rotated_fp16_keeps_coefficients_in_fp32_until_after_derotation(self, monkeypatch) -> None:
        codes = torch.tensor([[2, 0, 0, 0]], dtype=torch.int8)
        monkeypatch.setattr(int8_convrot, "_HADAMARD_CACHE", {})
        projection = self._load(
            torch.nn.Linear(4, 1, bias=False), codes, torch.tensor(40000.0), dtype=torch.float16, group_size=4
        )
        assert not int8_convrot._HADAMARD_CACHE
        # 80000 is outside fp16. The first Hadamard row multiplies each result by +0.5 or -0.5.
        expected = torch.tensor([[40000], [40000], [40000], [-40000]], dtype=torch.float16)
        torch.testing.assert_close(projection(torch.eye(4, dtype=torch.float16)), expected)

    def test_widened_rotated_weights_are_checked_after_derotation(self) -> None:
        # The codes and finite scaled coefficients align with the first Hadamard column.
        codes = torch.tensor([[1, 1, 1, -1]], dtype=torch.int8)
        with pytest.raises(ValueError, match=r"layer.*finite"):
            self._load(torch.nn.Embedding(1, 4), codes, torch.tensor(2e38), group_size=4)

    def test_retained_rotation_checks_the_final_fp16_cast(self) -> None:
        codes = torch.zeros(1, 256, dtype=torch.int8)
        codes[0, 0] = 32
        midpoint = torch.tensor(65520 / 2)
        below = torch.nextafter(midpoint, torch.tensor(0.0))

        def load(scale: torch.Tensor) -> torch.nn.Module:
            return self._load(torch.nn.Linear(256, 1, bias=False), codes, scale, dtype=torch.float16, group_size=256)

        projection = load(below)
        # The first group-256 Hadamard entry is +1/16, so the first decoded value is 32 * below / 16.
        probe = torch.zeros(1, 256, dtype=torch.float16)
        probe[0, 0] = 1
        torch.testing.assert_close(projection(probe), torch.full((1, 1), 65504.0, dtype=torch.float16))
        with pytest.raises(ValueError, match=r"layer.*finite.*after rotation"):
            load(midpoint)
        with pytest.raises(ValueError, match=r"layer.*finite.*after rotation"):
            load(torch.tensor(32768.0))

    def test_rotated_fp16_accounts_for_the_group_width_in_the_scale_bound(self) -> None:
        signs4 = torch.tensor([1, 1, 1, -1], dtype=torch.int8)
        signs16 = torch.kron(signs4, signs4)
        codes = (100 * torch.kron(signs16, signs16)).unsqueeze(0)
        probe = torch.zeros(256, dtype=torch.float16)
        probe[0] = 1

        def load(scale: float) -> torch.nn.Module:
            return self._load(
                torch.nn.Linear(256, 1, bias=False), codes, torch.tensor(scale), dtype=torch.float16, group_size=256
            )

        # In the first column each of the 256 signed coefficients contributes 100 * scale / 16.
        torch.testing.assert_close(load(40)(probe), torch.tensor([64000], dtype=torch.float16))
        with pytest.raises(ValueError) as error:
            load(60)
        assert str(error.value) == self._invalid_payload(
            "does not decode to finite torch.float16 weights after rotation"
        )

    def test_rotation_uses_the_magnitude_of_negative_coefficients(self) -> None:
        codes = torch.tensor([[-128, -128, -128, 0]], dtype=torch.int8)

        def load(coefficient: float) -> torch.nn.Module:
            return self._load(torch.nn.Linear(4, 1, bias=False), codes, torch.tensor(coefficient / 128), group_size=4)

        # The first Hadamard column adds half of each of the three negative coefficients.
        first_column = torch.tensor([1.0, 0.0, 0.0, 0.0])
        torch.testing.assert_close(load(2e38)(first_column), torch.tensor([-3e38]))
        with pytest.raises(ValueError) as error:
            load(3e38)
        assert str(error.value) == self._invalid_payload(
            "does not decode to finite torch.float32 weights after rotation"
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_retained_rotation_checks_the_hadamard_output(self, dtype: torch.dtype) -> None:
        codes = torch.tensor([[1, 1, 1, -1]], dtype=torch.int8)
        with pytest.raises(ValueError, match=r"layer.*finite.*after rotation"):
            self._load(torch.nn.Linear(4, 1, bias=False), codes, torch.tensor(2e38), dtype=dtype, group_size=4)

    @pytest.mark.parametrize("rows", [3, 257])
    def test_retained_rotation_preserves_runtime_reduction_behavior(self, rows: int, monkeypatch) -> None:
        codes = torch.ones(rows, 1024, dtype=torch.int8)
        scale = torch.tensor(2e38)
        monkeypatch.setattr(int8_convrot, "_HADAMARD_CACHE", {})
        runtime = Int8ConvrotLinear(codes, scale, True, group_size=1024)
        runtime_finite = torch.isfinite(runtime._dequantized_weight(torch.device("cpu"), torch.float32)).all()

        def load() -> torch.nn.Module:
            return self._load(torch.nn.Linear(1024, rows, bias=False), codes, scale, group_size=1024)

        if runtime_finite:
            assert load().weight is codes
        else:
            with pytest.raises(ValueError, match=r"layer.*finite.*after rotation"):
                load()

    def test_rotation_preflight_does_not_allocate_if_admission_is_refused(self, monkeypatch) -> None:
        def fail_if_decoding(*_args, **_kwargs):
            pytest.fail("Rotation preflight allocated before host admission")

        monkeypatch.setattr(int8_convrot, "build_regular_hadamard", fail_if_decoding)
        monkeypatch.setattr(int8_convrot, "_dequantize_fp16_rows", fail_if_decoding)
        requests: list[tuple[int, int]] = []

        def reserve(cache_bytes: int, *, host_bytes_needed: int) -> Any:
            requests.append((cache_bytes, host_bytes_needed))
            return SimpleNamespace(ram_headroom_satisfied=cache_bytes > 0)

        codes = torch.tensor([[2, 0, 0, 0]], dtype=torch.int8)
        with pytest.raises(MemoryError, match="Insufficient host memory"):
            self._load(
                torch.nn.Linear(4, 1, bias=False),
                codes,
                torch.tensor(40000.0),
                dtype=torch.float16,
                group_size=4,
                reserve=reserve,
            )
        assert requests[0][0] > 0
        assert requests[1][0] == 0 and requests[1][1] >= 2 * 4 * 4 * 8 + 4 * 4 * 4
        assert len(requests) == 2

    def test_rotation_preflight_admits_fp16_decode_with_float64_row_scales(self) -> None:
        codes = torch.zeros(257, 1536, dtype=torch.int8)
        codes[:, 0] = 2
        scales = torch.full((257, 1), 40000, dtype=torch.float64)
        layer = torch.nn.Linear(1536, 257, bias=False)
        rotation_requests: list[int] = []

        def reserve(cache_bytes: int, *, host_bytes_needed: int) -> None:
            if cache_bytes == 0:
                rotation_requests.append(host_bytes_needed)

        projection = self._load(layer, codes, scales, dtype=torch.float16, group_size=64, reserve=reserve)

        assert projection.weight is codes and projection.weight_scale is scales
        [admitted] = rotation_requests
        # The fp16 output and the fp32 Hadamard are live during a 32-row multiply that holds
        # the original fp32 coefficients, their promoted fp64 copy, and the fp64 product.
        assert admitted >= 257 * 1536 * 2 + 64 * 64 * 4 + 32 * 1536 * (4 + 8 + 8)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_rotation_preflight_admits_both_live_rotation_buffers(self, dtype: torch.dtype) -> None:
        rows, columns, group = 257, 512, 64
        codes = torch.zeros(rows, columns, dtype=torch.int8)
        codes[:, 0] = 2
        requests = []

        def reserve(cache_bytes: int, *, host_bytes_needed: int) -> None:
            if cache_bytes == 0:
                requests.append(host_bytes_needed)

        self._load(
            torch.nn.Linear(columns, rows, bias=False),
            codes,
            torch.tensor(4e37),
            dtype=dtype,
            group_size=group,
            reserve=reserve,
        )

        # The scaled weight, GEMM output and Hadamard are simultaneously live.
        [admitted] = requests
        if dtype is torch.bfloat16 and int8_convrot.sys.platform == "win32":
            # Windows keeps the BF16 scaled weight beside the two FP32 buffers.
            live_bytes = rows * columns * (2 + 4 + 4) + group * group * 4
        else:
            live_bytes = (2 * rows * columns + group * group) * dtype.itemsize
        # The estimate can keep one scalar scale alongside the larger rotation allocation.
        assert live_bytes <= admitted <= live_bytes + dtype.itemsize

    @pytest.mark.parametrize("rotated", [False, True], ids=["linear", "rotation"])
    def test_autocast_narrows_fp32_coefficients_after_scaling(self, rotated: bool) -> None:
        codes = torch.zeros(1, 16, dtype=torch.int8)
        scale = torch.tensor(3.4e38)
        marker = {"format": "int8_tensorwise", "convrot": rotated, "convrot_groupsize": 16}

        def load(autocast_dtype: torch.dtype | None) -> torch.nn.Module:
            model = torch.nn.Module()
            model.proj = torch.nn.Linear(16, 1, bias=False)
            swap_in_int8_linears(
                model,
                {"proj.weight": codes, "proj.weight_scale": scale},
                {"proj": marker},
                dtype=torch.float32,
                autocast_dtype=autocast_dtype,
            )
            return model.proj

        # The raw scale does not fit in BF16, but zero codes yield zero FP32 coefficients.
        assert load(torch.bfloat16).weight is codes
        codes[0, 0] = 1
        assert torch.isfinite(load(None)._dequantized_weight(torch.device("cpu"), torch.float32)).all()
        with pytest.raises(ValueError, match=r"'proj'.*non-finite scaled weights in torch.bfloat16"):
            load(torch.bfloat16)

    def test_autocast_rotation_checks_the_narrowed_coefficients_and_reserves_the_cast(self) -> None:
        codes = torch.tensor([[0, 1, 3, -3]], dtype=torch.int8).repeat(257, 32)
        marker = {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}
        requests: list[int] = []

        def reserve(cache_bytes: int, *, host_bytes_needed: int) -> None:
            assert cache_bytes == 0
            requests.append(host_bytes_needed)

        def load(scale: float) -> None:
            model = torch.nn.Module()
            model.proj = torch.nn.Linear(128, 257, bias=False)
            swap_in_int8_linears(
                model,
                {"proj.weight": codes, "proj.weight_scale": torch.tensor(scale)},
                {"proj": marker},
                dtype=torch.float32,
                autocast_dtype=torch.bfloat16,
                reserve=reserve,
            )

        # Each coefficient fits in BF16. Their aligned first-column sum rounds to infinity
        # only when the scaled coefficients are narrowed before the Hadamard.
        with pytest.raises(ValueError, match=r"'proj'.*finite torch.bfloat16.*after rotation"):
            load(9.70239487e37)
        requests.clear()
        load(9.65e37)
        [admitted] = requests
        # During the narrowing, the FP32 and BF16 coefficients coexist. Windows' promoted GEMM
        # additionally retains the BF16 coefficients beside its two FP32 operands.
        if int8_convrot.sys.platform == "win32":
            live_bytes = codes.numel() * (2 + 4 + 4) + 4 * 4 * 4
        else:
            live_bytes = codes.numel() * (4 + 2) + 4 * 4 * 2
        assert live_bytes <= admitted <= live_bytes + 4

    def test_windows_bf16_rotation_uses_the_arithmetic_validated_at_load(self, monkeypatch) -> None:
        monkeypatch.setattr(int8_convrot, "sys", SimpleNamespace(platform="win32"))
        rotate = int8_convrot._derotate_weight

        def require_fp32(weight: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
            assert weight.dtype is hadamard.dtype is torch.float32
            assert not torch.is_autocast_enabled("cpu")
            return rotate(weight, hadamard)

        monkeypatch.setattr(int8_convrot, "_derotate_weight", require_fp32)
        # A BF16 value exactly at half max doubles through the first Hadamard column.
        # Its next BF16 neighbor doubles beyond even the FP32 limit.
        limit = torch.tensor(torch.finfo(torch.bfloat16).max / 2, dtype=torch.bfloat16)
        overflow = torch.nextafter(limit, torch.tensor(float("inf"), dtype=torch.bfloat16))
        codes = torch.tensor([[1, 1, 1, -1]], dtype=torch.int8).repeat(257, 32)
        layer = self._load(
            torch.nn.Linear(128, 257, bias=False), codes, limit.float(), dtype=torch.bfloat16, group_size=4
        )
        with PeakDeviceBytes(torch.device("cpu")) as scratch, torch.autocast("cpu", dtype=torch.bfloat16):
            decoded = layer._dequantized_weight(torch.device("cpu"), torch.bfloat16)
        torch.testing.assert_close(
            decoded,
            torch.tensor([[torch.finfo(torch.bfloat16).max, 0, 0, 0]], dtype=torch.bfloat16).repeat(257, 32),
            rtol=0,
            atol=0,
        )
        assert scratch.peak <= layer.dequant_transient_bytes(torch.bfloat16)
        with pytest.raises(ValueError, match="finite.*after rotation"):
            self._load(
                torch.nn.Linear(128, 257, bias=False), codes, overflow.float(), dtype=torch.bfloat16, group_size=4
            )


class TestShapeOnlyInt8Loading:
    @staticmethod
    def _layer(packed: bool, *, device: str = "meta") -> torch.nn.Module:
        return torch.nn.Linear(4, 1, bias=False, device=device) if packed else torch.nn.Embedding(1, 4, device=device)

    @pytest.mark.parametrize("packed", [True, False], ids=["projection", "embedding"])
    @pytest.mark.parametrize("case", ["meta-weight", "meta-scale", "real-neighbor", "real-target"])
    def test_a_real_load_cannot_use_meta_weights_or_scales(self, packed: bool, case: str) -> None:
        model = torch.nn.Module()
        layer = self._layer(packed, device="cpu" if case == "real-target" else "meta")
        model.layer = layer
        weight_device = "cpu" if case == "meta-scale" else "meta"
        scale_device = "cpu" if case == "meta-weight" else "meta"
        sd = {
            "layer.weight": torch.ones((1, 4), dtype=torch.int8, device=weight_device),
            "layer.weight_scale": torch.ones((), device=scale_device),
        }
        if case == "real-neighbor":
            model.neighbor = self._layer(packed)
            sd["neighbor.weight"] = torch.ones((1, 4))
        marker = {"layer": {"format": "int8_tensorwise"}}

        with pytest.raises(ValueError, match=r"layer.*materialized weight and weight_scale"):
            if packed:
                swap_in_int8_linears(model, sd, marker)
            else:
                split_int8_convrot_layers(sd, marker, torch.float32, model=model)
        assert model.layer is layer

    @pytest.mark.parametrize("int4_embedding", [False, True], ids=["int8-embedding", "int4-embedding"])
    def test_a_stripped_model_stays_on_meta_through_install(self, int4_embedding: bool, monkeypatch) -> None:
        def fail_if_building_matrix(*_args, **_kwargs):
            pytest.fail("Shape-only install built a Hadamard matrix")

        monkeypatch.setattr(int8_convrot, "build_regular_hadamard", fail_if_building_matrix)
        model = torch.nn.Module()
        model.proj = self._layer(True)
        model.embed = self._layer(False)
        sd = {
            "proj.weight": torch.empty(1, 2, dtype=torch.int8, device="meta"),
            "proj.weight_scale": torch.empty(1, device="meta"),
            "embed.weight": torch.empty(1, 2 if int4_embedding else 4, dtype=torch.int8, device="meta"),
            "embed.weight_scale": torch.empty((), device="meta"),
        }
        markers = {
            "proj": {"format": "convrot_w4a4", "convrot_groupsize": 4},
            "embed": {
                "format": "int4_tensorwise" if int4_embedding else "int8_tensorwise",
                "convrot": True,
                "convrot_groupsize": 4,
            },
        }

        install_int8_convrot_layers(
            model, sd, markers, torch.float16, architecture="stripped", reserve=lambda *_args, **_kwargs: None
        )
        model.load_state_dict(sd, strict=True, assign=True)

        assert isinstance(model.proj, Int4ConvrotLinear)
        assert model.proj.weight.is_meta and model.proj.weight.shape == (1, 2)
        assert model.embed.weight.is_meta and model.embed.weight.shape == (1, 4)
        assert model.embed.weight.dtype is torch.float16

    def test_widening_int4_does_not_turn_a_mixed_load_into_shape_only(self) -> None:
        model = torch.nn.Module()
        model.embed = self._layer(False)
        model.proj = self._layer(True)
        sd = {
            "embed.weight": torch.empty(1, 2, dtype=torch.int8, device="meta"),
            "embed.weight_scale": torch.ones(()),
            "proj.weight": torch.empty(1, 4, dtype=torch.int8, device="meta"),
            "proj.weight_scale": torch.empty((), device="meta"),
        }
        markers = {"embed": {"format": "int4_tensorwise"}, "proj": {"format": "int8_tensorwise"}}
        with pytest.raises(ValueError, match=r"proj.*materialized weight and weight_scale"):
            split_int8_convrot_layers(sd, markers, torch.float32, model=model)

    def test_dense_install_still_requires_concrete_values(self) -> None:
        model = torch.nn.Module()
        model.layer = self._layer(True)
        sd = {
            "layer.weight": torch.empty(1, 4, dtype=torch.int8, device="meta"),
            "layer.weight_scale": torch.empty((), device="meta"),
        }
        with pytest.raises(ValueError, match=r"layer.*materialized weight and weight_scale"):
            split_int8_convrot_layers(
                sd, {"layer": {"format": "int8_tensorwise"}}, torch.float32, model=model, dense=True
            )

    @pytest.mark.parametrize("case", ["meta", "partial", "overflow"])
    def test_a_deferred_reader_must_materialize_and_validate_payloads(self, case: str) -> None:
        model = torch.nn.Module()
        layer = self._layer(True)
        model.layer = layer
        sd = {
            "layer.weight": torch.empty(1, 4, dtype=torch.int8, device="meta"),
            "layer.weight_scale": torch.empty((), device="meta"),
        }
        payload = {
            "layer.weight": torch.full((1, 4), 2, dtype=torch.int8),
            "layer.weight_scale": torch.tensor(3e38),
        }
        requests: list[int] = []

        def read(key: str) -> torch.Tensor:
            assert requests
            if case == "meta" or (case == "partial" and key.endswith("weight_scale")):
                return sd[key]
            return payload[key]

        error = r"reader did not materialize 'layer\.weight" if case in ("meta", "partial") else r"layer.*non-finite"
        with pytest.raises(ValueError, match=error):
            install_int8_convrot_layers(
                model,
                sd,
                {"layer": {"format": "int8_tensorwise"}},
                torch.float32,
                architecture="deferred",
                reserve=lambda cache_bytes, **_kwargs: requests.append(cache_bytes),
                read=read,
            )
        assert model.layer is layer


@pytest.mark.parametrize("query_fails", [False, True], ids=["too-small", "unavailable"])
def test_standalone_rotation_checks_host_headroom_before_allocating(query_fails: bool, monkeypatch) -> None:
    def host_headroom() -> int:
        if query_fails:
            raise OSError("headroom unavailable")
        return 0

    def fail_if_building_matrix(*_args, **_kwargs):
        pytest.fail("Rotation preflight allocated without host headroom")

    model = torch.nn.Module()
    original = torch.nn.Linear(4, 1, bias=False)
    model.proj = original
    sd = {"proj.weight": torch.tensor([[2, 0, 0, 0]], dtype=torch.int8), "proj.weight_scale": torch.tensor(40000.0)}
    marker = {"proj": {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4}}
    with monkeypatch.context() as limited:
        limited.setattr(MemoryManager, "host_memory_available", staticmethod(host_headroom))
        limited.setattr(int8_convrot, "build_regular_hadamard", fail_if_building_matrix)
        with pytest.raises(MemoryError, match=r"host memory.*INT8 layer 'proj'"):
            swap_in_int8_linears(model, sd, marker, dtype=torch.float16)
    assert model.proj is original

    monkeypatch.setattr(MemoryManager, "host_memory_available", staticmethod(lambda: 2**20))
    swap_in_int8_linears(model, sd, marker, dtype=torch.float16)
    assert isinstance(model.proj, Int8ConvrotLinear)
    assert model.proj.weight is sd["proj.weight"]


class TestTheSharedInstall:
    """`install_int8_convrot_layers` owns the order the five steps have to run in.

    Each loader used to write the sequence out by hand, and two of them wrote it out incompletely:
    Z-Image and the PiD decoder both skipped the foreign-scale check and would cast a mixed
    checkpoint's fp8 weights without their scales. The order is what these pin -- every step is
    individually covered above, and a partial sequence raises nothing at all.
    """

    @staticmethod
    def _model() -> torch.nn.Module:
        model = torch.nn.Module()
        model.keeps = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        model.widens = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        return model

    @staticmethod
    def _int8_layer(path: str) -> dict[str, torch.Tensor]:
        return {
            f"{path}.weight": torch.ones(4, CONVROT_GROUP_SIZE, dtype=torch.int8),
            f"{path}.weight_scale": torch.ones(4, 1),
        }

    @pytest.mark.parametrize("keep_fp8", [False, True], ids=["fold-fp8", "retain-fp8"])
    def test_mixed_plain_fp8_weight_obeys_retention_and_admission(self, keep_fp8: bool) -> None:
        model = self._model()
        raw_fp8 = torch.randn(4, CONVROT_GROUP_SIZE).to(torch.float8_e4m3fn)
        sd = {**self._int8_layer("keeps"), "widens.weight": raw_fp8}
        expected = predict_int8_cast_size(
            sd,
            torch.bfloat16,
            {"keeps": MARKER},
            model=model,
            keep_fp8=keep_fp8,
        )
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        surviving = install_int8_convrot_layers(
            model,
            sd,
            {"keeps": MARKER},
            torch.bfloat16,
            architecture="mixed FP8/int8",
            reserve=reserve,
            keep_fp8=keep_fp8,
        )

        assert set(surviving) == {"keeps"}
        assert isinstance(model.keeps, Int8ConvrotLinear)
        assert sd["widens.weight"].dtype is (torch.float8_e4m3fn if keep_fp8 else torch.bfloat16)
        assert asked[0][0] == expected

    @pytest.mark.parametrize("dense", [False, True], ids=["default", "dense"])
    def test_unrotated_tensorwise_int8_norm_decodes_a_vector(self, dense: bool) -> None:
        model = torch.nn.Module()
        model.norm = torch.nn.LayerNorm(16, bias=False)
        codes = torch.arange(-8, 8, dtype=torch.int8)
        sd = {"norm.weight": codes.clone(), "norm.weight_scale": torch.tensor(0.5)}
        marker = {"format": "int8_tensorwise", "convrot": False}

        install_int8_convrot_layers(
            model,
            sd,
            {"norm": marker},
            torch.float32,
            architecture="unrotated norm",
            reserve=lambda _bytes, **_kwargs: None,
            dense=dense,
        )

        assert sd["norm.weight"].dtype is torch.float32
        torch.testing.assert_close(sd["norm.weight"], codes.float() * 0.5)

    def test_empty_mapped_storage_collection_matches_owned_source_accounting(self) -> None:
        sd = {
            f"layer_{index}.{suffix}": tensor
            for index in range(3)
            for suffix, tensor in (
                ("weight", torch.empty(100, dtype=torch.int8)),
                ("weight_scale", torch.empty(100, dtype=torch.float32)),
            )
        }
        quantized = {f"layer_{index}": {"format": "int8_tensorwise"} for index in range(3)}

        owned = _predict_int8_dequant_peak(sd, quantized, {}, torch.float32, 3 * 500)
        empty_collection = _predict_int8_dequant_peak(
            sd, quantized, {}, torch.float32, 3 * 500, source_tensors_mapped=set()
        )

        assert empty_collection == owned

    @pytest.mark.parametrize("use_bool_mapping", [False, True])
    def test_mapped_packed_layer_reuses_source_without_host_demand(self, use_bool_mapping: bool) -> None:
        sd = self._int8_layer("keeps")
        mapped = {tensor.untyped_storage().data_ptr() for tensor in sd.values()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            self._model(),
            sd,
            {"keeps": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=reserve,
            source_tensors_mapped=True if use_bool_mapping else mapped,
        )

        codes = 4 * CONVROT_GROUP_SIZE
        scale = 4 * 4
        assert asked == [(codes + scale, {"host_bytes_needed": 0})]

    def test_mapped_unchanged_dense_tensor_does_not_add_host_demand(self) -> None:
        def host_bytes_needed(use_storage_ids: bool) -> int:
            model = self._model()
            model.dense = torch.nn.Linear(1024, 1024, bias=False, dtype=torch.bfloat16)
            sd = {
                **self._int8_layer("keeps"),
                "dense.weight": torch.empty(1024, 1024, dtype=torch.bfloat16),
            }
            mapped = {tensor.untyped_storage().data_ptr() for tensor in sd.values()}
            asked: list[tuple[int, dict[str, int]]] = []

            def reserve(bytes_needed: int, **kwargs: int) -> None:
                asked.append((bytes_needed, kwargs))

            install_int8_convrot_layers(
                model,
                sd,
                {"keeps": MARKER},
                torch.bfloat16,
                architecture="mixed-storage",
                reserve=reserve,
                source_tensors_mapped=mapped if use_storage_ids else True,
            )
            return asked[0][1]["host_bytes_needed"]

        assert host_bytes_needed(use_storage_ids=True) == host_bytes_needed(use_storage_ids=False) == 0

    def test_mixed_mapped_storage_releases_owned_sources_after_each_decode(self) -> None:
        sd = {
            f"layer_{index}.{suffix}": tensor
            for index in range(3)
            for suffix, tensor in (
                ("weight", torch.empty(100, dtype=torch.int8)),
                ("weight_scale", torch.empty(100, dtype=torch.float32)),
            )
        }
        quantized = {f"layer_{index}": {"format": "int8_tensorwise"} for index in range(3)}
        mapped = {sd["layer_0.weight"].untyped_storage().data_ptr()}

        peak = _predict_int8_dequant_peak(sd, quantized, {}, torch.float32, 3 * 500, source_tensors_mapped=mapped)

        assert peak == (3 * -100, 2300, 3 * 400)

    def test_a_foreign_scale_is_refused_before_a_single_byte_is_reserved(self) -> None:
        """The reservation is the expensive step -- it evicts other models to make room. A load that
        is about to be refused must not first ask the cache to free memory for it."""
        sd = {**self._int8_layer("keeps"), "widens.weight": torch.zeros(4, 4, dtype=torch.float8_e4m3fn)}
        sd["widens.weight_scale"] = torch.ones(())
        reserved: list[int] = []

        with pytest.raises(ValueError, match=r"widens\.weight_scale"):
            install_int8_convrot_layers(
                self._model(),
                sd,
                {"keeps": MARKER},
                torch.float32,
                architecture="Z-Image",
                reserve=lambda amount, **_kwargs: reserved.append(amount),
            )

        assert reserved == []

    def test_the_reservation_is_made_before_the_split_widens_anything(self) -> None:
        """A locked model cannot be evicted, so the first reservation has to already cover the peak.
        Reserving after the split lets its dequantized tensors land on an unreserved cache."""
        sd = {**self._int8_layer("keeps"), **self._int8_layer("widens")}
        widths: list[torch.dtype] = []

        install_int8_convrot_layers(
            self._model(),
            sd,
            {"keeps": MARKER, "widens": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=lambda _bytes, **_kwargs: widths.append(sd["widens.weight"].dtype),
            skip_patterns=("widens",),
        )

        assert widths == [torch.int8]
        # And the split did run afterwards, or the assertion above would pass vacuously.
        assert sd["widens.weight"].dtype is torch.float32

    def test_failed_ram_admission_stops_before_the_split_allocates(self) -> None:
        sd = {**self._int8_layer("keeps"), **self._int8_layer("widens")}
        model = self._model()

        with pytest.raises(MemoryError, match="host memory"):
            install_int8_convrot_layers(
                model,
                sd,
                {"keeps": MARKER, "widens": MARKER},
                torch.float32,
                architecture="Z-Image",
                reserve=lambda _bytes, **_kwargs: SimpleNamespace(ram_headroom_satisfied=False),
            )

        assert sd["widens.weight"].dtype is torch.int8
        assert type(model.widens) is torch.nn.Linear

    def test_only_the_surviving_layers_are_installed_and_returned(self) -> None:
        """A marker on a layer the split widened must not reach the swap: it would install an
        `Int8ConvrotLinear` over a weight that is no longer int8."""
        model = self._model()
        sd = {**self._int8_layer("keeps"), **self._int8_layer("widens")}

        surviving = install_int8_convrot_layers(
            model,
            sd,
            {"keeps": MARKER, "widens": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=lambda _bytes, **_kwargs: None,
            skip_patterns=("widens",),
        )

        assert set(surviving) == {"keeps"}
        assert isinstance(model.keeps, Int8ConvrotLinear)
        assert not isinstance(model.widens, Int8ConvrotLinear)

    def test_the_reservation_charges_int8_its_byte_and_adds_the_caller_s_own_bytes(self) -> None:
        """Krea-2 and Z-Image hold nvfp4 layers beside the int8 ones, so one reservation covers the
        whole load. Spelled out rather than recomputed with `predict_int8_cast_size`: an expectation
        derived from the implementation cannot notice the implementation charging the wrong width."""
        reserved: list[int] = []

        install_int8_convrot_layers(
            self._model(),
            self._int8_layer("keeps"),
            {"keeps": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=lambda amount, **_kwargs: reserved.append(amount),
            extra_reserved_bytes=4096,
        )

        # The layer stays int8, so it is charged one byte per code -- not float32's four -- plus its
        # float32 scale column, plus what the caller asked for on top.
        codes = 4 * CONVROT_GROUP_SIZE
        scale = 4 * 4
        assert reserved == [codes + scale + 4096]

    def test_dequantization_reserves_float32_intermediate_peak_as_host_demand(self) -> None:
        model = self._model()
        sd = self._int8_layer("widens")
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=reserve,
            skip_patterns=("widens",),
        )

        expected_output = 4 * CONVROT_GROUP_SIZE * torch.float32.itemsize
        expected_peak = 2 * expected_output
        assert asked == [(expected_output, {"host_bytes_needed": expected_peak + HADAMARD_BUILD_BYTES})]

    def test_one_dimensional_norm_weight_is_admitted_and_decoded(self) -> None:
        model = torch.nn.Module()
        model.norm = torch.nn.LayerNorm(4)
        sd = {"norm.weight": torch.ones(4, dtype=torch.int8), "norm.weight_scale": torch.ones(())}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"norm": {"format": "int8_tensorwise", "convrot": False}},
            torch.float32,
            architecture="test",
            reserve=reserve,
            skip_patterns=("norm",),
        )

        assert sd["norm.weight"].shape == (4,)
        assert sd["norm.weight"].dtype is torch.float32
        assert asked == [(16, {"host_bytes_needed": 32})]

    def test_long_one_dimensional_norm_does_not_use_matrix_chunking(self) -> None:
        length = DEQUANTIZE_ROWS_PER_PASS + 1
        model = torch.nn.Module()
        model.norm = torch.nn.LayerNorm(length)
        sd = {"norm.weight": torch.ones(length, dtype=torch.int8), "norm.weight_scale": torch.ones(())}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"norm": {"format": "int8_tensorwise", "convrot": False}},
            torch.float32,
            architecture="test",
            reserve=reserve,
            skip_patterns=("norm",),
        )

        output_bytes = length * torch.float32.itemsize
        assert asked == [(output_bytes, {"host_bytes_needed": 2 * output_bytes})]

    def test_higher_rank_scalar_scale_weight_is_admitted_and_decoded(self) -> None:
        model = torch.nn.Module()
        model.conv = torch.nn.Identity()
        sd = {"conv.weight": torch.ones(2, 3, 4, 5, dtype=torch.int8), "conv.weight_scale": torch.ones(())}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"conv": {"format": "int8_tensorwise", "convrot": False}},
            torch.float32,
            architecture="test",
            reserve=reserve,
            skip_patterns=("conv",),
        )

        assert sd["conv.weight"].shape == (2, 3, 4, 5)
        assert sd["conv.weight"].dtype is torch.float32
        assert asked == [(2 * 3 * 4 * 5 * 4, {"host_bytes_needed": 2 * 3 * 4 * 5 * 8})]

    def test_cast_estimator_drops_replaced_sources_before_the_next_cast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import invokeai.backend.quantization.int8_convrot as int8_module

        model = torch.nn.Module()
        sd = {"first.weight": torch.zeros(64), "second.weight": torch.zeros(64)}
        refs = {key: weakref.ref(value) for key, value in sd.items()}

        def cast_and_check(
            state_dict: dict[str, torch.Tensor], dtype: torch.dtype, quantized: dict, **kwargs: Any
        ) -> None:
            assert not kwargs.get("dense", False)
            state_dict["first.weight"] = state_dict["first.weight"].to(dtype)
            assert refs["first.weight"]() is None
            state_dict["second.weight"] = state_dict["second.weight"].to(dtype)

        monkeypatch.setattr(int8_module, "cast_unquantized", cast_and_check)
        install_int8_convrot_layers(
            model,
            sd,
            {},
            torch.bfloat16,
            architecture="test",
            reserve=lambda _bytes, **_kwargs: None,
        )

        assert refs["second.weight"]() is None

    def test_mixed_split_drops_int8_sources_before_dense_cast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import weakref

        import invokeai.backend.quantization.int8_convrot as int8_module

        model = self._model()
        sd = {**self._int8_layer("widens"), "dense.weight": torch.zeros(64)}
        refs = {key: weakref.ref(value) for key, value in sd.items()}
        original_cast = int8_module.cast_unquantized

        def cast_and_check(
            state_dict: dict[str, torch.Tensor], dtype: torch.dtype, quantized: dict, **kwargs: Any
        ) -> None:
            assert not kwargs.get("dense", False)
            assert refs["widens.weight"]() is None
            assert refs["widens.weight_scale"]() is None
            original_cast(state_dict, dtype, quantized, **kwargs)

        monkeypatch.setattr(int8_module, "cast_unquantized", cast_and_check)
        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="test",
            reserve=lambda _bytes, **_kwargs: None,
            skip_patterns=("widens",),
        )

    @pytest.mark.parametrize("extra_host_bytes", [0, 4096])
    def test_extra_nvfp4_cache_target_does_not_imply_host_demand(self, extra_host_bytes: int) -> None:
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            self._model(),
            self._int8_layer("keeps"),
            {"keeps": MARKER},
            torch.float32,
            architecture="Krea-2",
            reserve=reserve,
            extra_reserved_bytes=4096,
            extra_host_bytes=extra_host_bytes,
        )

        assert asked == [(4096 + 4 * CONVROT_GROUP_SIZE + 4 * 4, {"host_bytes_needed": extra_host_bytes})]

    def test_multiple_dequantizations_charge_cumulative_growth(self) -> None:
        model = self._model()
        model.second = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        sd = {**self._int8_layer("widens"), **self._int8_layer("second")}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER, "second": MARKER},
            torch.float32,
            architecture="Z-Image",
            reserve=reserve,
            skip_patterns=("widens", "second"),
        )

        final_bytes = 2 * 4 * CONVROT_GROUP_SIZE * torch.float32.itemsize
        intermediate_peak = 2 * 4 * CONVROT_GROUP_SIZE * torch.float32.itemsize
        net_growth_before_second = 4 * CONVROT_GROUP_SIZE * 4 - 4 * CONVROT_GROUP_SIZE - 4 * 4
        expected_host = intermediate_peak + net_growth_before_second
        assert asked == [(final_bytes, {"host_bytes_needed": expected_host + HADAMARD_BUILD_BYTES})]

    def test_mapped_sources_charge_all_decoded_outputs_and_dense_cast(self) -> None:
        model = self._model()
        model.second = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        model.third = torch.nn.Linear(CONVROT_GROUP_SIZE, 4, bias=False)
        dense_elements = 4096
        sd = {
            **self._int8_layer("widens"),
            **self._int8_layer("second"),
            **self._int8_layer("third"),
            "dense.weight": torch.zeros(dense_elements, dtype=torch.float32),
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER, "second": MARKER, "third": MARKER},
            torch.bfloat16,
            architecture="FLUX.3",
            reserve=reserve,
            skip_patterns=("widens", "second", "third"),
            source_tensors_mapped=True,
            extra_host_bytes=2048,
        )

        output_bytes = 4 * CONVROT_GROUP_SIZE * torch.bfloat16.itemsize
        decoded_outputs = 3 * output_bytes
        decode_scratch = 2 * 4 * CONVROT_GROUP_SIZE * torch.float32.itemsize
        dense_cast = dense_elements * torch.bfloat16.itemsize
        expected_host = max(2 * output_bytes + decode_scratch, decoded_outputs + dense_cast + 2048)
        assert asked == [(decoded_outputs + dense_cast, {"host_bytes_needed": expected_host + HADAMARD_BUILD_BYTES})]

    def test_mixed_mapped_sources_keep_mapped_decode_output_in_cast_peak(self) -> None:
        """A mapped decode and an owned decode share one admission; mapped source bytes are not an owned baseline."""
        model = self._model()
        model.dense = torch.nn.Linear(100_000, 1, bias=False)
        sd = {
            **self._int8_layer("keeps"),
            **self._int8_layer("widens"),
            "dense.weight": torch.ones(1, 100_000, dtype=torch.float32),
        }
        mapped_storage_ids = {
            sd["keeps.weight"].untyped_storage().data_ptr(),
            sd["keeps.weight_scale"].untyped_storage().data_ptr(),
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"keeps": MARKER, "widens": MARKER},
            torch.bfloat16,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("keeps", "widens"),
            source_tensors_mapped=mapped_storage_ids,
        )

        # Anonymous input is the owned widens payload (1040 B) plus dense fp32 (400000 B). The mapped
        # keeps decode contributes 2048 B to the live output, so the dense cast peak needs 203056 B headroom.
        assert asked == [(204096, {"host_bytes_needed": 203056 + HADAMARD_BUILD_BYTES})]

    def test_mapped_int8_weight_with_owned_scale_keeps_scale_in_decode_peak(self) -> None:
        model = self._model()
        sd = self._int8_layer("widens")
        mapped_storage_ids = {sd["widens.weight"].untyped_storage().data_ptr()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.float32,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
        )

        # The mapped code bytes are reclaimable, but the owned scale remains live throughout decode.
        assert asked == [(4 * CONVROT_GROUP_SIZE * 4, {"host_bytes_needed": 9216 + HADAMARD_BUILD_BYTES})]

    def test_owned_int8_weight_with_mapped_scale_keeps_mapped_sidecar_in_decode_peak(self) -> None:
        model = self._model()
        sd = self._int8_layer("widens")
        mapped_storage_ids = {sd["widens.weight_scale"].untyped_storage().data_ptr()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.float32,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
        )

        # The mapped scale remains resident while the owned int8 weight is decoded.
        assert asked == [(4 * CONVROT_GROUP_SIZE * 4, {"host_bytes_needed": 8208 + HADAMARD_BUILD_BYTES})]

    def test_owned_int8_source_is_released_before_dense_cast(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import weakref

        import invokeai.backend.quantization.int8_convrot as int8_module

        model = self._model()
        model.dense = torch.nn.Linear(100_000, 1, bias=False)
        sd = {**self._int8_layer("widens"), "dense.weight": torch.ones(1, 100_000, dtype=torch.float32)}
        # Leave the owned weight last; the accounting loop must not retain its local reference.
        sd["widens.weight"] = sd.pop("widens.weight")
        source_ref = weakref.ref(sd["widens.weight"])
        mapped_storage_ids = {sd["widens.weight_scale"].untyped_storage().data_ptr()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        original_cast = int8_module.cast_unquantized

        def cast_and_check(
            state_dict: dict[str, torch.Tensor], dtype: torch.dtype, quantized: dict, **kwargs: Any
        ) -> None:
            assert not kwargs.get("dense", False)
            assert source_ref() is None
            original_cast(state_dict, dtype, quantized, **kwargs)

        monkeypatch.setattr(int8_module, "cast_unquantized", cast_and_check)

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
        )

        # Dense cast and int8 decode overlap; the mapped scale is still live in the output phase.
        assert asked == [(202_048, {"host_bytes_needed": 201_024 + HADAMARD_BUILD_BYTES})]

    def test_mapped_decode_keeps_follow_on_install_outputs_live(self) -> None:
        model = self._model()
        sd = self._int8_layer("widens")
        mapped_storage_ids = {tensor.untyped_storage().data_ptr() for tensor in sd.values()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
            extra_host_bytes=100_000,
        )

        # The decoded bf16 output remains live while the next quantized family installs its payloads.
        assert asked == [(2_048, {"host_bytes_needed": 102_048 + HADAMARD_BUILD_BYTES})]

    def test_dense_cast_outputs_overlap_follow_on_install(self) -> None:
        model = self._model()
        model.dense = torch.nn.Linear(100_000, 1, bias=False)
        sd = {**self._int8_layer("widens"), "dense.weight": torch.ones(1, 100_000, dtype=torch.float32)}
        mapped_storage_ids = {sd["widens.weight_scale"].untyped_storage().data_ptr()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
            extra_host_bytes=100_000,
        )

        # The owned dense source is released before the follow-on phase; the earlier cast peak still dominates.
        assert asked == [(202_048, {"host_bytes_needed": 201_024 + HADAMARD_BUILD_BYTES})]

    def test_mapped_dense_cast_output_overlaps_follow_on_install(self) -> None:
        model = self._model()
        model.dense = torch.nn.Linear(100_000, 1, bias=False)
        sd = {**self._int8_layer("widens"), "dense.weight": torch.ones(1, 100_000, dtype=torch.float32)}
        mapped_storage_ids = {tensor.untyped_storage().data_ptr() for tensor in sd.values()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
            extra_host_bytes=100_000,
        )

        # Mapped dense input is reclaimable, so its private bf16 output remains live with decode output and scratch.
        assert asked == [(202_048, {"host_bytes_needed": 302_048 + HADAMARD_BUILD_BYTES})]

    def test_mapped_decode_peak_keeps_owned_dense_sources_live(self) -> None:
        """Mapped int8 decode scratch is additional to unrelated pread tensors still held by the state dict."""
        model = self._model()
        model.dense = torch.nn.Linear(CONVROT_GROUP_SIZE * 16, 1, bias=False)
        sd = {**self._int8_layer("widens"), "dense.weight": torch.ones(1, CONVROT_GROUP_SIZE * 16)}
        mapped_storage_ids = {
            sd["widens.weight"].untyped_storage().data_ptr(),
            sd["widens.weight_scale"].untyped_storage().data_ptr(),
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.float32,
            architecture="mixed-storage",
            reserve=reserve,
            skip_patterns=("widens",),
            source_tensors_mapped=mapped_storage_ids,
        )

        # The dense fp32 source remains live while the mapped layer allocates its 8192-byte fp32 decode peak.
        assert asked == [
            (
                4 * CONVROT_GROUP_SIZE * 4 + 16 * CONVROT_GROUP_SIZE * 4,
                {"host_bytes_needed": 8192 + HADAMARD_BUILD_BYTES},
            )
        ]

    def test_a_mixed_int8_and_int4_file_installs_each_layer_in_its_own_storage(self) -> None:
        """The published int4 builds are all mixed: some layers int8, the sensitive ones kept wider. Each layer is
        installed as its marker declares and charged as stored -- half a byte per weight for the packed one."""
        model = self._model()
        int4 = quantize_convrot_int4(torch.randn(4, CONVROT_GROUP_SIZE))
        sd = {**self._int8_layer("keeps"), "widens.weight": int4.packed, "widens.weight_scale": int4.scale}
        reserved: list[int] = []

        install_int8_convrot_layers(
            model,
            sd,
            {"keeps": MARKER, "widens": convrot_w4a4_marker()},
            torch.float32,
            architecture="Krea-2",
            reserve=lambda amount, **_kwargs: reserved.append(amount),
        )

        assert type(model.keeps) is Int8ConvrotLinear and type(model.widens) is Int4ConvrotLinear
        int8_layer = 4 * CONVROT_GROUP_SIZE + 4 * 4
        int4_layer = 4 * CONVROT_GROUP_SIZE // 2 + 4 * 4
        assert reserved == [int8_layer + int4_layer]

    def test_an_int4_layer_the_split_widens_is_charged_and_decoded_at_its_unpacked_size(self) -> None:
        """Its payload holds half the elements it decodes to, so a prediction from the stored element count comes
        up short by exactly half of what the split allocates."""
        model = self._model()
        int4 = quantize_convrot_int4(torch.randn(4, CONVROT_GROUP_SIZE))
        sd = {"widens.weight": int4.packed, "widens.weight_scale": int4.scale}
        reserved: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            reserved.append((bytes_needed, kwargs))

        surviving = install_int8_convrot_layers(
            model,
            sd,
            {"widens": int4_tensorwise_marker()},
            torch.float32,
            architecture="Krea-2",
            reserve=reserve,
            skip_patterns=("widens",),
        )

        assert surviving == {}
        expected_output = 4 * CONVROT_GROUP_SIZE * 4
        assert reserved == [(expected_output, {"host_bytes_needed": 3 * expected_output + HADAMARD_BUILD_BYTES})]
        assert torch.allclose(sd["widens.weight"], int4.dequantized, atol=1e-5)

    @pytest.mark.parametrize(
        ("marker", "expected_multiplier"),
        [(int4_tensorwise_marker(), 6), (int4_tensorwise_marker(convrot=False), 5)],
        ids=["convrot", "unrotated"],
    )
    def test_packed_int4_non_fp32_output_keeps_unpack_storage_in_the_peak(
        self, marker: dict[str, Any], expected_multiplier: int
    ) -> None:
        model = self._model()
        int4 = quantize_convrot_int4(torch.randn(4, CONVROT_GROUP_SIZE))
        sd = {"widens.weight": int4.packed, "widens.weight_scale": int4.scale}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": marker},
            torch.bfloat16,
            architecture="Krea-2",
            reserve=reserve,
            skip_patterns=("widens",),
        )

        output_bytes = 4 * CONVROT_GROUP_SIZE * torch.bfloat16.itemsize
        expected_host = expected_multiplier * output_bytes + (HADAMARD_BUILD_BYTES if marker["convrot"] else 0)
        assert asked == [(output_bytes, {"host_bytes_needed": expected_host})]

    def test_tall_int8_decode_charges_full_result_plus_one_chunk_scratch(self) -> None:
        rows = DEQUANTIZE_ROWS_PER_PASS + 1
        columns = CONVROT_GROUP_SIZE
        model = torch.nn.Module()
        model.widens = torch.nn.Linear(columns, rows, bias=False)
        sd = {
            "widens.weight": torch.ones(rows, columns, dtype=torch.int8),
            "widens.weight_scale": torch.ones(rows, 1),
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"widens": MARKER},
            torch.bfloat16,
            architecture="Z-Image",
            reserve=reserve,
            skip_patterns=("widens",),
        )

        full_output = rows * columns * torch.bfloat16.itemsize
        chunk_float = DEQUANTIZE_ROWS_PER_PASS * columns * torch.float32.itemsize
        assert asked == [(full_output, {"host_bytes_needed": full_output + 2 * chunk_float + HADAMARD_BUILD_BYTES})]

    def test_a_header_read_never_holds_more_than_the_reservation(self) -> None:
        """A loader that hands over the file's header has each payload read after the reservation, which charges a
        dense tensor at the compute width. Reading an fp32 file's dense tensors first and casting them afterwards held
        twice that, so each is cast as it arrives; the int8 payload and its scale still arrive as stored."""
        width = CONVROT_GROUP_SIZE
        model = self._model()
        model.dense = torch.nn.Linear(width, width)
        stored = {
            **self._int8_layer("keeps"),
            "dense.weight": torch.randn(width, width),
            "dense.bias": torch.randn(width),
        }
        sd = {key: tensor.to("meta") for key, tensor in stored.items()}
        reserved: list[int] = []
        held: list[int] = []
        # Every payload handed out, so one the install still references outside `sd` counts as held too.
        handed_out: list[weakref.ref[torch.Tensor]] = []

        def held_bytes() -> int:
            alive = {id(t): t for t in sd.values() if not t.is_meta}
            alive.update({id(t): t for t in (ref() for ref in handed_out) if t is not None})
            return sum(tensor.nelement() * tensor.element_size() for tensor in alive.values())

        def read(key: str) -> torch.Tensor:
            held.append(held_bytes())
            payload = stored[key].clone()
            handed_out.append(weakref.ref(payload))
            return payload

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            reserved.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {"keeps": MARKER},
            torch.bfloat16,
            architecture="Wan 2.2",
            reserve=reserve,
            read=read,
        )
        held.append(held_bytes())

        # Spelled out: int8 codes and their float32 scale as stored, the dense tensors at bf16's two bytes.
        expected = 4 * width + 4 * 4 + (width * width + width) * 2
        expected_host = 4 * width + 4 * 4 + width * width * 4 + width * width * 2
        assert reserved == [(expected, {"host_bytes_needed": expected_host})]
        assert max(held) <= reserved[0][0]
        assert sd["dense.weight"].dtype is torch.bfloat16 and sd["dense.bias"].dtype is torch.bfloat16
        assert sd["keeps.weight"].dtype is torch.int8 and sd["keeps.weight_scale"].dtype is torch.float32
        assert torch.equal(sd["dense.weight"], stored["dense.weight"].to(torch.bfloat16))

    def test_same_dtype_header_read_charges_one_resident_tensor(self) -> None:
        model = self._model()
        stored = {"dense.weight": torch.randn(4, 4)}
        sd = {key: tensor.to("meta") for key, tensor in stored.items()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        install_int8_convrot_layers(
            model,
            sd,
            {},
            torch.float32,
            architecture="test",
            reserve=reserve,
            read=lambda key: stored[key].clone(),
        )

        assert asked == [(64, {"host_bytes_needed": 64})]


def test_read_comfy_quant_markers_reads_a_marker_off_a_file(tmp_path) -> None:
    """The scheme, from the file rather than from a state dict.

    Two callers need it that way: a loader deciding whether to commit to a ~20 GiB read, and model
    identification, whose state dict is on the meta device and therefore has no bytes to parse.
    Unrelated tensors are not reported, and a weight without a marker contributes nothing.
    """
    marker_json = b'{"format": "fp8_scaled", "convrot": false}'
    path = tmp_path / "tiny.safetensors"
    save_file(
        {
            "blocks.0.mlp.fc2.weight": torch.zeros(2, 2),
            "blocks.0.mlp.fc2.comfy_quant": torch.frombuffer(marker_json, dtype=torch.uint8).clone(),
            "unrelated.weight": torch.zeros(1),
        },
        str(path),
    )

    markers = read_comfy_quant_markers(path)
    assert markers == {"blocks.0.mlp.fc2": {"format": "fp8_scaled", "convrot": False}}

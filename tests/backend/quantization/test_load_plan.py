"""`reserve_for_load` asks for what the whole load is holding, not for half of it.

The reservation a seam makes has to cover what the load is holding. It used to be assembled at each
seam -- fourteen `predict_cast_state_dict_size` call sites and seven `predict_nvfp4_install_size`
ones -- and the term nobody could add was the side channel, because `extract_fp8_scaled_layers` pops
it out of the state dict that every prediction walks.

Each cell below isolates one term by making the others zero, so a total that came out right through
two compensating errors would still fail somewhere. The one thing not asserted here is the wiring:
whether a given loader passes the right mappings is pinned at the seams, in
`test_ideogram4_checkpoint_loader.py` and `test_qwen_image_nvfp4_loader.py`.
"""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from invokeai.backend.quantization.fp8_scaled import (
    extract_fp8_scaled_layers,
    fold_transient_bytes,
    predict_cast_state_dict_size,
)
from invokeai.backend.quantization.load_plan import reserve_for_load, side_channel_bytes
from invokeai.backend.quantization.nvfp4 import NVFP4Linear, pop_nvfp4_layers, predict_nvfp4_install_host_size
from tests.fixtures.quantized_payloads import mxfp8_marker, mxfp8_tensors, nvfp4_signed_tensors, quantize_scaled_fp8


def _linear_model(in_features: int, out_features: int) -> torch.nn.Module:
    model = torch.nn.Module()
    model.add_module("lin", torch.nn.Linear(in_features, out_features, bias=False))
    return model


def _asked() -> tuple[list[int], object]:
    """A `reserve` callable and the list it records into."""
    asked: list[int] = []

    def reserve(cache_bytes: int, *, host_bytes_needed: int) -> None:
        asked.append(cache_bytes)

    return asked, reserve


class TestTheSideChannelIsCounted:
    """The term the state dict cannot report, because it is no longer in the state dict."""

    def test_a_decoded_mx_grid_is_inside_the_reservation(self) -> None:
        """The finding this module was written for.

        `decode_mx_block_scales` replaces the stored `uint8` grid with a float32 one four times the
        size, inside the extraction that runs before the reservation. Measured on the released 12.6
        GiB Krea-2 build that is 1.455 GiB across 256 layers; here it is 32768 bytes beside a 524288
        byte weight, and the reservation is their sum.
        """
        exponents = (torch.arange(512 * 16, dtype=torch.int64).reshape(512, 16) % 8) + 124
        tensors, _expected = mxfp8_tensors("lin", exponents)
        sd = dict(tensors)
        model = _linear_model(16 * 32, 512)
        layers = extract_fp8_scaled_layers(sd, layer_hints={"lin": mxfp8_marker()})
        grid = layers["lin"].weight_scale
        asked, reserve = _asked()

        needed = reserve_for_load(
            reserve, sd, torch.bfloat16, keep_fp8=True, model=model, fp8_layers=layers, nvfp4_payloads={}
        )

        assert "lin.weight_scale" not in sd
        assert grid.dtype is torch.float32
        assert needed == sd["lin.weight"].nelement() * 2 + grid.nelement() * grid.element_size()
        assert asked == [needed]

    def test_a_per_tensor_scale_is_counted_too(self) -> None:
        """Four bytes, counted for the same reason. A reservation that special-cased MXFP8 would be
        answering about one scheme rather than about the mapping it was handed."""
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        layers = extract_fp8_scaled_layers({"lin.weight": payload.codes, "lin.weight_scale": payload.scale})

        # The magnitude only. What the total does with it is `TestKeepFp8IsCarried`'s subject, on
        # this same fixture, so asserting it here as well would be the same cell twice.
        assert side_channel_bytes(layers) == payload.scale.nelement() * payload.scale.element_size()

    def test_an_activation_scale_is_counted_beside_its_weight_scale(self) -> None:
        """Encoder builds ship both halves, and both are resident from extraction onward."""
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        layers = extract_fp8_scaled_layers(
            {
                "lin.weight": payload.codes,
                "lin.weight_scale": payload.scale,
                "lin.input_scale": torch.tensor(0.5),
            }
        )

        assert layers["lin"].input_scale is not None
        assert side_channel_bytes(layers) == payload.scale.nelement() * payload.scale.element_size() + 4

    def test_a_scale_the_producer_did_not_ship_costs_nothing_and_nothing_else_is_absorbed(self) -> None:
        """`None` is the one absence charged as zero -- an uncalibrated `input_scale` is dropped by
        `_usable_input_scale` and really is not held. Anything else without the tensor interface has
        to raise, because a silent zero is the failure this module removes."""
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        layers = extract_fp8_scaled_layers(
            {"lin.weight": payload.codes, "lin.weight_scale": payload.scale, "lin.input_scale": torch.tensor(1.0)}
        )

        assert layers["lin"].input_scale is None
        assert side_channel_bytes(layers) == payload.scale.nelement() * payload.scale.element_size()

        layers["lin"].weight_scale = 0.25  # a float, not a tensor
        with pytest.raises(AttributeError):
            side_channel_bytes(layers)


class TestTheDictAndThePayloads:
    def test_reservation_requires_the_host_memory_keyword(self) -> None:
        with pytest.raises(TypeError, match="host_bytes_needed"):
            reserve_for_load(
                lambda _cache_bytes: None,
                {"weight": torch.zeros(4, dtype=torch.float32)},
                torch.bfloat16,
                keep_fp8=False,
                model=None,
                fp8_layers={},
                nvfp4_payloads={},
            )

    def test_mapped_multiple_fp8_sources_charge_the_full_new_output(self) -> None:
        sd = {f"weight_{index}": torch.zeros(1024, dtype=torch.float8_e4m3fn) for index in range(4)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        output_bytes = 4 * 1024 * torch.bfloat16.itemsize
        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=None,
            fp8_layers={},
            nvfp4_payloads={},
            source_tensors_mapped=True,
        )

        assert needed == output_bytes
        assert asked == [(needed, {"host_bytes_needed": output_bytes})]

    def test_mapped_same_dtype_sources_need_no_new_host_allocation(self) -> None:
        sd = {f"weight_{index}": torch.zeros(1024, dtype=torch.bfloat16) for index in range(4)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=None,
            fp8_layers={},
            nvfp4_payloads={},
            source_tensors_mapped=True,
        )

        assert needed == 4 * 1024 * torch.bfloat16.itemsize
        assert asked == [(needed, {"host_bytes_needed": 0})]

    def test_mapped_mixed_sources_charge_only_cast_destinations(self) -> None:
        sd = {
            **{f"fp8_{index}": torch.zeros(1024, dtype=torch.float8_e4m3fn) for index in range(2)},
            **{f"bf16_{index}": torch.zeros(1024, dtype=torch.bfloat16) for index in range(2)},
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=None,
            fp8_layers={},
            nvfp4_payloads={},
            source_tensors_mapped=True,
        )

        assert needed == 4 * 1024 * torch.bfloat16.itemsize
        assert asked == [(needed, {"host_bytes_needed": 2 * 1024 * torch.bfloat16.itemsize})]

    def test_mapped_cast_output_stays_live_through_nvfp4_install(self) -> None:
        mapped = torch.zeros(1024, dtype=torch.float16)
        sd = {"mapped": mapped, "owned": torch.zeros(1, dtype=torch.float32)}
        tensors, _ = nvfp4_signed_tensors("lin", torch.ones(128, 64, dtype=torch.bool))
        sd.update(tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        model = _linear_model(64, 128)
        mapped_storage_ids = {mapped.untyped_storage().data_ptr()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=False,
            model=model,
            fp8_layers={},
            nvfp4_payloads=payloads,
            skip_patterns=("lin",),
            source_tensors_mapped=mapped_storage_ids,
        )

        assert needed == 1024 * torch.float32.itemsize + torch.float32.itemsize + 128 * 64 * torch.float32.itemsize
        # The widened mapped source stays live through the install, beside the decode's peak: the decoded
        # weight, the FP32 block-scale grid (four bytes per 16-element block), and the decode's one-chunk
        # scratch -- an int32 byte index (two per element) beside FP32 E2M1 values (four per element). The
        # layer is one 128-row chunk, so the scratch covers the whole layer.
        decoded_peak = 128 * 64 * torch.float32.itemsize + (128 * 64 // 16) * 4 + 128 * 64 * (2 + 4)
        assert asked == [(needed, {"host_bytes_needed": 1024 * torch.float32.itemsize + decoded_peak})]

    def test_mapped_fp8_sources_are_not_credited_as_reclaimed_host_bytes(self) -> None:
        """File-backed source pages remain reclaimable in the live-RAM sample while the widened output is live."""
        sd = {"lin.weight": torch.zeros((4, 8), dtype=torch.float8_e4m3fn)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=_linear_model(8, 4),
            fp8_layers={},
            nvfp4_payloads={},
            source_tensors_mapped=True,
        )

        assert needed == 4 * 8 * torch.bfloat16.itemsize
        assert asked == [(needed, {"host_bytes_needed": needed})]

    def test_packed_nvfp4_payload_has_no_additional_host_demand(self) -> None:
        tensors, _ = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=False,
            model=_linear_model(64, 128),
            fp8_layers={},
            nvfp4_payloads=payloads,
        )

        assert asked == [(needed, {"host_bytes_needed": 0})]

    @pytest.mark.parametrize("use_bool_mapping", [False, True])
    def test_mapped_packed_nvfp4_payload_reuses_source_without_host_demand(self, use_bool_mapping: bool) -> None:
        tensors, _ = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        mapped = {
            tensor.untyped_storage().data_ptr()
            for tensor in (
                payloads["lin"].weight,
                payloads["lin"].weight_scale,
                payloads["lin"].weight_scale_2,
            )
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=False,
            model=_linear_model(64, 128),
            fp8_layers={},
            nvfp4_payloads=payloads,
            source_tensors_mapped=True if use_bool_mapping else mapped,
        )

        assert asked == [(needed, {"host_bytes_needed": 0})]

    def test_modelopt_nvfp4_relayout_is_admitted_before_packed_install(self) -> None:
        tensors, _ = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        payloads = {path: replace(payload, modelopt_layout=True) for path, payload in payloads.items()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=False,
            model=_linear_model(64, 128),
            fp8_layers={},
            nvfp4_payloads=payloads,
        )

        payload = payloads["lin"]
        expected = max(3 * payload.weight.nbytes, payload.weight.nbytes + payload.weight_scale.nbytes)
        assert asked == [(needed, {"host_bytes_needed": expected})]

    def test_modelopt_relayout_is_added_after_positive_cast_growth(self) -> None:
        tensors, _ = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = {"dense.weight": torch.zeros(2048, dtype=torch.float16), **tensors}
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        payloads = {path: replace(payload, modelopt_layout=True) for path, payload in payloads.items()}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=False,
            model=_linear_model(64, 128),
            fp8_layers={},
            nvfp4_payloads=payloads,
        )

        payload = payloads["lin"]
        relayout_peak = max(3 * payload.weight.nbytes, payload.weight.nbytes + payload.weight_scale.nbytes)
        cast_growth = 2048 * (torch.float32.itemsize - torch.float16.itemsize)
        assert asked == [(needed, {"host_bytes_needed": cast_growth + relayout_peak})]

    def test_mapped_modelopt_layers_charge_all_relayout_copies_during_decode(self) -> None:
        """Independent mapped payloads remain held while a skipped layer is decoded during install."""
        payload_tensors = {
            path: nvfp4_signed_tensors(path, torch.ones(128, 64, dtype=torch.bool))[0]
            for path in ("packed_a", "packed_b", "decoded")
        }
        sd = {key: tensor for tensors in payload_tensors.values() for key, tensor in tensors.items()}
        payloads = pop_nvfp4_layers(sd, {path: {"format": "nvfp4"} for path in payload_tensors})
        # Install both packed layers before decoding the last so their re-laid copies are still live.
        payloads = {path: replace(payloads[path], modelopt_layout=True) for path in payload_tensors}
        model = torch.nn.Module()
        for path in payload_tensors:
            model.add_module(path, torch.nn.Linear(64, 128, bias=False))
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=model,
            fp8_layers={},
            nvfp4_payloads=payloads,
            skip_patterns=("decoded",),
            source_tensors_mapped=True,
        )

        payload_bytes = sum(payload.weight.nbytes + payload.weight_scale.nbytes for payload in payloads.values())
        relayout_peak = 0
        completed = 0
        for payload in payloads.values():
            relayout_peak = max(
                relayout_peak,
                completed + 3 * payload.weight.nbytes,
                completed + payload.weight.nbytes + payload.weight_scale.nbytes,
            )
            completed += payload.weight.nbytes + payload.weight_scale.nbytes
        decoded = payloads["decoded"]
        decode_transient = NVFP4Linear(
            decoded.weight, decoded.weight_scale, decoded.weight_scale_2
        ).dequant_transient_bytes(torch.bfloat16)
        install_peak = payload_bytes + decode_transient
        source_bytes = sum(tensor.nbytes for tensor in sd.values()) + sum(
            payload.nbytes() for payload in payloads.values()
        )
        expected = max(0, needed - source_bytes, relayout_peak, install_peak)
        assert install_peak > relayout_peak
        assert asked == [(needed, {"host_bytes_needed": expected})]

    def test_released_fp8_grid_is_not_charged_again_with_decoded_nvfp4(self) -> None:
        exponents = (torch.arange(512 * 16, dtype=torch.int64).reshape(512, 16) % 8) + 124
        fp8_tensors, _ = mxfp8_tensors("lin", exponents)
        nv_tensors, _ = nvfp4_signed_tensors("decoded", torch.randint(0, 2, (1024, 512), dtype=torch.bool))
        sd = {**fp8_tensors, **nv_tensors}
        payloads = pop_nvfp4_layers(sd, {"decoded": {"format": "nvfp4"}})
        layers = extract_fp8_scaled_layers(sd, layer_hints={"lin": mxfp8_marker()})
        model = torch.nn.Module()
        model.lin = torch.nn.Linear(512, 512, bias=False)
        model.decoded = torch.nn.Linear(512, 1024, bias=False)
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=model,
            fp8_layers=layers,
            nvfp4_payloads=payloads,
            skip_patterns=("decoded",),
        )

        source_sd_bytes = sd["lin.weight"].nbytes
        target_sd_bytes = sd["lin.weight"].nelement() * torch.bfloat16.itemsize
        released_scale_bytes = layers["lin"].weight_scale.nbytes
        fold_peak = target_sd_bytes + fold_transient_bytes(sd["lin.weight"], layers["lin"].weight_scale)
        nvfp4_peak = predict_nvfp4_install_host_size(model, payloads, torch.bfloat16, ("decoded",))
        expected = max(
            0,
            needed - (source_sd_bytes + side_channel_bytes(layers) + sum(p.nbytes() for p in payloads.values())),
            fold_peak,
            target_sd_bytes - source_sd_bytes - released_scale_bytes + nvfp4_peak,
        )
        assert asked == [(needed, {"host_bytes_needed": expected})]

    def test_retained_fp8_scale_is_not_credited_again_with_decoded_nvfp4(self) -> None:
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        nv_tensors, _ = nvfp4_signed_tensors("decoded", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = {"lin.weight": payload.codes, "lin.weight_scale": payload.scale, **nv_tensors}
        payloads = pop_nvfp4_layers(sd, {"decoded": {"format": "nvfp4"}})
        layers = extract_fp8_scaled_layers(sd)
        model = torch.nn.Module()
        model.lin = torch.nn.Linear(8, 4, bias=False)
        model.decoded = torch.nn.Linear(64, 128, bias=False)
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=True,
            model=model,
            fp8_layers=layers,
            nvfp4_payloads=payloads,
            skip_patterns=("decoded",),
        )

        expected = predict_nvfp4_install_host_size(model, payloads, torch.float32, ("decoded",))
        assert layers["lin"].weight_scale is not None
        assert asked == [(needed, {"host_bytes_needed": expected})]

    def test_scaled_fp8_that_cannot_stay_packed_counts_its_dequantized_output(self) -> None:
        exponents = (torch.arange(512 * 16, dtype=torch.int64).reshape(512, 16) % 8) + 124
        tensors, _expected = mxfp8_tensors("lin", exponents)
        sd = dict(tensors)
        layers = extract_fp8_scaled_layers(sd, layer_hints={"lin": mxfp8_marker()})
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=True,
            model=_linear_model(16 * 32, 512),
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        expected_host = 512 * 512 * torch.float32.itemsize + fold_transient_bytes(
            sd["lin.weight"], layers["lin"].weight_scale
        )
        assert asked == [(needed, {"host_bytes_needed": expected_host})]

    @pytest.mark.parametrize("keep_fp8", [False, True])
    def test_fp8_fold_scratch_is_charged_only_when_the_layer_folds(self, keep_fp8: bool) -> None:
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        sd = {"lin.weight": payload.codes, "lin.weight_scale": payload.scale}
        layers = extract_fp8_scaled_layers(sd)
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.float32,
            keep_fp8=keep_fp8,
            model=_linear_model(8, 4),
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        expected_host = 0
        if not keep_fp8:
            expected_host = 4 * 8 * torch.float32.itemsize + fold_transient_bytes(
                sd["lin.weight"], layers["lin"].weight_scale
            )
        assert asked == [(needed, {"host_bytes_needed": expected_host})]

    def test_nvfp4_decoded_host_peak_includes_prior_outputs(self) -> None:
        model = torch.nn.Module()
        model.lin = torch.nn.Linear(64, 128, bias=False)
        model.second = torch.nn.Linear(64, 128, bias=False)
        tensors_a, _ = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        tensors_b, _ = nvfp4_signed_tensors("second", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        payloads = pop_nvfp4_layers(
            {**tensors_a, **tensors_b}, {"lin": {"format": "nvfp4"}, "second": {"format": "nvfp4"}}
        )

        output_bytes = 128 * 64 * torch.float32.itemsize
        # The decoded weight, the FP32 block-scale grid (four bytes per 16-element block), and the decode's
        # one-chunk scratch: an int32 byte index (two per element) beside FP32 E2M1 values (four per element).
        # The layer is one 128-row chunk, so the scratch covers the whole layer.
        transient_bytes = 128 * 64 * torch.float32.itemsize + (128 * 64 // 16) * 4 + 128 * 64 * (2 + 4)
        assert predict_nvfp4_install_host_size(model, payloads, torch.float32, ()) == 0
        assert (
            predict_nvfp4_install_host_size(model, payloads, torch.float32, ("lin", "second"))
            == transient_bytes + output_bytes
        )

    def test_same_dtype_state_dict_uses_no_additional_host_demand(self) -> None:
        sd = {"lin.weight": torch.zeros(4, 8, dtype=torch.float32)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve, sd, torch.float32, keep_fp8=False, model=_linear_model(8, 4), fp8_layers={}, nvfp4_payloads={}
        )

        assert asked == [(needed, {"host_bytes_needed": 0})]

    def test_in_place_cast_uses_peak_additional_host_demand(self) -> None:
        sd = {"a": torch.zeros(4, dtype=torch.float32), "b": torch.zeros(4, dtype=torch.float32)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        reserve_for_load(reserve, sd, torch.float16, keep_fp8=False, model=None, fp8_layers={}, nvfp4_payloads={})

        assert asked == [(16, {"host_bytes_needed": 8})]

    def test_raw_fp8_cast_keeps_shared_storage_live_for_an_uncast_alias(self) -> None:
        fused = torch.zeros(8, 8, dtype=torch.float8_e4m3fn)
        sd = {
            "widen.weight": fused[:4],
            "keep.weight": fused[4:],
            "last.weight": torch.zeros(4, 8, dtype=torch.float8_e4m3fn),
        }
        del fused
        model = torch.nn.Module()
        for name in ("widen", "keep", "last"):
            model.add_module(name, torch.nn.Linear(8, 4, bias=False))
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=True,
            model=model,
            fp8_layers={},
            nvfp4_payloads={},
            skip_patterns=("widen", "last"),
        )

        assert needed == 160
        assert asked == [(needed, {"host_bytes_needed": 128})]

    def test_same_dtype_alias_does_not_count_as_a_cast_source_release(self) -> None:
        fused = torch.zeros(4, 8, dtype=torch.float8_e4m3fn)
        sd = {"cast.weight": fused, "same.weight": fused.view(torch.bfloat16).reshape(2, 8)}
        nvfp4_tensors, _ = nvfp4_signed_tensors("lin", torch.ones(128, 64, dtype=torch.bool))
        sd.update(nvfp4_tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        payloads = {path: replace(payload, modelopt_layout=True) for path, payload in payloads.items()}
        model = torch.nn.Module()
        model.add_module("cast", torch.nn.Linear(8, 4, bias=False))
        model.add_module("same", torch.nn.Linear(8, 2, bias=False))
        model.add_module("lin", torch.nn.Linear(64, 128, bias=False))
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=True,
            model=model,
            fp8_layers={},
            nvfp4_payloads=payloads,
            skip_patterns=("cast",),
        )

        payload = payloads["lin"]
        relayout_peak = max(3 * payload.weight.nbytes, payload.weight.nbytes + payload.weight_scale.nbytes)
        assert needed == 96 + payload.nbytes()
        assert asked == [(needed, {"host_bytes_needed": 64 + relayout_peak})]

    def test_folded_alias_is_released_before_the_remaining_casts(self) -> None:
        fused = torch.zeros(1024 * 1024, dtype=torch.float8_e4m3fn)
        sd = {
            "fold.weight": torch.as_strided(fused, (1, 4), (4, 1)),
            "cast.weight": torch.as_strided(fused, (1, 4), (4, 1), storage_offset=4),
            "large.weight": torch.zeros(1024 * 1024, dtype=torch.float16),
            "fold.weight_scale": torch.ones(1, 2),
        }
        del fused
        layers = extract_fp8_scaled_layers(sd)
        model = torch.nn.Module()
        model.add_module("fold", torch.nn.Linear(4, 1, bias=False))
        model.add_module("cast", torch.nn.Linear(4, 1, bias=False))
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=True,
            model=model,
            fp8_layers=layers,
            nvfp4_payloads={},
            skip_patterns=("cast",),
        )

        expected_host = 1024 * 1024 + 2 * (4 * torch.bfloat16.itemsize)
        assert needed == 2 * 1024 * 1024 + 24
        assert asked == [(needed, {"host_bytes_needed": expected_host})]

    def test_fold_peak_follows_the_layer_mapping_order(self) -> None:
        first = quantize_scaled_fp8(torch.zeros(2, 8, dtype=torch.float32))
        second = quantize_scaled_fp8(torch.zeros(8, 8, dtype=torch.float32))
        sd = {
            "second.weight": second.codes,
            "first.weight": first.codes,
        }
        layers = {
            "first": SimpleNamespace(weight_scale=first.scale, input_scale=None),
            "second": SimpleNamespace(weight_scale=second.scale, input_scale=None),
        }
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=None,
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        expected = max(
            2 * 8 * torch.bfloat16.itemsize + fold_transient_bytes(sd["first.weight"], first.scale),
            (2 * 8 * torch.bfloat16.itemsize - 2 * 8)
            + 8 * 8 * torch.bfloat16.itemsize
            + fold_transient_bytes(sd["second.weight"], second.scale),
        )
        assert asked == [(needed, {"host_bytes_needed": expected})]

    def test_fold_peak_keeps_shared_source_storage_until_its_last_view(self) -> None:
        fused = torch.zeros(4, 8, dtype=torch.float8_e4m3fn)
        sd = {
            "first.weight": fused[:2],
            "first.weight_scale": torch.ones(1),
            "second.weight": fused[2:],
            "second.weight_scale": torch.ones(1),
        }
        layers = extract_fp8_scaled_layers(sd)
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=None,
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        output_bytes = 2 * 8 * torch.bfloat16.itemsize
        expected_fold_peak = (
            output_bytes + output_bytes + fold_transient_bytes(sd["first.weight"], layers["first"].weight_scale)
        )
        assert asked == [(needed, {"host_bytes_needed": expected_fold_peak})]

    def test_a_meta_fp8_weight_still_folds_in_the_estimate(self) -> None:
        """A header-first loader hands the estimate `meta` weights; only the scales have been read.

        The counting loop skips meta storages, so the fold loop must not try to release one: it raised
        `KeyError: 0`. The fold's output and transient are still real host bytes — `fold_transient_bytes`
        reads shapes only — so the estimate must match the same weight's materialized twin, which
        `test_fp8_fold_scratch_is_charged_only_when_the_layer_folds` pins at output + transient.
        """
        payload = quantize_scaled_fp8(torch.zeros(4, 8, dtype=torch.float32))
        layers = extract_fp8_scaled_layers({"lin.weight": payload.codes, "lin.weight_scale": payload.scale})
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve,
            {"lin.weight": payload.codes.to("meta")},
            torch.float32,
            keep_fp8=False,
            model=_linear_model(8, 4),
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        expected_host = 4 * 8 * torch.float32.itemsize + fold_transient_bytes(payload.codes, layers["lin"].weight_scale)
        assert asked == [(needed, {"host_bytes_needed": expected_host})]

    def test_plain_dense_weight_remains_in_cast_peak_accounting(self) -> None:
        sd = {"lin.weight": torch.zeros(4, 8, dtype=torch.float32)}
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(bytes_needed: int, **kwargs: int) -> None:
            asked.append((bytes_needed, kwargs))

        needed = reserve_for_load(
            reserve, sd, torch.bfloat16, keep_fp8=False, model=_linear_model(8, 4), fp8_layers={}, nvfp4_payloads={}
        )

        assert asked == [(needed, {"host_bytes_needed": 64})]

    def test_a_load_with_no_side_channel_asks_for_what_the_predictor_alone_says(self) -> None:
        """A dense checkpoint must not pay for this function. It is a superset, not a surcharge."""
        sd = {"lin.weight": torch.zeros(4, 8)}
        model = _linear_model(8, 4)
        _asked_list, reserve = _asked()

        needed = reserve_for_load(
            reserve, sd, torch.bfloat16, keep_fp8=False, model=model, fp8_layers={}, nvfp4_payloads={}
        )

        assert needed == predict_cast_state_dict_size(sd, torch.bfloat16, keep_fp8=False, model=model)

    def test_nvfp4_payloads_are_counted_although_the_dict_no_longer_holds_them(self) -> None:
        """`pop_nvfp4_layers` takes them out before any prediction, which is why every seam that has
        them used to add a second term by hand."""
        tensors, _expected = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        dense = torch.zeros(4, 4)
        sd["other.weight"] = dense
        model = _linear_model(64, 128)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        _asked_list, reserve = _asked()

        needed = reserve_for_load(
            reserve, sd, torch.bfloat16, keep_fp8=False, model=model, fp8_layers={}, nvfp4_payloads=payloads
        )

        # Exact, and both terms non-zero: the dense remainder is still in the dict and the packed
        # layer is not, so dropping either changes the number. Inequalities would not have said that
        # -- `needed >= packed` alone is satisfied by the payload term on its own.
        assert needed == dense.nelement() * torch.bfloat16.itemsize + payloads["lin"].nbytes()

    def test_a_retained_input_scale_is_charged_once_through_the_payload(self) -> None:
        """A captured activation scale is part of the payload's bytes, charged through ``payload.nbytes()``
        in the install prediction -- and nowhere a second time: ``side_channel_bytes`` counts fp8 layers
        only, and the shared tensor adds no host demand of its own, because install never copies it."""
        tensors, _expected = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        sd["lin.input_scale"] = torch.tensor(0.5)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        asked: list[tuple[int, dict[str, int]]] = []

        def reserve(cache_bytes: int, *, host_bytes_needed: int) -> None:
            asked.append((cache_bytes, {"host_bytes_needed": host_bytes_needed}))

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=False,
            model=_linear_model(64, 128),
            fp8_layers={},
            nvfp4_payloads=payloads,
        )

        assert payloads["lin"].input_scale is not None
        assert needed == payloads["lin"].nbytes()
        assert asked == [(needed, {"host_bytes_needed": 0})]

    def test_payloads_without_the_model_that_sizes_them_are_refused(self) -> None:
        """`predict_nvfp4_install_size` needs the model to decide which payloads stay packed.

        Absorbing its absence into a zero would drop a GiB-scale term silently -- the exact shape of
        defect this module exists to remove -- and a model-less reservation is a real pattern in this
        tree (`flux.py`, where the architecture is read off the keys before any model exists).
        """
        tensors, _expected = nvfp4_signed_tensors("lin", torch.randint(0, 2, (128, 64), dtype=torch.bool))
        sd = dict(tensors)
        payloads = pop_nvfp4_layers(sd, {"lin": {"format": "nvfp4"}})
        _asked_list, reserve = _asked()

        with pytest.raises(ValueError, match="without the model"):
            reserve_for_load(
                reserve, sd, torch.bfloat16, keep_fp8=False, model=None, fp8_layers={}, nvfp4_payloads=payloads
            )

    def test_failed_ram_admission_stops_before_the_load_can_allocate(self) -> None:
        sd = {"lin.weight": torch.zeros(4, 8)}
        allocated = False

        def allocate_after_reservation() -> None:
            nonlocal allocated
            allocated = True

        with pytest.raises(MemoryError, match="host memory"):
            reserve_for_load(
                lambda _needed, **_kwargs: SimpleNamespace(ram_headroom_satisfied=False),
                sd,
                torch.bfloat16,
                keep_fp8=False,
                model=_linear_model(8, 4),
                fp8_layers={},
                nvfp4_payloads={},
            )
            allocate_after_reservation()

        assert not allocated


class TestKeepFp8IsCarried:
    """The flag decides what stays at one byte per element, and it reaches the prediction from here."""

    @pytest.mark.parametrize("keep_fp8", [True, False], ids=["kept", "folded"])
    def test_a_matmul_usable_scale_is_charged_one_byte_when_kept_and_two_when_folded(self, keep_fp8: bool) -> None:
        """A per-tensor scale *is* matmul-usable, so the two branches differ -- unlike an MX grid,
        which is charged the widened size either way and so cannot see this flag at all."""
        payload = quantize_scaled_fp8(torch.arange(32, dtype=torch.float32).reshape(4, 8))
        sd = {"lin.weight": payload.codes, "lin.weight_scale": payload.scale}
        layers = extract_fp8_scaled_layers(sd)
        _asked_list, reserve = _asked()

        needed = reserve_for_load(
            reserve,
            sd,
            torch.bfloat16,
            keep_fp8=keep_fp8,
            model=_linear_model(8, 4),
            fp8_layers=layers,
            nvfp4_payloads={},
        )

        weight_bytes = 4 * 8 * (1 if keep_fp8 else torch.bfloat16.itemsize)
        assert needed == weight_bytes + side_channel_bytes(layers)

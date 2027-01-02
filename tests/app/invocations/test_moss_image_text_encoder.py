"""`moss_image_text_encoder` refuses an encoder other than Qwen3.5 9B before loading it.

The model loader checks its own selection, but in the workflow editor this node can be wired to any Qwen3.5 encoder
output -- Anima's loader hands out the 4B.
"""

import gc
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.app.invocations.model import ModelIdentifierField, MossImageEngramsField, Qwen35EncoderField
from invokeai.app.invocations.text_encoder.moss_image_text_encoder import MossImageTextEncoderInvocation
from invokeai.backend.model_manager.load.load_base import LoadedModel
from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    ModelFormat,
    ModelType,
    Qwen35VariantType,
    SubModelType,
)
from invokeai.backend.moss_image.engrams import ArtistEngramTable
from invokeai.backend.stable_diffusion.diffusion.conditioning_data import (
    ConditioningFieldData,
    MossImageConditioningInfo,
)
from tests.backend.moss_image.engram_fixtures import ARTISTS, DIM, engram_rows


def _identifier(key: str, submodel_type: SubModelType) -> ModelIdentifierField:
    return ModelIdentifierField(
        key=key, hash=key, name=key, base=BaseModelType.MossImage, type=ModelType.Main, submodel_type=submodel_type
    )


class _LoadReached(Exception):
    """Raised by the fake model cache: the node got past its check to loading the encoder."""


def _context(config: SimpleNamespace) -> MagicMock:
    context = MagicMock()
    context.models.get_config.return_value = config
    context.models.load.side_effect = _LoadReached
    return context


def _invoke(context: MagicMock, config: SimpleNamespace) -> None:
    identifier = ModelIdentifierField(
        key="encoder", hash="encoder", name=config.name, base=config.base, type=config.type
    )
    invocation = MossImageTextEncoderInvocation(
        prompt="a cat",
        qwen3_5_encoder=Qwen35EncoderField(
            tokenizer=identifier.model_copy(update={"submodel_type": SubModelType.Tokenizer}),
            text_encoder=identifier.model_copy(update={"submodel_type": SubModelType.TextEncoder}),
        ),
    )
    invocation.invoke(context)


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(
            name="qwen35_4b", base=BaseModelType.Any, type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_4B
        ),
        SimpleNamespace(
            name="Anima-3.8B", base=BaseModelType.Anima, type=ModelType.Main, format=ModelFormat.Checkpoint
        ),
    ],
    ids=["qwen3_5_4b", "another_main_model"],
)
def test_an_encoder_other_than_the_9b_is_refused_before_it_loads(config: SimpleNamespace) -> None:
    context = _context(config)

    with pytest.raises(ValueError, match=f"'{config.name}' is not a Qwen3.5 9B encoder"):
        _invoke(context, config)
    context.models.load.assert_not_called()


@pytest.mark.parametrize(
    "config",
    [
        SimpleNamespace(
            name="qwen35_9b", base=BaseModelType.Any, type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B
        ),
        SimpleNamespace(
            name="MOSS-Image Base", base=BaseModelType.MossImage, type=ModelType.Main, format=ModelFormat.Diffusers
        ),
    ],
    ids=["standalone_9b", "moss_image_pipeline"],
)
def test_the_9b_and_the_pipeline_s_own_encoder_go_on_to_load(config: SimpleNamespace) -> None:
    with pytest.raises(_LoadReached):
        _invoke(_context(config), config)


class TestArtistEngrams:
    """With engrams connected the prompt node cuts the named artists out, encodes the rest and puts their vectors in
    front. The encoder itself is stubbed: what is checked is what the node hands it and what it saves."""

    PROMPT_LENGTH = 5

    @staticmethod
    def _run(
        monkeypatch: pytest.MonkeyPatch,
        prompt: str,
        *,
        engrams: MossImageEngramsField | None,
        table: object | None = None,
    ) -> tuple[list[str], MagicMock, MossImageConditioningInfo]:
        encoded: list[str] = []
        table_held: list[bool] = []

        def fake_encode(self: MossImageTextEncoderInvocation, context: object, prompt: str) -> torch.Tensor:
            encoded.append(prompt)
            table_held.append(held)
            return (
                -(torch.arange(TestArtistEngrams.PROMPT_LENGTH, dtype=torch.float32) + 1)
                .unsqueeze(-1)
                .expand(TestArtistEngrams.PROMPT_LENGTH, DIM)
                .contiguous()
            )

        monkeypatch.setattr(MossImageTextEncoderInvocation, "_encode", fake_encode)
        saved: list[ConditioningFieldData] = []
        context = MagicMock()
        context.conditioning.save.side_effect = lambda data: saved.append(data) or "conditioning"

        held = False

        @contextmanager
        def in_ram():
            nonlocal held
            held = True
            try:
                yield table
            finally:
                held = False

        context.models.load.return_value.model_in_ram = in_ram
        MossImageTextEncoderInvocation(
            prompt=prompt,
            qwen3_5_encoder=Qwen35EncoderField(
                tokenizer=_identifier("tokenizer", SubModelType.Tokenizer),
                text_encoder=_identifier("encoder", SubModelType.TextEncoder),
            ),
            engrams=engrams,
        ).invoke(context)
        (info,) = saved[0].conditionings
        assert isinstance(info, MossImageConditioningInfo)
        # The table is let go before the encoder is loaded: it never computes, and the encoder needs the RAM.
        assert table_held == [False]
        return encoded, context, info

    @staticmethod
    def _engrams(strength: float = 1.0) -> MossImageEngramsField:
        return MossImageEngramsField(engrams=_identifier("tard", SubModelType.Engrams), strength=strength)

    def test_the_named_artists_leave_the_prompt_and_lead_the_encoding_with_their_bias(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        encoded, context, info = self._run(
            monkeypatch, "by wlop:1.5, a cat,\nby chen bin", engrams=self._engrams(), table=table
        )

        assert encoded == ["a cat,"]
        context.models.load.assert_called_once()
        # wlop (row 0, `1, 2`) at 1.5 is biased by 2 * 0.5; chen bin (row 1, `11, 12`) at 1.0 is not.
        assert info.prompt_embeds[:, 0].tolist() == [1.0, 2.0, 11.0, 12.0, -1.0, -2.0, -3.0, -4.0, -5.0]
        assert info.text_attention_bias is not None
        assert info.text_attention_bias.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def test_the_strength_scales_the_bias(self, monkeypatch: pytest.MonkeyPatch) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        _, _, info = self._run(monkeypatch, "by wlop", engrams=self._engrams(strength=2.0), table=table)

        assert info.text_attention_bias is not None
        assert info.text_attention_bias[:2].tolist() == [2.0, 2.0]

    def test_a_prompt_naming_no_artist_is_encoded_as_it_is(self, monkeypatch: pytest.MonkeyPatch) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        encoded, _, info = self._run(monkeypatch, "a cat\n\n  in the rain, ", engrams=self._engrams(), table=table)

        assert encoded == ["a cat\n\n  in the rain, "]
        assert info.prompt_embeds.shape == (self.PROMPT_LENGTH, DIM)
        assert info.text_attention_bias is None

    def test_at_strength_zero_the_triggers_still_leave_the_prompt_but_apply_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        encoded, context, info = self._run(
            monkeypatch, "by wlop:1.5, a cat", engrams=self._engrams(strength=0.0), table=table
        )

        assert encoded == ["a cat"]
        context.models.load.assert_called_once()
        assert info.prompt_embeds.shape == (self.PROMPT_LENGTH, DIM)
        assert info.text_attention_bias is None

    @pytest.mark.parametrize(
        ("prompt", "strength"),
        [("by wlop, a cat", 1.0), ("a cat", 1.0), ("by wlop, a cat", 0.0)],
        ids=["artist_matched", "no_artist_matched", "strength_zero"],
    )
    def test_a_table_the_cache_releases_can_be_freed_before_the_encoder_runs(
        self, monkeypatch: pytest.MonkeyPatch, prompt: str, strength: float
    ) -> None:
        cache = ModelCache(
            execution_device="cpu",
            execution_device_working_mem_gb=1,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=False,
            max_ram_cache_size_gb=1,
        )
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))
        held_by = {"table": weakref.ref(table), "weight": weakref.ref(table.weight)}
        cache.put("tard", table)
        del table
        alive_in_encode: list[str] = []

        def load(_identifier: ModelIdentifierField) -> LoadedModel:
            record, claim = cache.get_with_first_use_claim("tard")
            return LoadedModel(None, record, cache, first_use_claim=claim)

        def fake_encode(self: MossImageTextEncoderInvocation, context: object, prompt: str) -> torch.Tensor:
            assert cache.drop_model("tard") == 1
            gc.collect()
            alive_in_encode.extend(name for name, ref in held_by.items() if ref() is not None)
            return torch.zeros(TestArtistEngrams.PROMPT_LENGTH, DIM)

        monkeypatch.setattr(MossImageTextEncoderInvocation, "_encode", fake_encode)
        context = MagicMock()
        context.models.load = load
        context.conditioning.save.return_value = "conditioning"

        try:
            MossImageTextEncoderInvocation(
                prompt=prompt,
                qwen3_5_encoder=Qwen35EncoderField(
                    tokenizer=_identifier("tokenizer", SubModelType.Tokenizer),
                    text_encoder=_identifier("encoder", SubModelType.TextEncoder),
                ),
                engrams=self._engrams(strength),
            ).invoke(context)
        finally:
            cache.shutdown()

        assert alive_in_encode == []

    def test_without_engrams_the_node_behaves_as_before(self, monkeypatch: pytest.MonkeyPatch) -> None:
        encoded, context, info = self._run(monkeypatch, "by wlop, a cat", engrams=None)

        assert encoded == ["by wlop, a cat"]
        context.models.load.assert_not_called()
        assert info.text_attention_bias is None

    def test_a_model_that_is_not_a_table_is_refused(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with pytest.raises(TypeError, match="Expected an artist engram table"):
            self._run(monkeypatch, "by wlop", engrams=self._engrams(), table=torch.nn.Linear(1, 1))

    def test_the_matched_artists_are_logged(self, monkeypatch: pytest.MonkeyPatch) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        _, context, _ = self._run(monkeypatch, "@wlop:0.8", engrams=self._engrams(), table=table)

        context.logger.info.assert_called_once_with(
            "MOSS-TARD engram: by wlop (weight 0.8, matched exact from '@wlop:0.8')"
        )

    def test_the_log_says_a_trigger_was_not_applied_at_strength_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        table = ArtistEngramTable(engram_rows(), list(ARTISTS))

        _, context, _ = self._run(monkeypatch, "@wlop:0.8", engrams=self._engrams(strength=0.0), table=table)

        context.logger.info.assert_called_once_with(
            "MOSS-TARD engram: by wlop (weight 0.8, matched exact from '@wlop:0.8', "
            "trigger removed, not applied at strength 0)"
        )

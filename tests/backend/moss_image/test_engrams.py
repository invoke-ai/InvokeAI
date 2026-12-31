"""MOSS-TARD engram tables: reading them from safetensors files, and the conditioning they add to a prompt encoding."""

import json
from pathlib import Path

import pytest
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from invokeai.backend.moss_image import engrams as engrams_module
from invokeai.backend.moss_image.engram_triggers import ResolvedEngram
from invokeai.backend.moss_image.engrams import (
    ArtistEngramTable,
    apply_artist_engrams,
    engram_table_bytes,
    engram_table_key,
    load_artist_engram_table,
    select_artist_rows,
)
from invokeai.backend.raw_model import RawModel
from tests.backend.moss_image.engram_fixtures import ARTISTS, DIM, engram_rows, vocab_json, write_engram_file
from tests.fixtures.nested_json import JSON_NESTED_TOO_DEEP
from tests.fixtures.safetensors_files import (
    needs_mapping_that_shows_file_writes,
    record_reads,
    tensors_reading_the_file,
)


def _artist(index: int, weight: float = 1.0) -> ResolvedEngram:
    return ResolvedEngram(raw="x", name=ARTISTS[index], index=index, weight=weight, score=1.0, match_kind="exact")


def _table() -> ArtistEngramTable:
    return ArtistEngramTable(engram_rows(), list(ARTISTS))


def _apply(
    embeds: torch.Tensor, artists: list[ResolvedEngram], strength: float
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return apply_artist_engrams(embeds, select_artist_rows(_table(), artists), artists, strength)


def _embeds(length: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    # Row t is the constant -(t + 1): distinguishable from every engram row (positive) and from its neighbours.
    return (-(torch.arange(length, dtype=torch.float32) + 1)).unsqueeze(-1).expand(length, DIM).to(dtype).contiguous()


def _row_values(embeds: torch.Tensor) -> list[float]:
    return embeds[:, 0].float().tolist()


class TestConditioning:
    def test_the_artists_vectors_lead_the_prompt_in_the_order_the_artists_are_given(self) -> None:
        embeds, _ = _apply(_embeds(3), [_artist(2), _artist(0)], strength=1.0)

        # Artist 2 is `21, 22`, artist 0 is `1, 2`; then the prompt's own three tokens.
        assert _row_values(embeds) == [21.0, 22.0, 1.0, 2.0, -1.0, -2.0, -3.0]

    def test_the_selected_rows_are_a_copy_that_does_not_keep_the_table_alive(self) -> None:
        table = _table()

        rows = select_artist_rows(table, [_artist(3), _artist(1)])

        assert rows.shape == (2, 2, DIM)
        assert rows[:, 0, 0].tolist() == [31.0, 11.0]
        assert rows.untyped_storage().data_ptr() != table.weight.untyped_storage().data_ptr()

    def test_the_prefix_takes_the_dtype_of_the_encoding_on_the_cpu(self) -> None:
        # CPU only: the encoding and the table are both there; moving to a device is `Tensor.to`'s business.
        embeds, _ = _apply(_embeds(3, torch.float16), [_artist(1)], strength=1.0)

        assert embeds.dtype is torch.float16
        assert embeds.device.type == "cpu"
        assert embeds.shape == (2 + 3, DIM)

    def test_the_bias_follows_each_artists_weight_and_strength_and_is_zero_on_the_prompt(self) -> None:
        # Both artists' tokens carry their own bias: 2 * (w * strength - 1).
        _, bias = _apply(_embeds(4), [_artist(0, 1.5), _artist(1, 0.5)], strength=1.0)
        assert bias is not None
        assert bias.dtype is torch.float32
        assert bias.tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0])

        _, scaled = _apply(_embeds(4), [_artist(0, 1.5)], strength=2.0)
        assert scaled is not None
        assert scaled.tolist() == pytest.approx([4.0, 4.0, 0.0, 0.0, 0.0, 0.0])

    def test_a_weight_of_one_needs_no_bias_for_a_short_prompt(self) -> None:
        embeds, bias = _apply(_embeds(10), [_artist(0), _artist(3)], strength=1.0)

        assert embeds.shape[0] == 4 + 10
        assert bias is None

    def test_weight_times_strength_of_one_needs_no_bias_either(self) -> None:
        _, bias = _apply(_embeds(10), [_artist(0, 0.8)], strength=1.25)

        assert bias is None

    @pytest.mark.parametrize(
        ("tokens", "length_bias"),
        [
            (64, 0.0),
            (65, 0.0069768839),
            (128, 0.3119162313),
            (256, 0.6238324625),
            # Capped: 0.45 * ln(1000 / 64) would be 1.24.
            (1000, 0.85),
        ],
    )
    def test_a_long_prompt_lifts_the_artists_tokens_by_a_log_scaled_length_bias(
        self, tokens: int, length_bias: float
    ) -> None:
        # Artist 0 asks for nothing but the length bias, artist 1 for its weight bias of 1.0 on top.
        _, bias = _apply(_embeds(tokens), [_artist(0, 1.0), _artist(1, 1.5)], strength=1.0)

        assert bias is not None
        assert bias[:4].tolist() == pytest.approx([length_bias, length_bias, 1.0 + length_bias, 1.0 + length_bias])
        assert not bias[4:].any()

    def test_the_length_bias_counts_the_encoded_tokens_before_the_prefix(self) -> None:
        # 64 tokens plus a prefix of 2 must still be "64 tokens": no length bias, so no bias at all.
        _, bias = _apply(_embeds(64), [_artist(0)], strength=1.0)

        assert bias is None


class TestTable:
    def test_a_table_is_a_raw_model_that_never_moves(self) -> None:
        table = _table()

        assert isinstance(table, RawModel)
        table.to(device=torch.device("meta"), dtype=torch.float32)
        assert table.weight.device.type == "cpu"
        assert table.weight.dtype is torch.bfloat16
        assert table.calc_size() == len(ARTISTS) * 2 * DIM * 2

    def test_rows_must_match_the_artist_names(self) -> None:
        with pytest.raises(ValueError, match="with a name per row"):
            ArtistEngramTable(engram_rows(3), list(ARTISTS))


class TestLoading:
    def test_a_standalone_table_loads_in_its_stored_dtype(self, tmp_path: Path) -> None:
        path = write_engram_file(tmp_path / "engrams_only.safetensors")

        table = load_artist_engram_table(path)

        assert table.index.names == ARTISTS
        assert table.weight.dtype is torch.bfloat16
        assert torch.equal(table.weight, engram_rows())

    def test_a_checkpoints_table_is_read_without_the_rest_of_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = write_engram_file(
            tmp_path / "MossTard_v1_bf16.safetensors",
            key="moss_engrams.weight",
            metadata={"vocab_json": vocab_json(ARTISTS), "engram.tensor_key": "moss_engrams.weight"},
            extra_tensors={"layers.0.proj.qkv.weight": torch.ones(8, 8), "rope.bands": torch.ones(4)},
        )
        read: list[str] = []

        class Recording:
            def __init__(self, *args: object, **kwargs: object) -> None:
                self._cm = safe_open(*args, **kwargs)

            def __enter__(self) -> object:
                handle = self._cm.__enter__()
                original = handle.get_tensor

                def get_tensor(key: str) -> torch.Tensor:
                    read.append(key)
                    return original(key)

                return type(
                    "Handle", (), {"get_tensor": staticmethod(get_tensor), "__getattr__": handle.__getattribute__}
                )()

            def __exit__(self, *exc: object) -> object:
                return self._cm.__exit__(*exc)

        monkeypatch.setattr(engrams_module, "safe_open", Recording)

        table = load_artist_engram_table(path)

        assert read == ["moss_engrams.weight"]
        assert torch.equal(table.weight, engram_rows())

    def test_the_key_comes_from_the_metadata_first(self, tmp_path: Path) -> None:
        other = engram_rows() + 100
        path = write_engram_file(
            tmp_path / "named.safetensors",
            key="moss_engrams.weight",
            metadata={"vocab_json": vocab_json(ARTISTS), "engram.tensor_key": "custom.table"},
            extra_tensors={"custom.table": other},
        )

        assert torch.equal(load_artist_engram_table(path).weight, other)

    def test_a_table_without_the_key_metadata_is_found_by_the_conventional_names(self, tmp_path: Path) -> None:
        both = write_engram_file(
            tmp_path / "both.safetensors", key="moss_engrams.weight", extra_tensors={"weight": engram_rows() + 5}
        )

        # `moss_engrams.weight` comes before `weight`.
        assert torch.equal(load_artist_engram_table(both).weight, engram_rows())

    @pytest.mark.parametrize("key", ["moss_engrams.weight", "weight"], ids=["embedded", "standalone"])
    @pytest.mark.parametrize(
        "count",
        [
            "-1",
            "true",
            "3.0",
            "3.5",
            '"3"',
            '"many"',
            "null",
            "[3]",
            "NaN",
            "Infinity",
            "-Infinity",
            "1e400",
            "1" + "0" * 400,
        ],
        ids=lambda value: value if len(value) < 20 else "beyond_float",
    )
    def test_a_count_that_is_no_prompt_count_is_ignored(self, tmp_path: Path, key: str, count: str) -> None:
        document = json.loads(vocab_json(ARTISTS))
        document["counts"] = {ARTISTS[0]: "@", ARTISTS[1]: 7}
        path = write_engram_file(
            tmp_path / "counts.safetensors",
            key=key,
            # Spliced in as text: NaN, infinities and huge numbers are what another tool's JSON writer put there.
            metadata={"vocab_json": json.dumps(document).replace('"@"', count)},
        )

        table = load_artist_engram_table(path)

        assert table.index.counts == {ARTISTS[1]: 7}

    def test_a_vocabulary_version_that_is_no_number_does_not_stop_the_load(self, tmp_path: Path) -> None:
        document = vocab_json(ARTISTS).replace('"version": 1', '"version": 1e400')
        path = write_engram_file(tmp_path / "version.safetensors", metadata={"vocab_json": document})

        assert load_artist_engram_table(path).index.names == ARTISTS

    def test_the_key_and_size_lookups_do_not_map_the_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # A MOSS-TARD checkpoint is about 10 GB; a mapping of it is charged against commit on Windows.
        path = write_engram_file(tmp_path / "MossTard_v1_bf16.safetensors", key="moss_engrams.weight")
        # Every way to the mapping: this module's own import, the header helpers' module, and `load_file`.
        reads = record_reads(
            monkeypatch, engrams_module.__name__, "invokeai.backend.model_manager.model_on_disk", "safetensors.torch"
        )

        assert engram_table_key(path) == "moss_engrams.weight"
        assert engram_table_bytes(path) == len(ARTISTS) * 2 * DIM * 2
        assert reads.backends == []

    def test_a_broken_file_is_refused_by_name_when_its_key_is_looked_up(self, tmp_path: Path) -> None:
        path = tmp_path / "truncated.safetensors"
        path.write_bytes(b"\x10")

        with pytest.raises(SafetensorError, match="truncated.safetensors is not a safetensors file"):
            engram_table_key(path)

    @needs_mapping_that_shows_file_writes
    def test_the_loaded_table_does_not_pin_its_file(self, tmp_path: Path) -> None:
        path = write_engram_file(tmp_path / "engrams_only.safetensors")

        table = load_artist_engram_table(path)

        assert tensors_reading_the_file({"table": table.weight}, path) == []

    def test_a_vocabulary_whose_hash_differs_still_loads_with_a_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        warnings: list[str] = []
        monkeypatch.setattr(engrams_module.logger, "warning", warnings.append)
        path = write_engram_file(
            tmp_path / "stale_hash.safetensors", metadata={"vocab_json": vocab_json(ARTISTS, sha256="0" * 64)}
        )

        table = load_artist_engram_table(path)

        assert table.index.names == ARTISTS
        assert len(warnings) == 1 and "sha256" in warnings[0]

    @pytest.mark.parametrize(
        ("case", "message"),
        [
            ("no_table", "has no engram table"),
            ("no_vocab", "no vocab_json"),
            ("bad_vocab", "not valid JSON"),
            ("nested_vocab", "not valid JSON"),
            ("empty_vocab", "no list of artists"),
            ("two_dimensional", r"must be \[artists, tokens, dim\], not \[6, 4096\]"),
            ("row_mismatch", "has 5 rows for 6 artists"),
            ("zero_tokens", r"is \[6, 0, 4096\], zero tokens per artist"),
            ("wrong_width", "is 2560 wide, not the 4096"),
            ("integer_table", "not a floating-point table"),
        ],
    )
    def test_a_file_that_is_not_an_engram_table_is_refused_naming_the_file(
        self, tmp_path: Path, case: str, message: str
    ) -> None:
        path = tmp_path / "broken.safetensors"
        meta = {"vocab_json": vocab_json(ARTISTS)}
        tensors = {"weight": engram_rows()}
        if case == "no_table":
            tensors = {"something": torch.ones(2, 2)}
        elif case == "no_vocab":
            meta = {}
        elif case == "bad_vocab":
            meta = {"vocab_json": "{not json"}
        elif case == "nested_vocab":
            meta = {"vocab_json": JSON_NESTED_TOO_DEEP}
        elif case == "empty_vocab":
            meta = {"vocab_json": "{}"}
        elif case == "two_dimensional":
            tensors = {"weight": torch.ones(len(ARTISTS), DIM, dtype=torch.bfloat16)}
        elif case == "row_mismatch":
            tensors = {"weight": engram_rows(5)}
        elif case == "zero_tokens":
            tensors = {"weight": engram_rows(k=0)}
        elif case == "wrong_width":
            tensors = {"weight": torch.ones(len(ARTISTS), 2, 2560, dtype=torch.bfloat16)}
        elif case == "integer_table":
            tensors = {"weight": torch.ones(len(ARTISTS), 2, DIM, dtype=torch.int8)}
        save_file(tensors, str(path), metadata=meta)

        with pytest.raises(ValueError, match=message) as error:
            load_artist_engram_table(path)

        assert "broken.safetensors" in str(error.value)

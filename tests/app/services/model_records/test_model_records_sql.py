"""
Test the refactored model config classes.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Barrier
from typing import Any, Optional

import pytest
from pydantic import ValidationError
from sqlalchemy import insert

from invokeai.app.services.model_records import (
    DuplicateModelException,
    ModelRecordOrderBy,
    ModelRecordServiceBase,
    ModelRecordServiceSQL,
    UnknownModelException,
)
from invokeai.app.services.model_records.model_records_base import ModelRecordChanges
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.shared.database.queries.models import MAX_KEY_LENGTH, MAX_PATH_LENGTH, ModelQueries
from invokeai.app.services.shared.database.schema.models import models
from invokeai.app.services.shared.pagination import SQLiteDirection
from invokeai.backend.model_manager.configs.base import Config_Base, ModelRole
from invokeai.backend.model_manager.configs.controlnet import ControlAdapterDefaultSettings
from invokeai.backend.model_manager.configs.lora import LoRA_LyCORIS_SD1_Config, LoRA_LyCORIS_SDXL_Config
from invokeai.backend.model_manager.configs.main import (
    Main_Checkpoint_Krea2_Config,
    Main_Checkpoint_SD1_Config,
    Main_Checkpoint_SDXL_Config,
    Main_Checkpoint_ZImage_Config,
    Main_Diffusers_SD1_Config,
    Main_Diffusers_SD2_Config,
    Main_Diffusers_SDXL_Config,
    MainModelDefaultSettings,
)
from invokeai.backend.model_manager.configs.qwen3_5_encoder import Qwen35Encoder_Checkpoint_Config
from invokeai.backend.model_manager.configs.qwen3_encoder import Qwen3Encoder_Qwen3Encoder_Config
from invokeai.backend.model_manager.configs.qwen3_vl_encoder import (
    Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config,
    Qwen3VLEncoder_Qwen3VLEncoder_Config,
)
from invokeai.backend.model_manager.configs.t2i_adapter import T2IAdapter_Diffusers_SDXL_Config
from invokeai.backend.model_manager.configs.text_llm import TextLLM_Checkpoint_Config, TextLLM_Diffusers_Config
from invokeai.backend.model_manager.configs.textual_inversion import TI_File_SD1_Config
from invokeai.backend.model_manager.configs.unknown import Unknown_Config
from invokeai.backend.model_manager.configs.vae import VAE_Diffusers_SD1_Config
from invokeai.backend.model_manager.taxonomy import (
    BaseModelType,
    Krea2VariantType,
    ModelFormat,
    ModelRepoVariant,
    ModelSourceType,
    ModelType,
    ModelVariantType,
    Qwen3VariantType,
    Qwen3VLVariantType,
    Qwen35VariantType,
    SchedulerPredictionType,
    ZImageVariantType,
)
from invokeai.backend.util.logging import InvokeAILogger
from tests.fixtures.races import when_called


@pytest.fixture
def store(database: Database) -> ModelRecordServiceSQL:
    return ModelRecordServiceSQL(database, InvokeAILogger.get_logger())


def example_ti_config(key: Optional[str] = None) -> TI_File_SD1_Config:
    config = TI_File_SD1_Config(
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/pokemon.bin",
        file_size=1024,
        name="old name",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.TextualInversion,
        format=ModelFormat.EmbeddingFile,
        hash="ABC123",
    )
    if key is not None:
        config.key = key
    return config


def test_type(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    config1 = store.get_model("key1")
    assert isinstance(config1, TI_File_SD1_Config)


def test_legacy_record_accepts_source_links_without_losing_its_original_source(
    store: ModelRecordServiceSQL, database: Database
) -> None:
    legacy = example_ti_config("key1").model_dump(mode="json")
    legacy.pop("source_urls")
    legacy["source_url"] = "https://example.com/legacy"
    database.queries.models.insert("key1", json.dumps(legacy))

    assert store.get_model("key1").source_urls == []
    store.update_model(
        "key1", ModelRecordChanges(source_urls=["https://example.com/model", "https://example.com/quantized"])
    )
    store.update_model("key1", ModelRecordChanges(name="renamed"))
    updated = store.get_model("key1")
    assert updated.source_urls == ["https://example.com/model", "https://example.com/quantized"]
    assert updated.source_url == "https://example.com/legacy"
    assert updated.source == "test/source/"

    store.update_model("key1", ModelRecordChanges(source_urls=[]))
    assert store.get_model("key1").source_urls == []


@pytest.mark.parametrize("url", ["javascript:alert(1)", "file:///tmp/model", "https:///model", "", 12])
def test_source_links_reject_non_http_urls(url: Any) -> None:
    from invokeai.backend.model_manager.starter_models import StarterModel

    with pytest.raises(ValidationError):
        ModelRecordChanges(source_urls=[url])
    with pytest.raises(ValidationError):
        TI_File_SD1_Config.model_validate({**example_ti_config().model_dump(), "source_urls": [url]})
    with pytest.raises(ValidationError):
        StarterModel(
            name="model",
            description="model",
            source="org/repo",
            base=BaseModelType.StableDiffusion1,
            type=ModelType.Main,
            source_urls=[url],
        )


def test_raises_on_violating_uniqueness(store: ModelRecordServiceBase):
    # The key and the path are unique: config1 again repeats both, config2 its path.
    config1 = example_ti_config("key1")
    config2 = config1.model_copy(deep=True)
    config2.key = "key2"
    store.add_model(config1)
    with pytest.raises(DuplicateModelException):
        store.add_model(config1)
    with pytest.raises(DuplicateModelException):
        store.add_model(config2)


def test_add_model_can_require_a_trimmed_case_insensitive_unique_name(store: ModelRecordServiceSQL) -> None:
    existing = example_ti_config("key1").model_copy(update={"name": "  Shared Name  "})
    duplicate = example_ti_config("key2").model_copy(update={"path": "/tmp/other.bin", "name": "shared name"})
    store.add_model(existing)

    with pytest.raises(DuplicateModelException, match="name"):
        store.add_model(duplicate, require_unique_name=True)

    assert not store.exists(duplicate.key)
    assert store.search_by_path(duplicate.path) == []


def test_name_preflight_rejects_trimmed_case_insensitive_conflicts(store: ModelRecordServiceSQL) -> None:
    store.add_model(example_ti_config("key1").model_copy(update={"name": "  Shared Name  "}))

    with pytest.raises(DuplicateModelException, match="name"):
        store.assert_unique_name_for_registration("shared name ")

    store.assert_unique_name_for_registration("A different name")
    assert len(store.all_models()) == 1


def test_add_model_keeps_name_duplicates_allowed_by_default(store: ModelRecordServiceSQL) -> None:
    first = example_ti_config("key1")
    second = example_ti_config("key2").model_copy(update={"path": "/tmp/other.bin", "name": first.name.upper()})

    store.add_model(first)
    store.add_model(second)

    assert store.exists(first.key)
    assert store.exists(second.key)


def test_unique_name_registration_preserves_key_and_path_conflicts(store: ModelRecordServiceSQL) -> None:
    existing = example_ti_config("key1")
    store.add_model(existing)

    with pytest.raises(DuplicateModelException, match="path"):
        store.add_model(existing.model_copy(update={"key": "key2"}), require_unique_name=True)
    with pytest.raises(DuplicateModelException, match="key"):
        store.add_model(existing.model_copy(update={"path": "/tmp/other.bin"}), require_unique_name=True)

    assert [config.key for config in store.all_models()] == [existing.key]


def test_concurrent_unique_name_registrations_only_commit_one(store: ModelRecordServiceSQL) -> None:
    start = Barrier(2)

    def add_model(key: str, path: str) -> bool:
        config = example_ti_config(key).model_copy(update={"path": path, "name": "Shared Name"})
        start.wait()
        try:
            store.add_model(config, require_unique_name=True)
        except DuplicateModelException:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(
            executor.map(
                lambda args: add_model(*args),
                (("key1", "/tmp/first.bin"), ("key2", "/tmp/second.bin")),
            )
        )

    assert sorted(results) == [False, True]
    assert len(store.search_by_attr(model_name="Shared Name")) == 1


def test_model_records_updates_model(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    config = store.get_model("key1")
    assert config.name == "old name"
    new_name = "new name"
    changes = ModelRecordChanges(name=new_name)
    store.update_model(config.key, changes)
    new_config = store.get_model("key1")
    assert new_config.name == new_name


def test_model_records_updates_model_class(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    changes = ModelRecordChanges(
        type=ModelType.LoRA,
        format=ModelFormat.LyCORIS,
        base=BaseModelType.StableDiffusionXL,
    )
    new_config = store.update_model(config.key, changes, allow_class_change=True)
    assert isinstance(new_config, LoRA_LyCORIS_SDXL_Config)


def test_update_changing_type_drops_stale_format_and_variant(store: ModelRecordServiceBase):
    """When the type changes, format/variant from the old class must not block validation of the new class.

    Regression test for https://github.com/invoke-ai/InvokeAI/issues/9090: switching a misidentified
    Qwen3 encoder to TextLLM previously failed because the old `format=qwen3_encoder` and `variant`
    fields were carried over and no discriminator under `type=text_llm` matched.
    """
    config = Qwen3Encoder_Qwen3Encoder_Config(
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/Qwen2.5-1.5B-Instruct",
        file_size=1024,
        name="Qwen2.5-1.5B-Instruct",
        hash="ABC123",
        variant=Qwen3VariantType.Qwen3_4B,
    )
    config.key = "key1"
    store.add_model(config)

    changes = ModelRecordChanges(type=ModelType.TextLLM)
    new_config = store.update_model(config.key, changes, allow_class_change=True)
    assert isinstance(new_config, TextLLM_Diffusers_Config)


def test_a_qwen3_vl_encoder_folder_made_a_text_llm_is_not_taken_for_an_encoders_view(
    store: ModelRecordServiceBase,
) -> None:
    """Its `format` and `variant` match the Text LLM view of a single-file encoder, which exists only as a view: the
    record has to become an ordinary Text LLM folder."""
    config = Qwen3VLEncoder_Qwen3VLEncoder_Config(
        key="key1",
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/Qwen3-VL-4B-Instruct",
        file_size=1024,
        name="Qwen3-VL-4B-Instruct",
        hash="ABC123",
        variant=Qwen3VLVariantType.Qwen3VL_4B,
    )
    store.add_model(config)

    new_config = store.update_model("key1", ModelRecordChanges(type=ModelType.TextLLM), allow_class_change=True)

    assert isinstance(new_config, TextLLM_Diffusers_Config)


@pytest.mark.parametrize("class_order", ["by name", "reversed"])
@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/tmp/flux-3-image-klein-pup", TextLLM_Diffusers_Config),
        ("/tmp/qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors", TextLLM_Checkpoint_Config),
    ],
    ids=["folder", "single file"],
)
def test_a_type_change_picks_the_class_of_the_records_container(
    store: ModelRecordServiceBase, monkeypatch: pytest.MonkeyPatch, path: str, expected: type, class_order: str
) -> None:
    """An unidentified FLUX.3 prompt upsampler, made a Text LLM by hand. Its `unknown` format names no Text LLM
    class, so each class of the type is tried without it, and both validate: the record's path has to decide, in
    whatever order the classes come. `CONFIG_CLASSES` is a set, and taking the first class it yielded made the
    outcome differ between processes."""
    ordered = sorted(Config_Base.CONFIG_CLASSES, key=lambda cls: cls.__name__, reverse=class_order == "reversed")
    monkeypatch.setattr(Config_Base, "CONFIG_CLASSES", ordered)
    config = Unknown_Config(
        key="key1",
        source="test/source/",
        source_type=ModelSourceType.Path,
        path=path,
        file_size=1024,
        name="FLUX.3 Prompt Upsampler",
        hash="ABC123",
    )
    store.add_model(config)
    changes = ModelRecordChanges(type=ModelType.TextLLM, base=BaseModelType.Any)

    new_config = store.update_model(config.key, changes, allow_class_change=True)

    assert type(new_config) is expected


@pytest.mark.parametrize("allow_class_change", [False, True])
def test_rejected_update_preserves_the_complete_stored_record(
    store: ModelRecordServiceBase, allow_class_change: bool
) -> None:
    original = example_ti_config("key1")
    store.add_model(original)
    before = store.get_model(original.key)
    # A classification edit may combine valid metadata changes with an incompatible model format.
    changes = ModelRecordChanges(name="edited name", path="/tmp/edited.bin", format=ModelFormat.Diffusers)

    with pytest.raises(ValidationError):
        store.update_model(original.key, changes, allow_class_change=allow_class_change)

    after = store.get_model(original.key)
    assert type(after) is type(before)
    assert after.model_dump() == before.model_dump()


@pytest.mark.parametrize("new_key", ["key2", "../../pwned"])
def test_update_refuses_to_change_the_key(store: ModelRecordServiceBase, new_key: str) -> None:
    """The row keeps its key, so a different key written into the stored config would leave a record that reports
    a key nothing can look it up by."""
    original = example_ti_config("key1")
    store.add_model(original)
    before = store.get_model(original.key)

    with pytest.raises(ValueError, match="key cannot be changed"):
        store.update_model(original.key, ModelRecordChanges(key=new_key, name="renamed"), allow_class_change=True)

    assert store.get_model(original.key).model_dump() == before.model_dump()
    assert not store.exists(new_key)


def test_update_accepts_the_unchanged_key_echoed_back(store: ModelRecordServiceBase) -> None:
    """The edit form posts the whole record back, key included."""
    store.add_model(example_ti_config("key1"))

    updated = store.update_model("key1", ModelRecordChanges(key="key1", name="renamed"))

    assert (updated.key, updated.name) == ("key1", "renamed")


def test_rejected_class_change_preserves_the_original_record(store: ModelRecordServiceBase) -> None:
    original = example_ti_config("key1")
    store.add_model(original)
    before = store.get_model(original.key)
    # Correcting a model's classification can leave an explicitly incompatible format in the submitted edit.
    changes = ModelRecordChanges(type=ModelType.LoRA, format=ModelFormat.EmbeddingFile, name="edited name")

    with pytest.raises(ValidationError):
        store.update_model(original.key, changes, allow_class_change=True)

    after = store.get_model(original.key)
    assert isinstance(after, TI_File_SD1_Config)
    assert after.model_dump() == before.model_dump()


def test_minimax_h3_text_encoder_stores_its_cpu_only_setting(store: ModelRecordServiceBase) -> None:
    """Issue #9865: the switch reported success while the record kept no setting."""
    config = Qwen3VLEncoder_Checkpoint_MiniMaxH3_Config(
        key="h3-encoder",
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
        file_size=1024,
        name="MiniMax H3 Text Encoder (int8)",
        hash="ABC123",
    )
    store.add_model(config)

    store.update_model(config.key, ModelRecordChanges(cpu_only=True), allow_class_change=True)
    assert store.get_model(config.key).cpu_only is True

    store.update_model(config.key, ModelRecordChanges(cpu_only=None), allow_class_change=True)
    assert store.get_model(config.key).cpu_only is None


def test_update_refuses_a_value_the_model_cannot_store(store: ModelRecordServiceBase) -> None:
    original = example_ti_config("key1")
    store.add_model(original)
    before = store.get_model(original.key)

    with pytest.raises(ValueError, match="'old name' does not support cpu_only"):
        store.update_model(original.key, ModelRecordChanges(cpu_only=True, name="renamed"), allow_class_change=True)

    assert store.get_model(original.key).model_dump() == before.model_dump()


def test_update_accepts_clearing_a_field_the_model_does_not_have(store: ModelRecordServiceBase) -> None:
    """The identity form sends null for prediction_type and variant whatever the model's class."""
    store.add_model(example_ti_config("key1"))

    changes = ModelRecordChanges(cpu_only=None, prediction_type=None, variant=None, name="renamed")
    updated = store.update_model("key1", changes, allow_class_change=True)

    assert updated.name == "renamed"


def test_class_change_drops_values_only_the_previous_class_stores(store: ModelRecordServiceBase) -> None:
    """The edit form re-sends the old class's values when the type changes."""
    store.add_model(
        Main_Checkpoint_SD1_Config(
            key="key1",
            source="test/source/",
            source_type=ModelSourceType.Path,
            path="/tmp/model.safetensors",
            file_size=1024,
            name="model",
            hash="ABC123",
            prediction_type=SchedulerPredictionType.VPrediction,
            variant=ModelVariantType.Normal,
        )
    )

    changes = ModelRecordChanges(
        type=ModelType.LoRA,
        format=ModelFormat.LyCORIS,
        prediction_type=SchedulerPredictionType.VPrediction,
        variant=ModelVariantType.Normal,
    )
    store.update_model("key1", changes, allow_class_change=True)

    assert isinstance(store.get_model("key1"), LoRA_LyCORIS_SD1_Config)


def test_class_change_stores_values_only_the_new_class_has(store: ModelRecordServiceBase) -> None:
    store.add_model(
        LoRA_LyCORIS_SD1_Config(
            key="key1",
            source="test/source/",
            source_type=ModelSourceType.Path,
            path="/tmp/model.safetensors",
            file_size=1024,
            name="model",
            hash="ABC123",
        )
    )

    changes = ModelRecordChanges(
        type=ModelType.Main,
        format=ModelFormat.Checkpoint,
        prediction_type=SchedulerPredictionType.VPrediction,
        variant=ModelVariantType.Inpaint,
    )
    store.update_model("key1", changes, allow_class_change=True)

    stored = store.get_model("key1")
    assert isinstance(stored, Main_Checkpoint_SD1_Config)
    assert (stored.prediction_type, stored.variant) == (SchedulerPredictionType.VPrediction, ModelVariantType.Inpaint)


def _diffusers_vae_config() -> VAE_Diffusers_SD1_Config:
    return VAE_Diffusers_SD1_Config(
        key="key1",
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/vae",
        file_size=1024,
        name="old name",
        hash="ABC123",
        repo_variant=ModelRepoVariant.Default,
    )


@pytest.mark.parametrize(
    "make_config", [lambda: example_ti_config("key1"), _diffusers_vae_config], ids=["embedding", "vae"]
)
def test_a_record_posted_back_with_an_edit_is_accepted(store: ModelRecordServiceBase, make_config: Any) -> None:
    """The legacy edit form submits the whole record; every field it holds is one its class stores."""
    store.add_model(make_config())
    record = store.get_model("key1").model_dump()
    echoed = {field: value for field, value in record.items() if field in ModelRecordChanges.model_fields}

    updated = store.update_model(
        "key1", ModelRecordChanges.model_validate({**echoed, "name": "renamed"}), allow_class_change=True
    )

    assert updated.model_dump() == {**record, "name": "renamed"}


@pytest.mark.parametrize("field", ["type", "base"])
def test_model_record_changes_reject_invalid_classification_values(field: str) -> None:
    with pytest.raises(ValidationError):
        ModelRecordChanges.model_validate({field: "not-a-model-classification"})


def test_unknown_key(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    with pytest.raises(UnknownModelException):
        store.update_model("unknown_key", ModelRecordChanges())


def test_delete(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    config = store.get_model("key1")
    store.del_model("key1")
    with pytest.raises(UnknownModelException):
        config = store.get_model("key1")


def test_exists(store: ModelRecordServiceBase):
    config = example_ti_config("key1")
    store.add_model(config)
    assert store.exists("key1")
    assert not store.exists("key2")


def test_filter(store: ModelRecordServiceBase):
    config1 = Main_Diffusers_SD1_Config(
        key="config1",
        path="/tmp/config1",
        name="config1",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        hash="CONFIG1HASH",
        file_size=1001,
        source="test/source",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config2 = Main_Diffusers_SD1_Config(
        key="config2",
        path="/tmp/config2",
        name="config2",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        hash="CONFIG2HASH",
        file_size=1002,
        source="test/source",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config3 = VAE_Diffusers_SD1_Config(
        key="config3",
        path="/tmp/config3",
        name="config3",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.VAE,
        hash="CONFIG3HASH",
        file_size=1003,
        source="test/source",
        source_type=ModelSourceType.Path,
        repo_variant=ModelRepoVariant.Default,
    )
    for c in config1, config2, config3:
        store.add_model(c)
    matches = store.search_by_attr(model_type=ModelType.Main)
    assert len(matches) == 2
    assert matches[0].name in {"config1", "config2"}

    matches = store.search_by_attr(model_type=ModelType.VAE)
    assert len(matches) == 1
    assert matches[0].name == "config3"
    assert matches[0].key == "config3"
    assert isinstance(matches[0].type, ModelType)  # This tests that we get proper enums back

    matches = store.search_by_hash("CONFIG1HASH")
    assert len(matches) == 1
    assert matches[0].hash == "CONFIG1HASH"

    matches = store.all_models()
    assert len(matches) == 3


def test_unique_by_path(store: ModelRecordServiceBase):
    config1 = Main_Diffusers_SD1_Config(
        path="/tmp/config1",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        name="nonuniquename",
        hash="CONFIG1HASH",
        file_size=1004,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config2 = Main_Diffusers_SD2_Config(
        path="/tmp/config2",
        base=BaseModelType.StableDiffusion2,
        type=ModelType.Main,
        name="nonuniquename",
        hash="CONFIG1HASH",
        file_size=1005,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config3 = VAE_Diffusers_SD1_Config(
        path="/tmp/config3",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.VAE,
        name="nonuniquename",
        hash="CONFIG1HASH",
        file_size=1006,
        source="test/source/",
        source_type=ModelSourceType.Path,
        repo_variant=ModelRepoVariant.Default,
    )
    config4 = Main_Diffusers_SD1_Config(
        path="/tmp/config1",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        name="nonuniquename",
        hash="CONFIG1HASH",
        file_size=1007,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    # config1, config2 and config3 can be installed together: their paths differ, though not their names
    for c in config1, config2, config3:
        c.key = sha256(c.path.encode("utf-8")).hexdigest()
        store.add_model(c)

    # config4 clashes with config1 (same path) and should raise an integrity error
    with pytest.raises(DuplicateModelException):
        config4.key = sha256(config4.path.encode("utf-8")).hexdigest()
        store.add_model(config4)


def test_filter_2(store: ModelRecordServiceBase):
    config1 = Main_Diffusers_SD1_Config(
        path="/tmp/config1",
        name="config1",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        hash="CONFIG1HASH",
        file_size=1008,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config2 = Main_Diffusers_SD1_Config(
        path="/tmp/config2",
        name="config2",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        hash="CONFIG2HASH",
        file_size=1009,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config3 = Main_Diffusers_SD2_Config(
        path="/tmp/config3",
        name="dup_name1",
        base=BaseModelType.StableDiffusion2,
        type=ModelType.Main,
        hash="CONFIG3HASH",
        file_size=1010,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config4 = Main_Diffusers_SDXL_Config(
        path="/tmp/config4",
        name="dup_name1",
        base=BaseModelType.StableDiffusionXL,
        type=ModelType.Main,
        hash="CONFIG3HASH",
        file_size=1011,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config5 = VAE_Diffusers_SD1_Config(
        path="/tmp/config5",
        name="dup_name1",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.VAE,
        hash="CONFIG3HASH",
        file_size=1012,
        source="test/source/",
        source_type=ModelSourceType.Path,
        repo_variant=ModelRepoVariant.Default,
    )
    for c in config1, config2, config3, config4, config5:
        store.add_model(c)

    matches = store.search_by_attr(
        model_type=ModelType.Main,
        model_name="dup_name1",
    )
    assert len(matches) == 2

    matches = store.search_by_attr(
        base_model=BaseModelType.StableDiffusion1,
        model_type=ModelType.Main,
    )
    assert len(matches) == 2

    matches = store.search_by_attr(
        base_model=BaseModelType.StableDiffusion1,
        model_type=ModelType.VAE,
        model_name="dup_name1",
    )
    assert len(matches) == 1


def test_search_by_attr_sorting(store: ModelRecordServiceSQL):
    config1 = Main_Diffusers_SD1_Config(
        path="/tmp/config1",
        name="alpha",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.Main,
        hash="CONFIG1HASH",
        file_size=1000,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config2 = Main_Diffusers_SD2_Config(
        path="/tmp/config2",
        name="beta",
        base=BaseModelType.StableDiffusion2,
        type=ModelType.Main,
        hash="CONFIG2HASH",
        file_size=2000,
        source="test/source/",
        source_type=ModelSourceType.Path,
        variant=ModelVariantType.Normal,
        prediction_type=SchedulerPredictionType.Epsilon,
        repo_variant=ModelRepoVariant.Default,
    )
    config3 = VAE_Diffusers_SD1_Config(
        path="/tmp/config3",
        name="gamma",
        base=BaseModelType.StableDiffusion1,
        type=ModelType.VAE,
        hash="CONFIG3HASH",
        file_size=500,
        source="test/source/",
        source_type=ModelSourceType.Path,
        repo_variant=ModelRepoVariant.Default,
    )
    for c in config1, config2, config3:
        store.add_model(c)

    # Test sorting by Name Ascending
    matches = store.search_by_attr(order_by=ModelRecordOrderBy.Name, direction=SQLiteDirection.Ascending)
    assert len(matches) == 3
    assert matches[0].name == "alpha"
    assert matches[1].name == "beta"
    assert matches[2].name == "gamma"

    # Test sorting by Name Descending
    matches = store.search_by_attr(order_by=ModelRecordOrderBy.Name, direction=SQLiteDirection.Descending)
    assert matches[0].name == "gamma"
    assert matches[1].name == "beta"
    assert matches[2].name == "alpha"

    # Test sorting by Size Ascending
    matches = store.search_by_attr(order_by=ModelRecordOrderBy.Size, direction=SQLiteDirection.Ascending)
    assert matches[0].name == "gamma"  # 500
    assert matches[1].name == "alpha"  # 1000
    assert matches[2].name == "beta"  # 2000

    # Test sorting by Size Descending
    matches = store.search_by_attr(order_by=ModelRecordOrderBy.Size, direction=SQLiteDirection.Descending)
    assert matches[0].name == "beta"  # 2000
    assert matches[1].name == "alpha"  # 1000
    assert matches[2].name == "gamma"  # 500


def test_model_record_changes():
    # This test guards against some unexpected behaviours from pydantic's union evaluation. See #6035
    changes = ModelRecordChanges.model_validate({"default_settings": {"preprocessor": "value"}})
    assert isinstance(changes.default_settings, ControlAdapterDefaultSettings)

    changes = ModelRecordChanges.model_validate({"default_settings": {"vae": "value"}})
    assert isinstance(changes.default_settings, MainModelDefaultSettings)


@pytest.mark.parametrize("preprocessor", ["canny_image_processor", None])
@pytest.mark.parametrize("fp8_storage", [True, False, None])
def test_partial_main_settings_patch_updates_control_adapter_fp8_in_sql(
    store: ModelRecordServiceSQL, preprocessor: str | None, fp8_storage: bool | None
) -> None:
    store.add_model(
        T2IAdapter_Diffusers_SDXL_Config(
            key="adapter",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/adapter",
            file_size=1,
            name="SDXL T2I adapter",
            hash="adapter-hash",
            default_settings=(ControlAdapterDefaultSettings(preprocessor=preprocessor) if preprocessor else None),
        )
    )
    changes = ModelRecordChanges.model_validate({"default_settings": {"fp8_storage": fp8_storage}})
    assert isinstance(changes.default_settings, MainModelDefaultSettings)

    updated = store.update_model("adapter", changes, allow_class_change=True)

    expected = ControlAdapterDefaultSettings(preprocessor=preprocessor, fp8_storage=fp8_storage)
    assert updated.default_settings == expected
    assert store.get_model("adapter").default_settings == expected


def test_partial_main_settings_patch_does_not_add_unsupported_control_adapter_fields(
    store: ModelRecordServiceSQL,
) -> None:
    store.add_model(
        T2IAdapter_Diffusers_SDXL_Config(
            key="adapter",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/adapter",
            file_size=1,
            name="SDXL T2I adapter",
            hash="adapter-hash",
            default_settings=ControlAdapterDefaultSettings(preprocessor=None),
        )
    )

    changes = ModelRecordChanges.model_validate({"default_settings": {"vae": "unsupported"}})
    with pytest.raises(ValidationError):
        store.update_model("adapter", changes, allow_class_change=True)

    assert store.get_model("adapter").default_settings == ControlAdapterDefaultSettings(preprocessor=None)


def test_control_adapter_fp8_patch_does_not_override_settings_when_changing_to_main(
    store: ModelRecordServiceSQL,
) -> None:
    store.add_model(
        T2IAdapter_Diffusers_SDXL_Config(
            key="adapter",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/adapter",
            file_size=1,
            name="SDXL T2I adapter",
            hash="adapter-hash",
            default_settings=ControlAdapterDefaultSettings(preprocessor="canny_image_processor"),
        )
    )
    changes = ModelRecordChanges.model_validate(
        {
            "type": "main",
            "variant": "normal",
            "prediction_type": "epsilon",
            "default_settings": {"fp8_storage": True},
        }
    )

    updated = store.update_model("adapter", changes, allow_class_change=True)

    assert isinstance(updated, Main_Diffusers_SDXL_Config)
    assert updated.default_settings == MainModelDefaultSettings(fp8_storage=True)
    assert store.get_model("adapter").default_settings == MainModelDefaultSettings(fp8_storage=True)


def _embedding(key: str, *, name: str = "embedding") -> TI_File_SD1_Config:
    return TI_File_SD1_Config(
        key=key,
        source="test/source/",
        source_type=ModelSourceType.Path,
        path=f"/tmp/{key}.bin",
        file_size=1024,
        name=name,
        base=BaseModelType.StableDiffusion1,
        type=ModelType.TextualInversion,
        format=ModelFormat.EmbeddingFile,
        hash="ABC123",
    )


def test_a_duplicate_is_reported_by_what_it_repeats(store: ModelRecordServiceBase) -> None:
    store.add_model(_embedding("key1"))

    with pytest.raises(DuplicateModelException, match="with path"):
        store.add_model(_embedding("key2").model_copy(update={"path": "/tmp/key1.bin"}))
    with pytest.raises(DuplicateModelException, match="with key"):
        store.add_model(_embedding("key1").model_copy(update={"path": "/tmp/elsewhere.bin"}))


def test_models_that_tie_are_listed_by_key_and_names_ignore_case(store: ModelRecordServiceBase) -> None:
    # Added against key order, so that only the tie-break lists equal names by key. By bytes "Beta" sorts before
    # "alpha", so only a case-insensitive order lists it last.
    for key, name in (("k4", "Beta"), ("k3", "alpha"), ("k2", "ALPHA"), ("k1", "Alpha")):
        store.add_model(_embedding(key, name=name))

    def keys(order_by: ModelRecordOrderBy, direction: SQLiteDirection) -> list[str]:
        return [model.key for model in store.search_by_attr(order_by=order_by, direction=direction)]

    # The embeddings share their type, base and format, so the default order goes by their names too.
    for order_by in (ModelRecordOrderBy.Name, ModelRecordOrderBy.Default):
        assert keys(order_by, SQLiteDirection.Ascending) == ["k1", "k2", "k3", "k4"]
        assert keys(order_by, SQLiteDirection.Descending) == ["k4", "k3", "k2", "k1"]


def test_names_beyond_ascii_sort_ignoring_case_and_equal_ones_by_key(store: ModelRecordServiceBase) -> None:
    # `å` sorts after `z`; `Åland` and `åland` are the same name, so their keys order them.
    for key, name in (("k4", "Ångström"), ("k3", "zebra"), ("k2", "åland"), ("k1", "Åland")):
        store.add_model(_embedding(key, name=name))

    def keys(order_by: ModelRecordOrderBy, direction: SQLiteDirection) -> list[str]:
        return [model.key for model in store.search_by_attr(order_by=order_by, direction=direction)]

    for order_by in (ModelRecordOrderBy.Name, ModelRecordOrderBy.Default):
        assert keys(order_by, SQLiteDirection.Ascending) == ["k3", "k1", "k2", "k4"]
        assert keys(order_by, SQLiteDirection.Descending) == ["k4", "k2", "k1", "k3"]


_MAIN = {
    "variant": ModelVariantType.Normal,
    "prediction_type": SchedulerPredictionType.Epsilon,
    "repo_variant": ModelRepoVariant.Default,
}
# Models that differ on every ordered attribute: key -> (class, fields of the class, name, path, size, added, modified).
# Timestamps are written as stored, so that no test waits for the clock.
_ORDERED_MODELS: dict[str, tuple[type, dict[str, Any], str, str, int, str, str]] = {
    "a": (
        Main_Diffusers_SDXL_Config,
        _MAIN,
        "delta",
        "/m/2",
        3000,
        "2000-01-03 00:00:00.000",
        "2000-02-02 00:00:00.000",
    ),
    "b": (
        VAE_Diffusers_SD1_Config,
        {"repo_variant": ModelRepoVariant.Default},
        "Charlie",
        "/m/4",
        1000,
        "2000-01-01 00:00:00.000",
        "2000-02-04 00:00:00.000",
    ),
    "c": (TI_File_SD1_Config, {}, "bravo", "/m/1", 4000, "2000-01-02 00:00:00.000", "2000-02-03 00:00:00.000"),
    "d": (LoRA_LyCORIS_SDXL_Config, {}, "Alpha", "/m/3", 2000, "2000-01-04 00:00:00.000", "2000-02-01 00:00:00.000"),
    "e": (Main_Diffusers_SD1_Config, _MAIN, "echo", "/m/5", 5000, "2000-01-05 00:00:00.000", "2000-02-05 00:00:00.000"),
}
# Each order's listing, ascending; descending is its reverse, ties included.
_ASCENDING = {
    ModelRecordOrderBy.Default: "cdeab",  # by type, then base: the two main models
    ModelRecordOrderBy.Type: "cdaeb",  # the two main models tie, by key
    ModelRecordOrderBy.Base: "bcead",
    ModelRecordOrderBy.Name: "dcbae",  # ignoring case; by bytes it would be "dbcae"
    ModelRecordOrderBy.Format: "abecd",
    ModelRecordOrderBy.Size: "bdace",
    ModelRecordOrderBy.DateAdded: "bcade",
    ModelRecordOrderBy.DateModified: "dacbe",
    ModelRecordOrderBy.Path: "cadbe",
}


@pytest.fixture
def ordered_store(database: Database, store: ModelRecordServiceSQL) -> ModelRecordServiceSQL:
    with database.begin(write=True) as conn:
        for key, (cls, fields, name, path, size, added, modified) in _ORDERED_MODELS.items():
            config = cls(
                key=key,
                name=name,
                path=path,
                file_size=size,
                hash=f"hash-{key}",
                source="test/source/",
                source_type=ModelSourceType.Path,
                **fields,
            )
            conn.execute(
                insert(models).values(id=key, config=config.model_dump_json(), created_at=added, updated_at=modified)
            )
    return store


def _listed(store: ModelRecordServiceBase, order_by: ModelRecordOrderBy, direction: SQLiteDirection) -> str:
    return "".join(model.key for model in store.search_by_attr(order_by=order_by, direction=direction))


def test_each_order_has_its_own_listing() -> None:
    # Else a test below could not tell one order's column from another's.
    assert len(set(_ASCENDING.values())) == len(_ASCENDING) == len(ModelRecordOrderBy)


@pytest.mark.parametrize("order_by", list(ModelRecordOrderBy))
def test_each_order_sorts_by_its_own_column(ordered_store: ModelRecordServiceSQL, order_by: ModelRecordOrderBy) -> None:
    assert _listed(ordered_store, order_by, SQLiteDirection.Ascending) == _ASCENDING[order_by]
    assert _listed(ordered_store, order_by, SQLiteDirection.Descending) == _ASCENDING[order_by][::-1]


def test_an_update_makes_a_model_the_last_modified(ordered_store: ModelRecordServiceSQL) -> None:
    ordered_store.update_model("c", ModelRecordChanges(description="edited"))

    assert _listed(ordered_store, ModelRecordOrderBy.DateModified, SQLiteDirection.Ascending) == "dabec"
    assert _listed(ordered_store, ModelRecordOrderBy.DateAdded, SQLiteDirection.Ascending) == "bcade"


def test_the_format_filter_applies(ordered_store: ModelRecordServiceSQL) -> None:
    diffusers = ordered_store.search_by_attr(model_format=ModelFormat.Diffusers)

    assert [model.key for model in diffusers] == ["e", "a", "b"]


def test_a_replaced_model_is_stored_and_an_unknown_one_is_not_found(ordered_store: ModelRecordServiceSQL) -> None:
    replaced = ordered_store.get_model("c").model_copy(update={"name": "renamed"})

    ordered_store.replace_model("c", replaced)

    assert ordered_store.get_model("c").name == "renamed"
    with pytest.raises(ValueError):
        ordered_store.replace_model("c", ordered_store.get_model("a"))
    with pytest.raises(UnknownModelException):
        ordered_store.replace_model("ghost", replaced.model_copy(update={"key": "ghost", "path": "/m/ghost"}))
    with pytest.raises(UnknownModelException):
        ordered_store.del_model("ghost")


def test_concurrent_updates_of_a_model_both_apply(
    store: ModelRecordServiceBase, monkeypatch: pytest.MonkeyPatch
) -> None:
    store.add_model(example_ti_config("key1"))

    def second() -> object:
        return store.update_model("key1", ModelRecordChanges(description="second"))

    # The second update starts while the first holds the model's row: it must wait, then build on the first.
    ended = when_called(monkeypatch, ModelQueries, "lock", second)
    store.update_model("key1", ModelRecordChanges(name="first"))

    assert ended() == []
    updated = store.get_model("key1")
    assert (updated.name, updated.description) == ("first", "second")


def test_model_paths_include_records_that_no_longer_validate(store: ModelRecordServiceBase, database: Database) -> None:
    store.add_model(_embedding("key1"))
    # A record of a model type this version does not know, as after going back to an older version.
    unknown = _embedding("key2").model_dump(mode="json") | {"type": "from_the_future"}
    database.queries.models.insert("key2", json.dumps(unknown))

    assert sorted(store.get_model_paths()) == ["/tmp/key1.bin", "/tmp/key2.bin"]
    assert [model.key for model in store.search_by_attr()] == ["key1"]


def test_the_oldest_model_of_a_file_comes_first(store: ModelRecordServiceBase, database: Database) -> None:
    # The same file under two paths, the older record with the larger key: the route that recalls a model by its hash
    # takes the first.
    with database.begin(write=True) as conn:
        for key, added in (("k1", "2000-01-02 00:00:00.000"), ("k2", "2000-01-01 00:00:00.000")):
            config = _embedding(key).model_dump_json()
            conn.execute(insert(models).values(id=key, config=config, created_at=added, updated_at=added))

    assert [model.key for model in store.search_by_hash("ABC123")] == ["k2", "k1"]


def test_a_key_or_path_longer_than_a_record_holds_is_refused(store: ModelRecordServiceBase) -> None:
    # SQLite would hold them, a server would not: every backend refuses them alike.
    with pytest.raises(ValueError, match="key"):
        store.add_model(_embedding("k" * (MAX_KEY_LENGTH + 1)))
    too_long_path = "/" + "p" * MAX_PATH_LENGTH
    with pytest.raises(ValueError, match="path"):
        store.add_model(_embedding("key1").model_copy(update={"path": too_long_path}))

    longest_path = "/" + "p" * (MAX_PATH_LENGTH - 1)
    store.add_model(_embedding("k" * MAX_KEY_LENGTH).model_copy(update={"path": longest_path}))
    store.add_model(_embedding("key1"))
    with pytest.raises(ValueError, match="path"):
        store.update_model("key1", ModelRecordChanges(path=too_long_path))
    assert store.get_model("key1").path == "/tmp/key1.bin"


def _text_llm_serving_as_the_qwen3_5_encoder() -> TextLLM_Checkpoint_Config:
    return TextLLM_Checkpoint_Config(
        key="key1",
        source="test/source/",
        source_type=ModelSourceType.Path,
        path="/tmp/qwen3.5_9b.safetensors",
        file_size=1024,
        name="Qwen3.5 9B",
        hash="ABC123",
        roles=[ModelRole(type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B)],
    )


def test_a_manual_type_change_discards_the_roles(store: ModelRecordServiceBase) -> None:
    """Roles are derived by identification; a type change would leave them describing the old type."""
    store.add_model(_text_llm_serving_as_the_qwen3_5_encoder())

    encoder = store.update_model(
        "key1",
        ModelRecordChanges(type=ModelType.Qwen35Encoder, variant=Qwen35VariantType.Qwen35_9B),
        allow_class_change=True,
    )
    assert isinstance(encoder, Qwen35Encoder_Checkpoint_Config)
    assert encoder.roles == []


def test_a_manual_type_change_back_to_a_text_llm_also_discards_the_roles(store: ModelRecordServiceBase) -> None:
    store.add_model(
        Qwen35Encoder_Checkpoint_Config(
            key="key1",
            source="test/source/",
            source_type=ModelSourceType.Path,
            path="/tmp/qwen3.5_9b.safetensors",
            file_size=1024,
            name="Qwen3.5 9B",
            hash="ABC123",
            variant=Qwen35VariantType.Qwen35_9B,
            roles=[ModelRole(type=ModelType.TextLLM)],
        )
    )

    text_llm = store.update_model("key1", ModelRecordChanges(type=ModelType.TextLLM), allow_class_change=True)

    assert isinstance(text_llm, TextLLM_Checkpoint_Config)
    assert text_llm.roles == []
    assert store.get_model("key1").roles == []


def test_a_change_that_keeps_the_type_keeps_the_roles(store: ModelRecordServiceBase) -> None:
    store.add_model(_text_llm_serving_as_the_qwen3_5_encoder())

    for allow_class_change in (False, True):
        updated = store.update_model(
            "key1", ModelRecordChanges(name=f"renamed {allow_class_change}"), allow_class_change=allow_class_change
        )
        assert [role.type for role in updated.roles] == [ModelType.Qwen35Encoder]
        assert [role.type for role in store.get_model("key1").roles] == [ModelType.Qwen35Encoder]


def _stored(store: ModelRecordServiceSQL, key: str) -> dict:
    stored = store._queries.models.get(key)
    assert stored is not None
    return json.loads(stored)


def test_a_record_without_roles_is_stored_without_a_roles_key(store: ModelRecordServiceSQL) -> None:
    """A build that predates roles must still read every record this one writes: a config that forbids extra fields
    would drop one carrying `roles: []`."""
    store.add_model(example_ti_config("plain"))
    with_roles = _text_llm_serving_as_the_qwen3_5_encoder()
    store.add_model(with_roles)

    assert "roles" not in _stored(store, "plain")
    assert store.get_model("plain").roles == []
    assert len(_stored(store, "key1")["roles"]) == 1
    assert [role.type for role in store.get_model("key1").roles] == [ModelType.Qwen35Encoder]

    store.update_model("plain", ModelRecordChanges(name="renamed"))
    store.replace_model("key1", store.get_model("key1").model_copy(update={"roles": []}))
    assert "roles" not in _stored(store, "plain")
    assert "roles" not in _stored(store, "key1")


def test_resending_the_same_type_with_base_and_format_keeps_the_roles(store: ModelRecordServiceSQL) -> None:
    """The edit form posts type, base and format back with every save."""
    store.add_model(_text_llm_serving_as_the_qwen3_5_encoder())

    updated = store.update_model(
        "key1",
        ModelRecordChanges(
            type=ModelType.TextLLM, base=BaseModelType.Any, format=ModelFormat.Checkpoint, name="renamed"
        ),
        allow_class_change=True,
    )

    assert [role.type for role in updated.roles] == [ModelType.Qwen35Encoder]
    assert [role.type for role in store.get_model("key1").roles] == [ModelType.Qwen35Encoder]


@pytest.mark.parametrize(
    ("settings_patch", "expected_selector", "expected_switch"),
    [
        ({"fp8_storage": True}, None, True),
        ({"weight_storage": "default", "fp8_storage": True}, "default", None),
        ({"weight_storage": None, "fp8_storage": True}, None, None),
    ],
)
def test_legacy_fp8_switch_uses_loader_capability_and_selector_precedence_in_sql(
    store: ModelRecordServiceSQL,
    settings_patch: dict[str, object],
    expected_selector: str | None,
    expected_switch: bool | None,
) -> None:
    store.add_model(
        Main_Checkpoint_ZImage_Config(
            key="zimage",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/z-image.safetensors",
            file_size=1,
            name="Z-Image",
            hash="zimage-hash",
            variant=ZImageVariantType.Turbo,
            default_settings=MainModelDefaultSettings(),
        )
    )
    changes = ModelRecordChanges.model_validate({"default_settings": settings_patch})

    updated = store.update_model("zimage", changes)

    expected = MainModelDefaultSettings(weight_storage=expected_selector, fp8_storage=expected_switch)
    assert updated.default_settings == expected
    assert store.get_model("zimage").default_settings == expected


def test_legacy_fp8_switch_validates_the_final_loader_in_sql(store: ModelRecordServiceSQL) -> None:
    store.add_model(
        Main_Checkpoint_ZImage_Config(
            key="zimage",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/z-image.safetensors",
            file_size=1,
            name="Z-Image",
            hash="zimage-hash",
            variant=ZImageVariantType.Turbo,
            default_settings=MainModelDefaultSettings(),
        )
    )
    changes = ModelRecordChanges.model_validate(
        {
            "format": ModelFormat.GGUFQuantized,
            "default_settings": {"fp8_storage": True},
        }
    )

    with pytest.raises(ValueError, match="FP8 Storage is unavailable.*gguf_quantized"):
        store.update_model("zimage", changes, allow_class_change=True)

    unchanged = store.get_model("zimage")
    assert unchanged.format is ModelFormat.Checkpoint
    assert unchanged.default_settings == MainModelDefaultSettings()


def test_rejects_modern_storage_for_a_loader_without_that_choice_in_sql(store: ModelRecordServiceSQL) -> None:
    store.add_model(
        Main_Checkpoint_SD1_Config(
            key="sd1",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/sd1.safetensors",
            file_size=1,
            name="SD-1",
            hash="sd1-hash",
            prediction_type=SchedulerPredictionType.VPrediction,
            variant=ModelVariantType.Normal,
            default_settings=MainModelDefaultSettings(),
        )
    )
    changes = ModelRecordChanges.model_validate({"default_settings": {"weight_storage": "dense"}})

    with pytest.raises(ValueError, match="Weight storage choice 'dense' is unavailable"):
        store.update_model("sd1", changes)

    assert store.get_model("sd1").default_settings == MainModelDefaultSettings()


def test_a_record_never_stores_the_options_it_is_served_with(store: ModelRecordServiceSQL) -> None:
    config = Main_Checkpoint_ZImage_Config(
        key="zimage",
        source="local-source",
        source_type=ModelSourceType.Path,
        path="/tmp/z-image.safetensors",
        file_size=1,
        name="Z-Image",
        hash="zimage-hash",
        variant=ZImageVariantType.Turbo,
        weight_storage_options=("default", "dense"),
    )
    assert config.weight_storage_options == ("default", "dense")

    store.add_model(config)
    assert "weight_storage_options" not in _stored(store, "zimage")
    assert store.get_model("zimage").weight_storage_options is None

    store.replace_model("zimage", config)
    assert "weight_storage_options" not in _stored(store, "zimage")

    store.update_model("zimage", ModelRecordChanges(name="Renamed"))
    assert "weight_storage_options" not in _stored(store, "zimage")


def test_a_class_change_that_drops_a_converted_choice_is_refused_and_leaves_the_record(
    store: ModelRecordServiceSQL,
) -> None:
    store.add_model(
        Main_Checkpoint_ZImage_Config(
            key="zimage",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/z-image.safetensors",
            file_size=1,
            name="Z-Image",
            hash="zimage-hash",
            variant=ZImageVariantType.Turbo,
            default_settings=MainModelDefaultSettings(weight_storage="int8"),
        )
    )

    with pytest.raises(ValueError, match="'int8' is unavailable for z-image/main/gguf_quantized"):
        store.update_model("zimage", ModelRecordChanges(format=ModelFormat.GGUFQuantized), allow_class_change=True)

    unchanged = store.get_model("zimage")
    assert unchanged.format is ModelFormat.Checkpoint
    assert unchanged.default_settings == MainModelDefaultSettings(weight_storage="int8")


def test_a_record_stored_with_the_unreleased_fp8_scaled_name_still_loads(store: ModelRecordServiceSQL) -> None:
    store.add_model(
        Main_Checkpoint_ZImage_Config(
            key="zimage",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/z-image.safetensors",
            file_size=1,
            name="Z-Image",
            hash="zimage-hash",
            variant=ZImageVariantType.Turbo,
            default_settings=MainModelDefaultSettings(weight_storage="fp8_invokeai"),
        )
    )
    raw = _stored(store, "zimage")
    raw["default_settings"]["weight_storage"] = "fp8_scaled"
    assert store._queries.models.save("zimage", json.dumps(raw))

    loaded = store.get_model("zimage")

    assert loaded.default_settings is not None and loaded.default_settings.weight_storage == "fp8_invokeai"
    assert [model.key for model in store.all_models()] == ["zimage"]


def _zimage_record(settings: MainModelDefaultSettings) -> Main_Checkpoint_ZImage_Config:
    return Main_Checkpoint_ZImage_Config(
        key="model",
        source="local-source",
        source_type=ModelSourceType.Path,
        path="/tmp/model.safetensors",
        file_size=1,
        name="Model",
        hash="model-hash",
        variant=ZImageVariantType.Turbo,
        default_settings=settings,
    )


def _sdxl_record(settings: MainModelDefaultSettings) -> Main_Checkpoint_SDXL_Config:
    return Main_Checkpoint_SDXL_Config(
        key="model",
        source="local-source",
        source_type=ModelSourceType.Path,
        path="/tmp/model.safetensors",
        file_size=1,
        name="Model",
        hash="model-hash",
        prediction_type=SchedulerPredictionType.Epsilon,
        variant=ModelVariantType.Normal,
        default_settings=settings,
    )


_TO_SDXL = {
    "base": BaseModelType.StableDiffusionXL,
    "variant": ModelVariantType.Normal,
    "prediction_type": SchedulerPredictionType.Epsilon,
}
_TO_ZIMAGE = {"base": BaseModelType.ZImage, "variant": ZImageVariantType.Turbo}


@pytest.mark.parametrize("model_kind", ["zimage", "krea2"])
def test_explicit_fp8_selection_is_refused_for_unsupported_legacy_fp8_records(
    store: ModelRecordServiceSQL, model_kind: str
) -> None:
    record = (
        _zimage_record(MainModelDefaultSettings(fp8_storage=True))
        if model_kind == "zimage"
        else Main_Checkpoint_Krea2_Config(
            key="model",
            source="local-source",
            source_type=ModelSourceType.Path,
            path="/tmp/model.safetensors",
            file_size=1,
            name="Model",
            hash="model-hash",
            variant=Krea2VariantType.Turbo,
            default_settings=MainModelDefaultSettings(fp8_storage=True),
        )
    )
    store.add_model(record)

    # An unrelated save must retain the legacy value even though the loader cannot honor it.
    store.update_model("model", ModelRecordChanges(name="Renamed"))
    assert store.get_model("model").default_settings == MainModelDefaultSettings(fp8_storage=True)

    changes = ModelRecordChanges.model_validate({"default_settings": {"weight_storage": "fp8"}})
    with pytest.raises(ValueError, match="Weight storage choice 'fp8' is unavailable"):
        store.update_model("model", changes)

    unchanged = store.get_model("model")
    assert unchanged.name == "Renamed"
    assert unchanged.default_settings == MainModelDefaultSettings(fp8_storage=True)


def test_an_unrelated_edit_keeps_an_unchanged_unsupported_explicit_storage_choice(
    store: ModelRecordServiceSQL,
) -> None:
    store.add_model(_zimage_record(MainModelDefaultSettings(weight_storage="fp8")))

    updated = store.update_model(
        "model",
        ModelRecordChanges(name="Renamed", default_settings=MainModelDefaultSettings(weight_storage="fp8")),
    )

    assert updated.name == "Renamed"
    assert updated.default_settings.weight_storage == "fp8"


@pytest.mark.parametrize("echoes_the_legacy_switch", [False, True])
def test_a_converted_choice_is_refused_by_the_class_it_moves_to_with_or_without_the_legacy_echo(
    store: ModelRecordServiceSQL, echoes_the_legacy_switch: bool
) -> None:
    """A 7.0 client echoes `fp8_storage: true` for a hidden `fp8_invokeai`; that must not change the verdict."""
    store.add_model(_zimage_record(MainModelDefaultSettings(weight_storage="fp8_invokeai")))
    changes: dict[str, Any] = dict(_TO_SDXL)
    if echoes_the_legacy_switch:
        changes["default_settings"] = {"fp8_storage": True}

    with pytest.raises(ValueError, match="'fp8_invokeai' is unavailable for sdxl/main/checkpoint"):
        store.update_model("model", ModelRecordChanges.model_validate(changes), allow_class_change=True)

    unchanged = store.get_model("model")
    assert isinstance(unchanged, Main_Checkpoint_ZImage_Config)
    assert unchanged.default_settings == MainModelDefaultSettings(weight_storage="fp8_invokeai")


@pytest.mark.parametrize("echoes_the_legacy_switch", [False, True])
def test_the_legacy_fp8_switch_follows_its_class_to_a_loader_that_supports_fp8_storage(
    store: ModelRecordServiceSQL, echoes_the_legacy_switch: bool
) -> None:
    store.add_model(_sdxl_record(MainModelDefaultSettings(fp8_storage=True)))
    changes: dict[str, Any] = dict(_TO_ZIMAGE)
    if echoes_the_legacy_switch:
        changes["default_settings"] = {"fp8_storage": True}

    updated = store.update_model("model", ModelRecordChanges.model_validate(changes), allow_class_change=True)

    assert isinstance(updated, Main_Checkpoint_ZImage_Config)
    assert updated.default_settings == MainModelDefaultSettings(fp8_storage=True)
    assert store.get_model("model").default_settings == MainModelDefaultSettings(fp8_storage=True)

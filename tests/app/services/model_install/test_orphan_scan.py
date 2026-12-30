"""What the startup orphan scan registers from the models directory.

It must survive a model file it cannot register.

`_register_orphaned_models` runs inside `ModelInstallService.start()`, which stores and re-raises
anything that escapes it. Identification can now reject a file outright — a checkpoint recognised as
a PiD decoder and found unusable, or anything at all when `allow_unknown_models` is off — where it
previously always produced at worst an `Unknown_Config` record.

Two layers keep that from ending the boot: `ModelSearch._walk_directory` wraps every
`on_model_found` call, and the callback itself catches `InvalidModelConfigException`. This pins the
outcome rather than either mechanism, so removing one without the other is caught here: startup
completes, and the unusable file is not registered.

A text encoder stored beside its tokenizer is registered under the folder holding both, except where only
the encoder subfolder can be identified (CLIP-G in the `text_encoder_2` layout).
"""

import json
from pathlib import Path

import pytest
import torch
from requests.sessions import Session
from safetensors.torch import save_file

from invokeai.app.services.config import InvokeAIAppConfig
from invokeai.app.services.download import DownloadQueueServiceBase
from invokeai.app.services.model_install import ModelInstallService
from invokeai.app.services.model_records import ModelRecordServiceSQL
from invokeai.backend.model_manager.taxonomy import ModelType
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.model_manager_fixtures import *  # noqa F403
from tests.fixtures.sqlite_database import create_mock_sqlite_database
from tests.test_nodes import TestEventService

# A single `lq_proj.*` weight: enough for identification to recognise a PiD decoder, far too little
# for one to be built from. `.pth` is the format NVIDIA ships.
_ORPHAN_RELATIVE_PATH = "pid/model_ema_bf16.pth"


def _scanning_installer(
    app_config: InvokeAIAppConfig, download_queue: DownloadQueueServiceBase, session: Session
) -> ModelInstallService:
    app_config.scan_models_on_startup = True
    logger = InvokeAILogger.get_logger()
    return ModelInstallService(
        app_config=app_config,
        record_store=ModelRecordServiceSQL(create_mock_sqlite_database(app_config, logger), logger),
        download_queue=download_queue,
        event_bus=TestEventService(),
        session=session,
    )


def test_startup_scan_skips_a_checkpoint_it_cannot_register(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
) -> None:
    orphan = mm2_app_config.models_path / _ORPHAN_RELATIVE_PATH
    orphan.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"net.lq_proj.latent_proj.1.weight": torch.zeros(1)}, orphan)
    installer = _scanning_installer(mm2_app_config, mm2_download_queue, mm2_session)

    try:
        installer.start()
        assert installer._startup_error is None
        assert _ORPHAN_RELATIVE_PATH not in {Path(m.path).as_posix() for m in installer.record_store.all_models()}
    finally:
        installer.stop()


@pytest.mark.parametrize(
    ("suffix", "config", "extra_file", "model_type", "registered"),
    [
        ("", {"architectures": ["Qwen3ForCausalLM"], "hidden_size": 2560}, None, ModelType.Qwen3Encoder, "."),
        (
            "_2",
            {"architectures": ["T5EncoderModel"]},
            "model.safetensors.index.json",
            ModelType.T5Encoder,
            ".",
        ),
        (
            "_2",
            {"architectures": ["CLIPTextModelWithProjection"], "hidden_size": 1280},
            None,
            ModelType.CLIPEmbed,
            "text_encoder_2",
        ),
    ],
    ids=["qwen3", "t5", "clip_g"],
)
def test_startup_scan_registers_a_paired_text_encoder_as_one_identified_model(
    mm2_app_config: InvokeAIAppConfig,
    mm2_download_queue: DownloadQueueServiceBase,
    mm2_session: Session,
    suffix: str,
    config: dict[str, object],
    extra_file: str | None,
    model_type: ModelType,
    registered: str,
) -> None:
    folder = mm2_app_config.models_path / "encoder"
    encoder_dir = folder / f"text_encoder{suffix}"
    encoder_dir.mkdir(parents=True)
    (encoder_dir / "config.json").write_text(json.dumps(config))
    save_file({"model.embed_tokens.weight": torch.zeros(1)}, encoder_dir / "model.safetensors")
    if extra_file:
        (encoder_dir / extra_file).write_text("{}")
    (folder / f"tokenizer{suffix}").mkdir()
    (folder / f"tokenizer{suffix}" / "tokenizer_config.json").write_text("{}")
    installer = _scanning_installer(mm2_app_config, mm2_download_queue, mm2_session)

    try:
        installer.start()
        records = installer.record_store.all_models()
        assert [(r.type, (mm2_app_config.models_path / r.path).resolve()) for r in records] == [
            (model_type, (folder / registered).resolve())
        ]
    finally:
        installer.stop()

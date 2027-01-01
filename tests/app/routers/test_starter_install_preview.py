"""Only starter catalog entries can be estimated; no model downloads are queued."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from starlette.exceptions import HTTPException

from invokeai.app.api.routers import model_manager
from invokeai.app.api.routers.model_manager import StarterInstallPreviewRequest, preview_starter_model_installs
from invokeai.backend.model_manager.starter_models.types import StarterModel
from invokeai.backend.model_manager.taxonomy import ModelType


def test_preview_uses_install_volume_and_counts_only_outstanding_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dependency = StarterModel.model_construct(type=ModelType.Main, source="org/shared", name="Encoder")
    installed = StarterModel.model_construct(type=ModelType.Main, source="org/installed", name="Installed")
    paused = StarterModel.model_construct(type=ModelType.Main, source="org/paused", name="Paused")
    main = StarterModel.model_construct(
        type=ModelType.Main, source="org/main", name="Main", dependencies=[dependency, installed, paused]
    )
    monkeypatch.setattr(model_manager, "STARTER_MODELS", [main])
    services = MagicMock()
    services.configuration.models_path = tmp_path
    services.model_manager.store.search_by_attr.return_value = [installed]
    installer = services.model_manager.install
    installer.active_sources_for_preview.return_value = {paused.source}
    installer.estimate_download_size.side_effect = [(123, False), (30, True)]
    monkeypatch.setattr(model_manager.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False)
    disk_usage = MagicMock(return_value=SimpleNamespace(free=99))
    monkeypatch.setattr(model_manager.shutil, "disk_usage", disk_usage)

    preview = preview_starter_model_installs(
        StarterInstallPreviewRequest(
            sources=[dependency.source, installed.source, main.source, dependency.source, paused.source]
        ),
        current_admin=None,
    )

    assert [(d.source, d.known_bytes, d.has_unknown_files) for d in preview.downloads] == [
        (dependency.source, 123, False),
        (main.source, 30, True),
    ]
    assert preview.available_bytes == 99
    disk_usage.assert_called_once_with(tmp_path)
    assert [call.args[0] for call in installer.estimate_download_size.call_args_list] == [
        dependency.source,
        main.source,
    ]


def test_non_catalog_input_is_rejected_before_any_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    services = MagicMock()
    monkeypatch.setattr(model_manager.ApiDependencies, "invoker", SimpleNamespace(services=services), raising=False)
    with pytest.raises(HTTPException) as error:
        preview_starter_model_installs(
            StarterInstallPreviewRequest(sources=["https://example.invalid/model.bin"]), current_admin=None
        )
    assert error.value.status_code == 422
    assert not services.mock_calls

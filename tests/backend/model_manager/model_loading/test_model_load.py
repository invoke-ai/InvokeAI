"""
Test model loading
"""

from pathlib import Path

import pytest

from invokeai.app.services.model_manager import ModelManagerServiceBase
from invokeai.backend.textual_inversion import TextualInversionModelRaw


@pytest.fixture(autouse=True)
def _stable_host_headroom(monkeypatch: pytest.MonkeyPatch):
    """Whether a 10KB test embedding fits must not depend on how much RAM unrelated processes
    happen to hold on the test machine. Integrated-CUDA admission reads live host RAM (right in
    production, ambient here); the budget arithmetic has its own unit tests. Pin the OS sampler to
    a healthy figure. The guard itself stays reachable: pinning the figure is the test's device
    selection, like every other headroom fixture."""
    from invokeai.backend.model_manager.load.model_cache import model_cache as model_cache_module
    from invokeai.backend.model_manager.load.model_cache.torch_module_autocast import (
        weight_streaming as weight_streaming_module,
    )

    healthy = 64 * 1024**3
    monkeypatch.setattr(model_cache_module, "_host_memory_available", lambda: healthy)
    monkeypatch.setattr(weight_streaming_module, "_host_memory_available", lambda: healthy)


def test_loading(mm2_model_manager: ModelManagerServiceBase, embedding_file: Path):
    store = mm2_model_manager.store
    matches = store.search_by_attr(model_name="test_embedding")
    assert len(matches) == 0
    key = mm2_model_manager.install.register_path(embedding_file)
    loaded_model = mm2_model_manager.load.load_model(store.get_model(key))
    assert loaded_model is not None
    assert loaded_model.config.key == key
    with loaded_model as model:
        assert isinstance(model, TextualInversionModelRaw)

    config = mm2_model_manager.store.get_model(key)
    loaded_model_2 = mm2_model_manager.load.load_model(config)

    assert loaded_model.config.key == loaded_model_2.config.key

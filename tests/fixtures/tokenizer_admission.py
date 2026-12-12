"""Exercise cold tokenizer loads with controlled host headroom and cache hits."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import torch

from invokeai.backend.model_manager.load.model_cache.model_cache import ModelCache


class AdmissionCache(ModelCache):
    """Exercise the loader's cold miss, admission, insertion, and subsequent cache hit."""

    def __init__(self, *, integrated: bool, headroom: int):
        super().__init__(
            execution_device="cuda",
            execution_device_working_mem_gb=0,
            enable_partial_loading=False,
            keep_ram_copy_of_weights=True,
            max_ram_cache_size_gb=1,
            shared_cpu_weights=None,
        )
        self.memory_manager.host_admission_applies = lambda: integrated
        self.integrated = integrated
        self.headroom = headroom
        self.requests = []
        self.model = None

    def get_with_first_use_claim(self, **_):
        if self.model is None:
            raise IndexError
        return self.model, None

    def make_room(self, size, *, host_bytes_needed):
        self.requests.append((size, host_bytes_needed))
        return SimpleNamespace(ram_headroom_satisfied=not self.integrated or host_bytes_needed <= self.headroom)

    def put(self, _key, *, model, **_):
        self.model = model


def make_loader(cls, cache):
    loader = object.__new__(cls)
    loader._app_config = SimpleNamespace(log_memory_usage=False)
    loader._logger = MagicMock()
    loader._ram_cache = cache
    loader._torch_dtype = torch.float32
    loader._torch_device = torch.device("cpu")
    loader._get_model_path = lambda config: Path(config.path)
    loader.config_check = None
    return loader

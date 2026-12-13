"""The console-script entry module: the process-wide environment defaults it pins before any heavy import, and the
server's runtime, the startup steps that decide kernels and allocation, which the calibration scripts apply too."""

import asyncio
import importlib
import logging
import os
import sys
import threading
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from invokeai.app.services.config.config_default import InvokeAIAppConfig


@pytest.fixture
def reload_run_app(monkeypatch: pytest.MonkeyPatch):
    """Re-execute ``invokeai.app.run_app``'s module body under a patched environment."""
    import invokeai.app.run_app as run_app

    def reload() -> None:
        importlib.reload(run_app)

    yield reload
    importlib.reload(run_app)


@pytest.mark.parametrize("name, default", [("MIOPEN_FIND_MODE", "FAST"), ("TOKENIZERS_PARALLELISM", "false")])
def test_run_app_sets_environment_defaults(name: str, default: str, monkeypatch: pytest.MonkeyPatch, reload_run_app):
    monkeypatch.delenv(name, raising=False)
    reload_run_app()
    assert os.environ[name] == default


@pytest.mark.parametrize("name", ["MIOPEN_FIND_MODE", "TOKENIZERS_PARALLELISM"])
def test_run_app_keeps_an_explicit_environment_value(name: str, monkeypatch: pytest.MonkeyPatch, reload_run_app):
    monkeypatch.setenv(name, "user-choice")
    reload_run_app()
    assert os.environ[name] == "user-choice"


@pytest.fixture
def runtime_steps(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """The runtime's steps, recorded instead of run, each with the settings it was given; the first also with the
    ``MIOPEN_FIND_MODE`` it ran under. Each does its work on its own platform only, and an explicit allocator
    configuration refuses to apply once torch is imported."""
    from invokeai.app.util import rocm_aotriton, rocm_integrated_gpu, startup_utils, torch_cuda_allocator

    steps: list[tuple] = []

    def hide_integrated_gpus(logger: logging.Logger) -> None:
        steps.append(("hide integrated GPUs", os.environ.get("MIOPEN_FIND_MODE")))

    def configure_allocator(conf: str, logger: logging.Logger) -> None:
        steps.append(("configure the allocator", conf))

    def allocator_default(logger: logging.Logger) -> None:
        steps.append(("the platform's allocator default",))

    def aotriton(setting: str, generation_devices: object, logger: logging.Logger) -> None:
        steps.append(("AOTriton", setting, generation_devices))

    def monkeypatches(attention_backend: str) -> None:
        steps.append(("monkeypatches", attention_backend))

    monkeypatch.setattr(rocm_integrated_gpu, "hide_integrated_gpus_on_rocm_windows", hide_integrated_gpus)
    monkeypatch.setattr(torch_cuda_allocator, "configure_torch_cuda_allocator", configure_allocator)
    monkeypatch.setattr(torch_cuda_allocator, "apply_rocm_windows_allocator_default", allocator_default)
    monkeypatch.setattr(rocm_aotriton, "apply_rocm_aotriton_setting", aotriton)
    monkeypatch.setattr(startup_utils, "apply_monkeypatches", monkeypatches)
    return steps


def _config(**settings) -> InvokeAIAppConfig:
    """A config whose runtime settings each differ from their defaults."""
    return InvokeAIAppConfig(
        rocm_aotriton_experimental="off", generation_devices=["cuda:1"], attention_backend="sage", **settings
    )


@pytest.mark.parametrize(
    "alloc_conf, allocator_step",
    [
        (None, ("the platform's allocator default",)),
        ("backend:cudaMallocAsync", ("configure the allocator", "backend:cudaMallocAsync")),
    ],
    ids=["platform-default", "configured"],
)
def test_the_server_runtime_applies_its_steps_in_the_servers_order(
    runtime_steps: list[tuple], monkeypatch: pytest.MonkeyPatch, alloc_conf, allocator_step
):
    import invokeai.app.run_app as run_app

    monkeypatch.delenv("MIOPEN_FIND_MODE", raising=False)

    run_app.apply_server_runtime(_config(pytorch_cuda_alloc_conf=alloc_conf), logging.getLogger(__name__))

    assert runtime_steps == [
        ("hide integrated GPUs", "FAST"),
        allocator_step,
        ("AOTriton", "off", ["cuda:1"]),
        ("monkeypatches", "sage"),
    ]


@pytest.fixture
def server_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runtime_steps: list[tuple]) -> InvokeAIAppConfig:
    from invokeai.app.services.config import config_default
    from invokeai.app.util import startup_utils
    from invokeai.backend.util.devices import TorchDevice
    from invokeai.frontend.cli.arg_parser import InvokeAIArgs

    config = _config(
        pytorch_cuda_alloc_conf="backend:cudaMallocAsync", custom_nodes_dir=tmp_path, dev_reload=False, base_url=None
    )
    monkeypatch.setattr(InvokeAIArgs, "parse_args", staticmethod(lambda: None))
    monkeypatch.setattr(config_default, "get_config", lambda: config)
    monkeypatch.setattr(TorchDevice, "get_generation_devices_summary", classmethod(lambda cls, devices: "a GPU"))
    monkeypatch.setattr(startup_utils, "find_open_port", lambda port: port)
    return config


class _Started(Exception):
    """Ends a server start once it is as far as a test needs."""


def test_the_server_starts_with_the_runtime_it_gives_the_calibration_scripts(
    server_config: InvokeAIAppConfig, runtime_steps: list[tuple], monkeypatch: pytest.MonkeyPatch
):
    import invokeai.app.run_app as run_app
    from invokeai.app.util import startup_utils

    def started() -> None:
        raise _Started

    monkeypatch.setattr(startup_utils, "register_mime_types", started)
    monkeypatch.setattr(run_app, "get_app", started)

    with pytest.raises(_Started):
        run_app.run_app()
    server = list(runtime_steps)
    runtime_steps.clear()
    run_app.apply_server_runtime(server_config, logging.getLogger(__name__))

    assert server == runtime_steps


@pytest.mark.usefixtures("server_config")
def test_interrupt_stops_services_cancels_tasks_and_joins_the_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    import uvicorn
    from fastapi import FastAPI

    import invokeai.app.run_app as run_app
    from invokeai.app.api.dependencies import ApiDependencies
    from invokeai.app.util import startup_utils
    from invokeai.backend.util.logging import InvokeAILogger

    monkeypatch.delenv("INVOKE_KREA2_SDPA_BACKEND", raising=False)
    monkeypatch.setattr(startup_utils, "register_mime_types", lambda: None)
    monkeypatch.setattr(startup_utils, "check_cudnn", lambda logger: None)
    monkeypatch.setattr(startup_utils, "check_cuda_build_compatibility", lambda logger: None)
    monkeypatch.setattr(uvicorn.Config, "configure_logging", lambda self: None)
    monkeypatch.setattr(InvokeAILogger, "get_logger", lambda name="test", config=None: logging.Logger(name))
    stopped = threading.Event()
    monkeypatch.setattr(ApiDependencies, "shutdown", stopped.set)
    release = asyncio.Event()

    async def serve(self) -> None:
        # Without cancellation the waiter finishes on the next loop turn instead of hanging gather().
        release.set()
        raise KeyboardInterrupt

    monkeypatch.setattr(uvicorn.Server, "serve", serve)
    with closing(asyncio.new_event_loop()) as loop:
        # Importing api_app would create a second loop and register the real socket handlers.
        app = SimpleNamespace(app=FastAPI(), loop=loop, SubPathASGIMiddleware=None)
        monkeypatch.setitem(sys.modules, "invokeai.app.api_app", app)
        pending = loop.create_task(release.wait())
        worker = loop.run_until_complete(asyncio.to_thread(threading.current_thread))
        # An idle worker can also exit during loop.close(), even if graceful shutdown was skipped.
        shutdown_executor = AsyncMock(wraps=loop.shutdown_default_executor)
        monkeypatch.setattr(loop, "shutdown_default_executor", shutdown_executor)

        run_app.run_app()

        assert stopped.is_set()
        assert pending.cancelled()
        shutdown_executor.assert_awaited_once()
        assert not worker.is_alive()
        assert loop.is_closed()

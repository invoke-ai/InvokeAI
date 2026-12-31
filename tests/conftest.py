# conftest.py is a special pytest file. Fixtures defined in this file will be accessible to all tests in this directory
# without needing to explicitly import them. (https://docs.pytest.org/en/6.2.x/fixture.html)
import logging
import os
import re
import tempfile

# The suite works in a root of its own, never in an installation the environment names or implies (the active venv's
# parent, ~/invokeai): opening a database migrates it, and migrations 11, 12 and 24 delete files below the models
# directory. Variables that put a directory, the database or the log elsewhere are blanked, which the config ignores.
# Set before the imports below, for the reason given next. Each xdist worker has its own root.
os.environ["INVOKEAI_ROOT"] = (_SUITE_ROOT := os.path.realpath(tempfile.mkdtemp(prefix="invokeai-test-root-")))
os.environ.update(
    {name: "" for name in os.environ if re.fullmatch(r"INVOKEAI_(\w+_DIR|DB_URL|LOG_HANDLERS)", name.upper())}
)

# Multiuser is the app's default; the suite tests single-user behavior unless a test passes `multiuser=True`, which
# beats this environment value. Set before the imports below: some read `get_config()` at import time, which caches it.
os.environ.setdefault("INVOKEAI_MULTIUSER", "false")

import shutil
import sys
import warnings
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from invokeai.app.services.auth import password_utils
from invokeai.app.services.board_image_records.board_image_records_default import BoardImageRecordStorage
from invokeai.app.services.board_records.board_records_default import BoardRecordStorage
from invokeai.app.services.board_video_records.board_video_records_default import BoardVideoRecordStorage
from invokeai.app.services.boards.boards_default import BoardService
from invokeai.app.services.bulk_download.bulk_download_default import BulkDownloadService
from invokeai.app.services.client_state_persistence.client_state_persistence_default import ClientStatePersistence
from invokeai.app.services.config.config_default import InvokeAIAppConfig
from invokeai.app.services.download import download_default
from invokeai.app.services.external_generation.external_generation_default import ExternalGenerationService
from invokeai.app.services.gallery.gallery_default import GalleryService
from invokeai.app.services.image_index import image_index_default
from invokeai.app.services.image_index.image_index_default import ImageIndexService
from invokeai.app.services.image_index.image_index_records_default import ImageIndexRecords
from invokeai.app.services.image_records.image_records_default import ImageRecordStorage
from invokeai.app.services.images.images_default import ImageService
from invokeai.app.services.intermediates.intermediates_default import IntermediatesService
from invokeai.app.services.intermediates.intermediates_records_default import IntermediatesRecords
from invokeai.app.services.invocation_cache.invocation_cache_memory import MemoryInvocationCache
from invokeai.app.services.invocation_services import InvocationServices
from invokeai.app.services.invocation_stats.invocation_stats_default import InvocationStatsService
from invokeai.app.services.invoker import Invoker
from invokeai.app.services.model_install import model_install_default
from invokeai.app.services.project_records.project_records_default import ProjectRecordsStorage
from invokeai.app.services.shared.database.database import Database
from invokeai.app.services.system_prompt_records.system_prompt_records_default import (
    SystemPromptRecordsStorage,
)
from invokeai.app.services.users.users_default import UserService
from invokeai.app.services.video_records.video_records_default import VideoRecordStorage
from invokeai.app.services.wildcard_records.wildcard_records_default import WildcardRecordsStorage
from invokeai.app.services.workflow_records.workflow_records_default import WorkflowRecordsStorage
from invokeai.backend.util.devices import install_cuda_stream_capture_shim
from invokeai.backend.util.logging import InvokeAILogger
from tests.backend.model_manager.model_manager_fixtures import *  # noqa: F403
from tests.fixtures.database import (  # noqa: F401
    _external_application_schema,
    _external_test_schema,
    _migrated_sqlite,
    database,
    empty_database,
    external_test_db_url,
)
from tests.fixtures.model_offload import offload_race  # noqa: F401
from tests.fixtures.races import lost_races  # noqa: F401
from tests.fixtures.sqlite_database import create_mock_sqlite_database  # noqa: F401
from tests.test_nodes import TestEventService

# Splits CI runs by test file (`--shard`); inert without that option.
pytest_plugins = ["tests.sharding"]

# Real Transformers CPU forwards need the same Windows CUDA workaround as app startup.
install_cuda_stream_capture_shim()

# torch's own SDPA priority order, read as the session starts and before anything in it installs one. It is torch's
# state, not code under test, and its layout differs by release, so `sdpa_orders` picks literal expectations by it.
try:
    _TORCH_SDPA_ORDER_AT_START: tuple[SDPBackend, ...] | None = tuple(
        SDPBackend(backend) for backend in torch._C._get_sdp_priority_order()
    )
except Exception:  # a torch that renamed its private priority API; `sdpa_orders` skips
    _TORCH_SDPA_ORDER_AT_START = None

_FLASH, _EFFICIENT, _MATH, _CUDNN, _OVERRIDEABLE = (
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.OVERRIDEABLE,
)
# Each layout of torch's own order the suite knows -> the order once InvokeAI's ranking is installed on it.
_INSTALLED_SDPA_ORDER_BY_TORCH_ORDER = {
    # torch 2.8 and newer: all five backends.
    (_FLASH, _EFFICIENT, _MATH, _CUDNN, _OVERRIDEABLE): (_FLASH, _CUDNN, _EFFICIENT, _MATH, _OVERRIDEABLE),
    # torch 2.7 (macOS, Linux aarch64): a five-slot array initialised with four backends, so the last slot is 0,
    # which is MATH again. The four ranked entries are written over the first four slots and the fifth stays.
    (_FLASH, _EFFICIENT, _MATH, _CUDNN, _MATH): (_FLASH, _CUDNN, _EFFICIENT, _MATH, _MATH),
}
# The same layouts -> the order once `attention_backend` pins each kernel ahead of InvokeAI's ranking.
_PINNED_SDPA_ORDERS_BY_TORCH_ORDER = {
    (_FLASH, _EFFICIENT, _MATH, _CUDNN, _OVERRIDEABLE): {
        _FLASH: (_FLASH, _CUDNN, _EFFICIENT, _MATH, _OVERRIDEABLE),
        _CUDNN: (_CUDNN, _FLASH, _EFFICIENT, _MATH, _OVERRIDEABLE),
        _EFFICIENT: (_EFFICIENT, _FLASH, _CUDNN, _MATH, _OVERRIDEABLE),
        _MATH: (_MATH, _FLASH, _CUDNN, _EFFICIENT, _OVERRIDEABLE),
    },
    # Here, too, only the four ranked slots are written, and the fifth stays MATH.
    (_FLASH, _EFFICIENT, _MATH, _CUDNN, _MATH): {
        _FLASH: (_FLASH, _CUDNN, _EFFICIENT, _MATH, _MATH),
        _CUDNN: (_CUDNN, _FLASH, _EFFICIENT, _MATH, _MATH),
        _EFFICIENT: (_EFFICIENT, _FLASH, _CUDNN, _MATH, _MATH),
        _MATH: (_MATH, _FLASH, _CUDNN, _EFFICIENT, _MATH),
    },
}


def pytest_configure(config: pytest.Config) -> None:
    # INVOKEAI_TEST_WITHOUT_FFMPEG=1 reproduces the windows-cpu runner, where no ffmpeg build can load, so a test that
    # needs ffmpeg without the `ffmpeg` mark fails here too. Runs in every xdist worker, before any test decodes video.
    if os.environ.get("INVOKEAI_TEST_WITHOUT_FFMPEG") != "1":
        return
    import imageio_ffmpeg._utils

    # get_ffmpeg_exe() returns IMAGEIO_FFMPEG_EXE untested, then auto-detects; finding nothing makes it raise.
    os.environ.pop("IMAGEIO_FFMPEG_EXE", None)
    assert hasattr(imageio_ffmpeg._utils, "_get_ffmpeg_exe"), "imageio-ffmpeg changed its lookup; update this hook"
    imageio_ffmpeg._utils._get_ffmpeg_exe = lambda: None
    # OpenCV reads backend priorities on first use; 0 disables its bundled ffmpeg backend.
    os.environ["OPENCV_VIDEOIO_PRIORITY_FFMPEG"] = "0"


def pytest_unconfigure() -> None:
    # The directory made above, never the one the variable names by now: that could be an installation.
    shutil.rmtree(_SUITE_ROOT, ignore_errors=True)


# Fixtures that put a test on the backend under test, which `-m uses_database` selects.
_DATABASE_FIXTURES = {"empty_database", "database"}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    # tryfirst: the marks must exist before `-m` deselects by them.
    external = external_test_db_url() is not None
    for item in items:
        if _DATABASE_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.uses_database)
        if external and item.get_closest_marker("sqlite_only") is not None:
            item.add_marker(pytest.mark.skip(reason="needs SQLite, but INVOKEAI_TEST_DB_URL names another backend"))


@pytest.fixture(autouse=True)
def _clear_deferred_empty_cache():
    """`TorchDevice._empty_cache_deferred` is process-global: a test that exercises a peer-aware
    skip must not make a later test perform a real (GPU-initializing) empty_cache."""
    from invokeai.backend.util.devices import TorchDevice

    TorchDevice._empty_cache_deferred.clear()
    yield
    TorchDevice._empty_cache_deferred.clear()


@pytest.fixture(autouse=True)
def _cuda_free_memory_from_the_test_not_the_card(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under Windows `TorchDevice.cuda_mem_get_info` caps torch's free figure by NVML's, read from the real card at
    the fake device's index. Tests that fake torch's figures would then depend on what else runs on the machine.
    They start with NVML unknown; tests of the cap set what NVML reports."""
    from invokeai.backend.util import nvml

    monkeypatch.setattr(nvml, "free_memory", lambda device: None)


@pytest.fixture
def preserve_sdpa_priority_order():
    """torch's SDPA priority order is process-global, and an xdist worker runs arbitrary files in one process.

    For tests that change it -- `apply_monkeypatches` and `install_default_sdpa_priority` do -- so a later test does
    not pick kernels by an order it never asked for.
    """
    saved = torch._C._get_sdp_priority_order()
    yield
    torch._C._set_sdp_priority_order(saved)


class SdpaOrders(NamedTuple):
    # torch's own order, which demoting cuDNN gives back.
    torch_own: list[SDPBackend]
    # The order once `install_default_sdpa_priority` has ranked flash, cuDNN, memory-efficient and math first.
    installed: list[SDPBackend]
    # The order once `install_default_sdpa_priority(pinned)` has ranked each kernel ahead of that.
    pinned: dict[SDPBackend, list[SDPBackend]]


@pytest.fixture
def sdpa_orders() -> SdpaOrders:
    """The literal SDPA priority orders a test expects on this torch, chosen by the layout of torch's own order."""
    installed = _INSTALLED_SDPA_ORDER_BY_TORCH_ORDER.get(_TORCH_SDPA_ORDER_AT_START)
    pinned = _PINNED_SDPA_ORDERS_BY_TORCH_ORDER.get(_TORCH_SDPA_ORDER_AT_START)
    if _TORCH_SDPA_ORDER_AT_START is None or installed is None or pinned is None:
        layout = None if _TORCH_SDPA_ORDER_AT_START is None else [b.name for b in _TORCH_SDPA_ORDER_AT_START]
        pytest.skip(
            f"torch {torch.__version__} has an SDPA priority order the suite has no expectations for ({layout}); "
            "add its layout to _INSTALLED_SDPA_ORDER_BY_TORCH_ORDER and _PINNED_SDPA_ORDERS_BY_TORCH_ORDER in "
            "tests/conftest.py"
        )
    return SdpaOrders(
        torch_own=list(_TORCH_SDPA_ORDER_AT_START),
        installed=list(installed),
        pinned={kernel: list(order) for kernel, order in pinned.items()},
    )


@pytest.fixture(scope="session")
def cpu_flash_serves_grouped_query_attention() -> bool:
    """Whether this torch's CPU flash kernel takes grouped-query attention. torch 2.7's does not.

    Asked by running it, with only flash enabled, so the answer comes from torch and not from the code under
    test. A refusal arrives as warnings ahead of the error; they are this probe's own, so they are muted.
    """
    query, key_value = torch.zeros(1, 4, 8, 16), torch.zeros(1, 2, 8, 16)
    try:
        with warnings.catch_warnings(), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            warnings.simplefilter("ignore")
            torch._C._nn.scaled_dot_product_attention(query, key_value, key_value, enable_gqa=True)
    except RuntimeError:
        return False
    return True


_PRODUCTION_BCRYPT_ROUNDS = password_utils.BCRYPT_ROUNDS


@pytest.fixture(autouse=True)
def _cheap_password_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """At the production cost factor every user a test creates or logs in costs a fifth of a second, which
    was most of the multiuser router tests' run time. Cost-4 hashes still round-trip, and stored cost-12
    hashes still verify. Tests about the cost itself request `production_password_hashing`."""
    monkeypatch.setattr(password_utils, "BCRYPT_ROUNDS", 4)


@pytest.fixture
def production_password_hashing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Hash at the production cost factor, for tests that assert or measure it."""
    monkeypatch.setattr(password_utils, "BCRYPT_ROUNDS", _PRODUCTION_BCRYPT_ROUNDS)


@pytest.fixture(autouse=True)
def _fast_service_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    """Idle service workers poll their queues once a second, so every stop() in a fixture teardown waited up to
    that long. Shortening the intervals keeps the same loops and orderings; it only removes the idle wait."""
    monkeypatch.setattr(download_default, "_QUEUE_POLL_SECONDS", 0.02)
    monkeypatch.setattr(model_install_default, "_INSTALL_QUEUE_POLL_SECONDS", 0.02)
    monkeypatch.setattr(image_index_default, "_POLL_SECONDS", 0.02)
    # Tests drive back-to-back fits of one scope; the refit cooldown would park them.
    monkeypatch.setattr(image_index_default, "_PROJECTION_REFIT_COOLDOWN_FLOOR_SECONDS", 0.0)
    monkeypatch.setattr(image_index_default, "_PROJECTION_REFIT_COOLDOWN_MULTIPLIER", 0.0)


@pytest.fixture(autouse=True)
def _working_memory_platform_from_the_test_not_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """A working-memory estimate prices the allocator torch is configured with and the OS it runs on. Read from the
    host, a developer's `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` or a Windows runner moves every expected
    value. Tests start from no allocator configuration on Linux and set what they are about."""
    from invokeai.backend.working_memory import platform

    for var in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(platform, "_host_os", lambda: "linux")


@pytest.fixture
def mock_sqlite_database() -> Database:
    """The in-memory database behind `mock_services`, for tests that need SQL of their own or a service that
    `mock_services` leaves out (the session queue)."""
    return create_mock_sqlite_database(InvokeAIAppConfig(use_memory_db=True), InvokeAILogger.get_logger())


@pytest.fixture
def mock_services(mock_sqlite_database: Database) -> InvocationServices:
    # Image indexing is on by default, but `model_manager` below is None: starting
    # the indexer against these stub services would fail while resolving the
    # embedding model. Tests that exercise the index enable it themselves.
    configuration = InvokeAIAppConfig(use_memory_db=True, node_cache_size=0, image_index_enabled=False)
    logger = InvokeAILogger.get_logger()
    db = mock_sqlite_database

    # NOTE: none of these are actually called by the test invocations
    return InvocationServices(
        board_image_records=BoardImageRecordStorage(db),
        board_images=None,  # type: ignore
        board_records=BoardRecordStorage(db),
        boards=BoardService(),
        bulk_download=BulkDownloadService(),
        configuration=configuration,
        database=db,
        events=TestEventService(),
        image_files=None,  # type: ignore
        image_records=ImageRecordStorage(db),
        images=ImageService(),
        invocation_cache=MemoryInvocationCache(max_cache_size=0),
        logger=logging,  # type: ignore
        model_images=None,  # type: ignore
        model_manager=None,  # type: ignore
        download_queue=None,  # type: ignore
        external_generation=ExternalGenerationService({}, logger),
        names=None,  # type: ignore
        performance_statistics=InvocationStatsService(),
        session_processor=None,  # type: ignore
        session_queue=None,  # type: ignore
        urls=None,  # type: ignore
        workflow_records=WorkflowRecordsStorage(db),
        tensors=None,  # type: ignore
        conditioning=None,  # type: ignore
        style_preset_records=None,  # type: ignore
        style_preset_image_files=None,  # type: ignore
        system_prompt_records=SystemPromptRecordsStorage(db),
        workflow_thumbnails=None,  # type: ignore
        model_relationship_records=None,  # type: ignore
        model_relationships=None,  # type: ignore
        client_state_persistence=ClientStatePersistence(db),
        project_records=ProjectRecordsStorage(db),
        users=UserService(db),
        wildcard_records=WildcardRecordsStorage(db),
        videos=None,  # type: ignore
        video_files=None,  # type: ignore
        video_records=VideoRecordStorage(db),
        board_video_records=BoardVideoRecordStorage(db),
        # Real SQLite-backed gallery service: the virtual-boards router reads dates and
        # per-date item names through it, and MagicMock cannot exercise the filter SQL.
        gallery=GalleryService(db),
        image_index_records=ImageIndexRecords(db),
        image_index=ImageIndexService(),
        intermediates=IntermediatesService(records=IntermediatesRecords(db), logger=logger),
    )


@pytest.fixture()
def mock_invoker(mock_services: InvocationServices) -> Invoker:
    return Invoker(services=mock_services)


@pytest.fixture(scope="module")
def invokeai_root_dir(tmp_path_factory) -> Path:
    root_template = Path(__file__).parent.resolve() / "backend/model_manager/data/invokeai_root"
    temp_dir: Path = tmp_path_factory.mktemp("data") / "invokeai_root"
    shutil.copytree(root_template, temp_dir)
    return temp_dir


# --- Peak memory reporting -------------------------------------------------------------------
#
# Running the suite across xdist workers multiplies its memory footprint, and the failure mode is
# silent: the runner is killed mid-run, so there is no summary, no failing test and no clue which
# file was responsible. Reporting each worker's peak turns a future blow-up into a number that
# moves in the CI log before it takes a runner down. `--max-worker-restart=0` in the workflow
# makes the death itself fail the run immediately rather than after sixteen restarts.

_worker_peak_rss: dict[str, int] = {}


def _peak_rss_bytes() -> int:
    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    return peak if sys.platform == "darwin" else peak * 1024


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Hands this worker's peak to the controller; `workeroutput` exists only in a worker."""
    output = getattr(session.config, "workeroutput", None)
    if output is not None:
        output["peak_rss_bytes"] = _peak_rss_bytes()


def pytest_testnodedown(node, error) -> None:  # noqa: ANN001  # xdist types are not exported
    peak = getattr(node, "workeroutput", {}).get("peak_rss_bytes")
    if peak is not None:
        _worker_peak_rss[node.gateway.id] = peak


def pytest_terminal_summary(terminalreporter) -> None:  # noqa: ANN001
    if not _worker_peak_rss:
        return
    peaks = _worker_peak_rss.values()
    terminalreporter.write_line(
        f"peak RSS: {max(peaks) / 2**30:.2f}GB worst worker, "
        f"{sum(peaks) / 2**30:.2f}GB summed over {len(_worker_peak_rss)} workers"
    )

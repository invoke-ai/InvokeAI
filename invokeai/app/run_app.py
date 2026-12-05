import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invokeai.app.services.config.config_default import InvokeAIAppConfig

# Suppress the HuggingFace tokenizers fork-after-parallelism warning. The Rust
# ``tokenizers`` library warms a thread pool the first time a tokenizer is used
# (e.g. the UMT5 / T5 text encoder during Wan / FLUX / SD3 conditioning), then
# complains every time we fork() afterwards — which we do, on every MP4 encode,
# because imageio's FFMPEG plugin shells out to ffmpeg via subprocess.Popen.
# The warning is harmless (the child correctly falls back to single-threaded
# tokenization before exec()) but it spams the log on every video generation.
#
# This MUST execute before any HF library is imported. The pyproject console-script
# (``invokeai-web = invokeai.app.run_app:run_app``) reaches this module first via
# ``from invokeai.app.run_app import run_app``, so setting the env var at module
# level — not inside ``run_app()`` — guarantees it lands before any transitive HF
# import. Use ``setdefault`` so anyone who explicitly exports ``true`` upstream
# keeps their value.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _default_miopen_find_mode() -> None:
    """ROCm: run MIOpen's convolution-kernel search in FAST mode.

    The default mode benchmarks every candidate kernel the first time a convolution shape is seen, which on a VAE-shaped
    workload (many layers x spatial tiles x temporal chunks, separately per dtype) costs minutes of "warm-up" per new
    shape set, and torch's MIOpen ``chooseAlgorithm`` falls back to a *global* ``emptyCache`` whenever a candidate's
    workspace allocation fails - on multi-GPU installs that convoys the peer device mid-step (see
    ``install_peer_aware_empty_cache``). FAST looks the shape up in MIOpen's find-db and takes the first viable kernel
    otherwise; with a warmed find-db the difference in kernel quality is negligible. On CUDA/CPU/MPS builds MIOpen is
    absent and the variable is inert. ``setdefault`` keeps an explicitly exported value (e.g.
    ``MIOPEN_FIND_MODE=NORMAL`` to re-tune the find-db).
    """
    os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")


# MIOpen reads the variable when it is first used, so, like the tokenizer flag, it is set at module level - before torch
# is even imported - rather than inside ``run_app()``, so no early import can run a convolution ahead of it.
# `apply_server_runtime` repeats it as its first step, so that function states the whole runtime; ``setdefault`` makes
# the repeat a no-op.
_default_miopen_find_mode()


def _configure_torch_environment(config: "InvokeAIAppConfig", logger: logging.Logger) -> None:
    """What torch, HIP and MIOpen read once, when they initialize, as `config` sets it: the first part of the server's
    runtime (`apply_server_runtime`). Must run before torch is imported, which its last step does."""
    from invokeai.app.util.rocm_integrated_gpu import hide_integrated_gpus_on_rocm_windows
    from invokeai.app.util.torch_cuda_allocator import (
        apply_rocm_windows_allocator_default,
        configure_torch_cuda_allocator,
    )

    _default_miopen_find_mode()

    # Before torch is imported anywhere: HIP reads its device list once, when torch initializes it, and an explicit
    # allocator configuration below imports torch. Runs a short child process on Windows ROCm.
    hide_integrated_gpus_on_rocm_windows(logger)

    # Configure the torch CUDA memory allocator.
    # NOTE: It is important that this happens before torch is imported.
    if config.pytorch_cuda_alloc_conf:
        configure_torch_cuda_allocator(config.pytorch_cuda_alloc_conf, logger)
    else:
        apply_rocm_windows_allocator_default(logger)

    # Decide on AOTriton's experimental attention kernels before anything can run attention: torch reads the switch
    # once, at its first fused-kernel check, and the server already runs attention while starting up. This imports
    # torch, so it comes after the allocator configuration.
    from invokeai.app.util.rocm_aotriton import apply_rocm_aotriton_setting

    apply_rocm_aotriton_setting(config.rocm_aotriton_experimental, config.generation_devices, logger)


def apply_server_runtime(config: "InvokeAIAppConfig", logger: logging.Logger) -> None:
    """Give this process the server's kernels and allocation, for a process that measures what the server runs (the
    working-memory calibration scripts). Must run before torch is imported.

    The steps, in the server's order (`run_app`), with `config`'s settings:

    1. ``MIOPEN_FIND_MODE`` defaults to FAST.
    2. On ROCm under Windows, integrated GPUs are hidden from HIP.
    3. The allocator: ``pytorch_cuda_alloc_conf``, or without one the platform's default (expandable segments for ROCm
       on Windows).
    4. AOTriton's experimental attention kernels, as ``rocm_aotriton_experimental`` decides.
    5. The monkeypatches, the ROCm SDPA guard among them, with ``attention_backend`` (`apply_monkeypatches`).

    Between 4 and 5 the server imports its invocations, logs its device and finds its port. The invocations' modules bind
    library functions there, before the monkeypatches: one that binds a patched function by name at import keeps the
    unpatched one in the server (PiD's ``scaled_dot_product_attention``), where a module imported after this function
    binds the patched one.
    """
    _configure_torch_environment(config, logger)

    from invokeai.app.util.startup_utils import apply_monkeypatches

    apply_monkeypatches(config.attention_backend)


def get_app():
    """Import the app and event loop. We wrap this in a function to more explicitly control when it happens, because
    importing from api_app does a bunch of stuff - it's more like calling a function than importing a module.
    """
    from invokeai.app.api_app import app, loop

    return app, loop


def build_server_app(app: Any, app_config: "InvokeAIAppConfig") -> Any:
    """Wrap `app` for uvicorn: proxy sign-in identity, forwarded headers, then the sub-path rewrite.

    uvicorn -> ProxyIdentityMiddleware (only with proxy sign-in) -> ProxyHeadersMiddleware -> SubPathASGIMiddleware
    (only with `base_url`) -> `app`. uvicorn must be started with `proxy_headers=False`: it would otherwise wrap its own
    X-Forwarded-* handling around everything, and the identity middleware could no longer see the real TCP peer.
    """
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    from invokeai.app.api.proxy_identity import ProxyIdentityMiddleware, is_proxy_auth_enabled

    # When running behind a reverse proxy that serves the app under a sub-path (e.g. `/invoke`),
    # wrap the app so route matching and openapi/docs work for both proxy styles (strip & preserve).
    # Only enabled when `base_url` is set, so default installations are unaffected.
    if app_config.base_url:
        from invokeai.app.api_app import SubPathASGIMiddleware

        app = SubPathASGIMiddleware(app, app_config.base_url)
        trusted_hosts = app_config.forwarded_allow_ips
    else:
        # What uvicorn itself uses when it is not given `forwarded_allow_ips`.
        trusted_hosts = os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1")

    app = ProxyHeadersMiddleware(app, trusted_hosts=trusted_hosts)
    if is_proxy_auth_enabled(app_config):
        app = ProxyIdentityMiddleware.from_config(app, app_config)
    return app


def build_uvicorn_config(asgi_app: Any, app_config: "InvokeAIAppConfig") -> Any:
    """The server's uvicorn configuration around `build_server_app`'s result.

    `proxy_headers=False` is required: uvicorn would otherwise wrap its own X-Forwarded-For handling around the whole
    app, so the identity middleware would see a peer any client could choose.
    """
    import uvicorn

    return uvicorn.Config(
        app=asgi_app,
        host=app_config.host,
        port=app_config.port,
        loop="asyncio",
        log_level=app_config.log_level_network,
        ssl_certfile=app_config.ssl_certfile,
        ssl_keyfile=app_config.ssl_keyfile,
        proxy_headers=False,
    )


def run_app() -> None:
    """The main entrypoint for the app."""
    import asyncio
    import sys
    import threading
    import traceback

    from invokeai.frontend.cli.arg_parser import InvokeAIArgs

    # Parse the CLI arguments before doing anything else, which ensures CLI args correctly override settings from other
    # sources like `invokeai.yaml` or env vars.
    InvokeAIArgs.parse_args()

    import uvicorn

    from invokeai.app.services.config.config_default import get_config
    from invokeai.backend.util.logging import InvokeAILogger

    # Load config.
    app_config = get_config()

    logger = InvokeAILogger.get_logger(config=app_config)

    from invokeai.app.api.proxy_identity import ProxyAuthConfigError, check_proxy_auth_config

    try:
        check_proxy_auth_config(app_config)
    except ProxyAuthConfigError as e:
        logger.error(str(e))
        raise SystemExit(2) from None

    from invokeai.app.services.auth.oidc import OidcConfigError, check_oidc_config

    try:
        check_oidc_config(app_config)
    except OidcConfigError as e:
        logger.error(str(e))
        raise SystemExit(2) from None

    # The server's runtime (`apply_server_runtime`) in its two parts, around the startup steps below that need torch:
    # first what torch, HIP and MIOpen read when they initialize, before torch is imported anywhere.
    _configure_torch_environment(app_config, logger)

    # This import must happen after the allocator is configured, because the module imports torch.
    from invokeai.app.invocations.baseinvocation import InvocationRegistry
    from invokeai.app.invocations.load_custom_nodes import load_custom_nodes
    from invokeai.backend.util.devices import TorchDevice

    torch_device_name = TorchDevice.get_generation_devices_summary(app_config.generation_devices)
    logger.info(f"Using torch device: {torch_device_name}")

    # Import from startup_utils here to avoid importing torch before the allocator is configured.
    from invokeai.app.util.startup_utils import (
        apply_monkeypatches,
        check_cuda_build_compatibility,
        check_cudnn,
        describe_torch_build,
        enable_dev_reload,
        find_open_port,
        register_mime_types,
    )
    from invokeai.backend.krea2.attention import resolve_krea2_sdpa_backends

    logger.info(describe_torch_build())

    # Find an open port, and modify the config accordingly.
    first_open_port = find_open_port(app_config.port)
    if app_config.port != first_open_port:
        orig_config_port = app_config.port
        app_config.port = first_open_port
        logger.warning(f"Port {orig_config_port} is already in use. Using port {app_config.port}.")

    # The runtime's second part: the monkeypatches, once the invocations are imported.
    apply_monkeypatches(app_config.attention_backend)

    # Miscellaneous startup tasks.
    register_mime_types()
    check_cudnn(logger)
    check_cuda_build_compatibility(logger)
    # Fail here rather than inside a generation: the value is read per generation, so a typo would
    # otherwise surface as a failed queue item minutes after the server came up.
    resolve_krea2_sdpa_backends()

    # Initialize the app and event loop.
    app, loop = get_app()

    from invokeai.app.api.trusted_routes import TrustedRouteGuard, get_original_frontend, snapshot_core_routes

    trusted_routes = snapshot_core_routes(app)
    trusted_frontend = get_original_frontend(app)

    # Load custom nodes. This must be done after importing the Graph class, which itself imports all modules from the
    # invocations module. The ordering here is implicit, but important - we want to load custom nodes after all the
    # core nodes have been imported so that we can catch when a custom node clobbers a core node.
    load_custom_nodes(custom_nodes_path=app_config.custom_nodes_path, logger=logger)

    # Check all invocations and ensure their outputs are registered.
    for invocation in InvocationRegistry.get_invocation_classes():
        invocation_type = invocation.get_type()
        output_annotation = invocation.get_output_annotation()
        if output_annotation not in InvocationRegistry.get_output_classes():
            logger.warning(
                f'Invocation "{invocation_type}" has unregistered output class "{output_annotation.__name__}"'
            )

    if app_config.dev_reload:
        # load_custom_nodes seems to bypass jurrigged's import sniffer, so be sure to call it *after* they're already
        # imported.
        enable_dev_reload(custom_nodes_path=app_config.custom_nodes_path)

    asgi_app = build_server_app(
        TrustedRouteGuard(app=app, routes=trusted_routes, frontend=trusted_frontend), app_config
    )

    config = build_uvicorn_config(asgi_app, app_config)
    server = uvicorn.Server(config)

    # replace uvicorn's loggers with InvokeAI's for consistent appearance
    uvicorn_logger = InvokeAILogger.get_logger("uvicorn")
    uvicorn_logger.handlers.clear()
    for hdlr in logger.handlers:
        uvicorn_logger.addHandler(hdlr)

    try:
        loop.run_until_complete(server.serve())
        if not server.started:
            # The app refused to start (its log says why, e.g. a database another process serves); uvicorn returns
            # normally, so name the failure to whatever runs this process. 3 is uvicorn's own startup-failure code.
            raise SystemExit(3)
    except KeyboardInterrupt:
        logger.info("InvokeAI shutting down...")
        # Gracefully shut down services (e.g. model download and install managers) so that any
        # active work is completed or cleanly cancelled before the process exits.
        from invokeai.app.api.dependencies import ApiDependencies

        ApiDependencies.shutdown()

        # Cancel any pending asyncio tasks (e.g. socket.io ping tasks) so that loop.close() does
        # not emit "Task was destroyed but it is pending!" warnings for each one.
        pending = [t for t in asyncio.all_tasks(loop) if not t.done()]
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))

        # Shut down the asyncio default thread executor. asyncio.to_thread() (used e.g. in the
        # session queue for SQLite operations during generation) creates non-daemon threads via the
        # event loop's default ThreadPoolExecutor. Without this call those threads remain alive and
        # cause threading._shutdown() to hang indefinitely after the process's main code finishes.
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()

        # After graceful shutdown, log any non-daemon threads that are still alive. These are the
        # threads that will cause Python's threading._shutdown() to block, preventing the process
        # from exiting cleanly. This helps identify threads that need to be fixed or joined.
        frames = sys._current_frames()
        for thread in threading.enumerate():
            if thread.daemon or thread is threading.main_thread():
                continue
            frame = frames.get(thread.ident)
            stack = "".join(traceback.format_stack(frame)) if frame else "(no frame available)"
            logger.warning(
                f"Non-daemon thread still alive after shutdown: {thread.name!r} "
                f"(ident={thread.ident})\nStack trace:\n{stack}"
            )

from pathlib import Path

from starlette.applications import Starlette

from invokeai.app.api.no_cache_staticfiles import NoCacheStaticFiles


def mount_frontend(app: Starlette, frontend_root: Path) -> None:
    """Mount documentation assets before the catch-all SPA route, even when the UI is unbuilt."""
    app.mount("/static", NoCacheStaticFiles(directory=frontend_root / "static"), name="static")
    app.mount("/", NoCacheStaticFiles(directory=frontend_root / "dist", html=True), name="ui")

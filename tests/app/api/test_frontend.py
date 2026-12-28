from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
from starlette.testclient import TestClient

from invokeai.app.api.frontend import mount_frontend


@pytest.fixture
def frontend_root(tmp_path: Path) -> Path:
    root = tmp_path / "web"
    bundle = root / "dist"
    (bundle / "assets").mkdir(parents=True)
    (bundle / "index.html").write_text("frontend")
    (bundle / "assets" / "main.js").write_text("console.log('frontend')")
    (root / "static" / "docs").mkdir(parents=True)
    (root / "static" / "docs" / "invoke-favicon-docs.svg").write_text("<svg>docs favicon</svg>")
    return root


@pytest.mark.parametrize("prefix", ["", "/invoke"])
def test_launch_serves_bundle_and_preserves_api_and_docs(frontend_root: Path, prefix: str) -> None:
    app = Starlette(routes=[Route("/api/ping", lambda request: PlainTextResponse("backend"))])
    mount_frontend(app, frontend_root)
    host = Starlette(routes=[Mount(prefix, app=app)]) if prefix else app
    with TestClient(host) as client:
        for path in ["/", "/projects/example"]:
            response = client.get(f"{prefix}{path}")
            assert response.status_code == 200
            assert response.text == "frontend"
            assert "no-store" in response.headers["cache-control"]
        assert client.get(f"{prefix}/assets/main.js").text == "console.log('frontend')"
        favicon = client.get(f"{prefix}/static/docs/invoke-favicon-docs.svg")
        assert favicon.status_code == 200
        assert favicon.text == "<svg>docs favicon</svg>"
        assert client.get(f"{prefix}/static/missing.svg").status_code == 404
        assert client.get(f"{prefix}/api/ping").text == "backend"


def test_missing_bundle_preserves_docs(frontend_root: Path) -> None:
    (frontend_root / "dist").rename(frontend_root.parent / "old-dist")
    app = Starlette()
    with pytest.raises(RuntimeError, match="dist"):
        mount_frontend(app, frontend_root)
    with TestClient(app) as client:
        assert client.get("/").status_code == 404
        assert client.get("/static/docs/invoke-favicon-docs.svg").text == "<svg>docs favicon</svg>"

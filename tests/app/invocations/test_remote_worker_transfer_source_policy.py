"""Remote Worker transfer authorization is separate from ordinary model downloads."""

import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from invokeai.app.invocations.remote_worker import diffusers_transfer as receiver
from invokeai.app.invocations.remote_worker.model_transfer import _bind_transfer_server
from invokeai.app.util.remote_worker_security import RemoteWorkerPolicyError, TransferSourcePolicy

TOKEN = "A" * 43


def test_trusted_lan_source_uses_no_allowlist():
    destination = TransferSourcePolicy([], {}, mode="trusted_lan").authorize(f"http://192.168.1.10:49152/{TOKEN}")
    destination.check_peer("192.168.1.10", 49152)
    assert destination.base_path == f"/{TOKEN}"


@pytest.mark.parametrize("host", ["127.0.0.1", "169.254.169.254", "8.8.8.8"])
def test_trusted_lan_source_rejects_other_addresses(host):
    with pytest.raises(RemoteWorkerPolicyError):
        TransferSourcePolicy([], {}, mode="trusted_lan").authorize(f"http://{host}:49152/{TOKEN}")


def test_restricted_source_requires_approval():
    with pytest.raises(RemoteWorkerPolicyError):
        TransferSourcePolicy([], {}).authorize(f"http://192.168.1.10:49152/{TOKEN}")


def test_explicit_source_allowlist_takes_precedence():
    policy = TransferSourcePolicy(["192.168.1.10"], {}, mode="trusted_lan")
    policy.authorize(f"http://192.168.1.10:49152/{TOKEN}")
    with pytest.raises(RemoteWorkerPolicyError):
        policy.authorize(f"http://192.168.1.11:49152/{TOKEN}")


def test_transfer_hostname_requires_pins_and_checks_peer():
    with pytest.raises(RemoteWorkerPolicyError):
        TransferSourcePolicy(["primary.example"], {})
    policy = TransferSourcePolicy(["primary.example"], {"primary.example": ["192.168.1.10"]})
    destination = policy.authorize(f"https://primary.example:49152/{TOKEN}")
    destination.check_peer("192.168.1.10", 49152)
    with pytest.raises(RemoteWorkerPolicyError):
        destination.check_peer("192.168.1.11", 49152)


@pytest.mark.parametrize(
    "suffix", [":9090/" + TOKEN, ":49152/token", ":49152/" + TOKEN + "/extra", ":49152/" + TOKEN + "?x=1"]
)
def test_transfer_source_rejects_non_transfer_paths_and_ports(suffix):
    with pytest.raises(RemoteWorkerPolicyError):
        TransferSourcePolicy(["192.168.1.10"], {}).authorize("http://192.168.1.10" + suffix)


def test_guarded_transfer_does_not_follow_real_redirect(monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen.append(self.path)
            self.send_response(302)
            self.send_header("Location", "/other")
            self.end_headers()

    server = _bind_transfer_server(Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}/{TOKEN}"
        destination = TransferSourcePolicy(["127.0.0.1"], {}).authorize(base)
        # Ambient proxy settings must not change the selected route.
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
        monkeypatch.setenv("no_proxy", "")
        with closing(receiver._directory_download_session(destination)) as opener:
            with pytest.raises(HTTPError) as error:
                opener.open(Request(base + "/model.safetensors"), timeout=5)
            assert error.value.code == 302
            error.value.close()
            with pytest.raises(RemoteWorkerPolicyError):
                opener.open(Request(base + "/../other"), timeout=5)
        assert seen == [f"/{TOKEN}/model.safetensors"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

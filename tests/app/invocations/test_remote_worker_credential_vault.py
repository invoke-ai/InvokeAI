"""Cross-platform remote-worker AES-256-GCM vault regression tests."""

import base64
import json
import os
import stat
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from invokeai.app.invocations.remote_worker import credential_vault as vault


@pytest.fixture
def vault_path(tmp_path, monkeypatch):
    path = tmp_path / "invokeai" / "remote_workers" / "credentials.enc"
    monkeypatch.setattr(vault, "_vault_path", lambda: path)
    return path


def test_vault_mutation_lock_excludes_other_processes(vault_path):
    # Exercise the actual filesystem lock in a separate interpreter, without
    # importing InvokeAI there or waiting for the production lock timeout.
    probe = """
import sys
from filelock import FileLock, Timeout
try:
    with FileLock(sys.argv[1], timeout=0):
        pass
except Timeout:
    sys.exit(7)
"""
    args = [sys.executable, "-c", probe, str(vault_path.with_suffix(".lock"))]
    with vault._mutation_lock(vault_path):
        blocked = subprocess.run(args, capture_output=True, timeout=10)
        assert blocked.returncode == 7, blocked.stderr
    available = subprocess.run(args, capture_output=True, timeout=10)
    assert available.returncode == 0, available.stderr


def test_deleting_missing_account_does_not_create_vault(vault_path):
    vault.delete_user_entries("alice", path=vault_path)
    assert not vault_path.parent.exists()


def test_delete_account_removes_all_entries_and_keeps_other_accounts(vault_path):
    credentials = {"email": "alice@example.test", "password": "secret", "remember_me": True}
    bob = {"http://worker": {**credentials, "email": "bob@example.test"}, "__settings__": {"enabled": True}}
    vault._write({"alice": {"http://WORKER:80": credentials, "__settings__": {"enabled": True}}, "bob": bob})
    key = vault_path.with_name("credentials.key").read_bytes()

    vault.delete_user_entries("alice", path=vault_path)
    assert vault._read() == {"bob": bob}
    assert vault_path.with_name("credentials.key").read_bytes() == key
    original = vault_path.read_bytes()
    vault.delete_user_entries("alice", path=vault_path)
    assert vault_path.read_bytes() == original


def test_reading_missing_vault_does_not_create_files(vault_path):
    assert vault.get_saved_credentials("alice", "http://worker:9090") is None
    assert not vault_path.exists()
    assert not vault_path.with_name("credentials.key").exists()

    vault.save_credentials("alice", "http://worker:9090", "a@example.com", "new-password")
    assert vault.get_saved_credentials("alice", "http://worker:9090")["password"] == "new-password"


def test_cross_platform_roundtrip_and_per_user_isolation(vault_path):
    vault.save_credentials("alice", "http://worker:9090/", "a@example.com", "password-A", False)
    vault.save_credentials("bob", "http://worker:9090", "b@example.com", "password-B")
    vault.save_credentials("alice", "https://second", "a@example.com", "password-C")

    assert vault.get_saved_credentials("alice", "http://worker:9090") == {
        "email": "a@example.com",
        "password": "password-A",
        "remember_me": False,
    }
    assert vault.get_saved_credentials("bob", "http://worker:9090")["password"] == "password-B"
    assert vault.get_saved_credentials("alice", "https://second")["password"] == "password-C"
    assert vault.get_saved_credentials("bob", "https://second") is None

    vault.delete_credentials("alice", "http://worker:9090")
    assert vault.get_saved_credentials("alice", "http://worker:9090") is None
    assert vault.get_saved_credentials("bob", "http://worker:9090")["password"] == "password-B"


def test_key_and_ciphertext_are_separate_and_nonce_rotates(vault_path):
    vault.save_credentials("alice", "https://worker", "a@example.com", "secret-plaintext")
    key_path = vault_path.with_name("credentials.key")
    first_key = key_path.read_bytes()
    first = json.loads(vault_path.read_text())
    assert len(first_key) == 32
    assert b"secret-plaintext" not in vault_path.read_bytes()
    assert len(base64.b64decode(first["nonce"], validate=True)) == 12
    assert len(base64.b64decode(first["ciphertext"], validate=True)) > 16

    vault.save_credentials("alice", "https://worker", "a@example.com", "secret-plaintext")
    second = json.loads(vault_path.read_text())
    assert key_path.read_bytes() == first_key
    assert second["nonce"] != first["nonce"]
    assert second["ciphertext"] != first["ciphertext"]

    if os.name == "posix":
        assert stat.S_IMODE(vault_path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(key_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(vault_path.stat().st_mode) == 0o600


def test_tampering_is_detected_and_not_overwritten(vault_path):
    vault.save_credentials("alice", "http://worker", "a@example.com", "secret")
    payload = json.loads(vault_path.read_text())
    ciphertext = bytearray(base64.b64decode(payload["ciphertext"]))
    ciphertext[-1] ^= 1
    payload["ciphertext"] = base64.b64encode(ciphertext).decode("ascii")
    vault_path.write_text(json.dumps(payload))
    corrupted = vault_path.read_bytes()

    with pytest.raises(ValueError, match="could not be authenticated"):
        vault.get_saved_credentials("alice", "http://worker")
    with pytest.raises(ValueError, match="could not be authenticated"):
        vault.save_credentials("alice", "http://worker", "a@example.com", "replacement")
    assert vault_path.read_bytes() == corrupted


def test_missing_or_incorrect_key_never_regenerates_it(vault_path):
    vault.save_credentials("alice", "http://worker", "a@example.com", "secret")
    key_path = vault_path.with_name("credentials.key")
    original_vault = vault_path.read_bytes()
    original_key = key_path.read_bytes()
    key_path.unlink()

    with pytest.raises(RuntimeError, match="encryption key is missing"):
        vault.get_saved_credentials("alice", "http://worker")
    with pytest.raises(RuntimeError, match="encryption key is missing"):
        vault.save_credentials("alice", "http://worker", "a@example.com", "new")
    assert not key_path.exists()
    assert vault_path.read_bytes() == original_vault

    key_path.write_bytes(os.urandom(32))
    with pytest.raises(ValueError, match="could not be authenticated"):
        vault.get_saved_credentials("alice", "http://worker")
    assert vault_path.read_bytes() == original_vault
    key_path.write_bytes(original_key)
    assert vault.get_saved_credentials("alice", "http://worker")["password"] == "secret"


def test_concurrent_writes_preserve_all_users(vault_path):
    def save_user(index):
        vault.save_credentials(f"user-{index}", "http://worker", f"{index}@example.com", f"pass-{index}")

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(save_user, range(12)))

    for index in range(12):
        assert vault.get_saved_credentials(f"user-{index}", "http://worker")["password"] == f"pass-{index}"


def test_url_and_required_field_validation(vault_path):
    with pytest.raises(ValueError, match="without login details"):
        vault.save_credentials("alice", "https://user:password@worker", "a@example.com", "secret")
    with pytest.raises(ValueError, match="required"):
        vault.save_credentials("alice", "http://worker", "a@example.com", "")
    assert not vault_path.exists()


def test_settings_share_encrypted_vault_without_disturbing_credentials(vault_path):
    vault.save_credentials("alice", "http://worker:9090", "a@example.com", "secret")
    settings = {
        "enabled": True,
        "dispatchMode": "remote_only",
        "workerUrls": "http://worker:9090",
        "workerNames": {"http://worker:9090": "RTX5080"},
        "disabledWorkerUrls": [],
        "autoTransferMissingModels": True,
        "keepRemoteCopies": False,
        "modelTransferHost": "",
    }

    vault.save_settings("alice", settings)

    assert vault.get_saved_settings("alice") == settings
    assert vault.get_saved_credentials("alice", "http://worker:9090")["password"] == "secret"
    assert b"RTX5080" not in vault_path.read_bytes()
    assert b"http://worker:9090" not in vault_path.read_bytes()

    vault.delete_credentials("alice", "http://worker:9090")
    assert vault.get_saved_credentials("alice", "http://worker:9090") is None
    assert vault.get_saved_settings("alice") == settings


def test_existing_cryptography_aes_gcm_vault_remains_compatible(vault_path, monkeypatch):
    # This fixed fixture was created with cryptography.hazmat.primitives.ciphers.aead.AESGCM,
    # using key=bytes(range(32)), nonce=bytes(range(12)), and the production associated data.
    # It verifies both read compatibility and the exact ciphertext + 16-byte tag layout.
    key = bytes(range(32))
    nonce = bytes(range(12))
    ciphertext = bytes.fromhex(
        "3c20a07eb796ab74e363adba9dcb0d1ee6a4f416ca007d1d540e86e03f537b906964da8c95ee3def1bd61488fabd1108d76942b721"
        "f4c6b75efe463b22c194ae9544a717a3bd434f7f3bc74cc3ad7e894bf9be0d04077152df92f2a85595d7eeb9812992c125e56aff6f"
        "4dc52707455d964510ce8ea048f8288d08a0e7c4547ac92765bbc9aab64c00b352e818dda45ef365bbff971892"
    )
    key_path = vault_path.with_name("credentials.key")
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_bytes(key)
    vault_path.write_text(
        json.dumps(
            {
                "version": 1,
                "nonce": base64.b64encode(nonce).decode("ascii"),
                "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
            }
        ),
        encoding="utf-8",
    )

    expected = {
        "email": "a@example.com",
        "password": "old-encrypted-password",
        "remember_me": True,
    }
    assert vault.get_saved_credentials("alice", "http://worker:9090") == expected

    # Deterministic nonce in a test only. Production still uses os.urandom().
    def fixed_nonce(size):
        assert size == 12
        return nonce

    original_urandom = os.urandom

    def fixed_nonce_or_random(size):
        return fixed_nonce(size) if size == 12 else original_urandom(size)

    monkeypatch.setattr(vault.os, "urandom", fixed_nonce_or_random)
    vault.save_credentials("alice", "http://worker:9090", "a@example.com", "old-encrypted-password")
    updated = json.loads(vault_path.read_text(encoding="utf-8"))
    assert base64.b64decode(updated["ciphertext"]) == ciphertext
    assert vault.get_saved_credentials("alice", "http://worker:9090") == expected


@pytest.mark.parametrize(
    "noncanonical_url, canonical_url",
    [
        ("http://WORKER", "http://worker"),
        ("http://worker:80", "http://worker"),
        ("https://worker:443", "https://worker"),
        ("http://WORKER:9090", "http://worker:9090"),
    ],
)
def test_noncanonical_vault_keys_are_not_used(vault_path, noncanonical_url, canonical_url):
    credentials = {
        "email": "a@example.com",
        "password": "legacy-password",
        "remember_me": True,
    }

    vault._write({"alice": {noncanonical_url: credentials}})
    original = vault_path.read_bytes()

    assert vault.get_saved_credentials("alice", canonical_url) is None

    # An unsupported saved key must not be selected or rewritten.
    assert vault_path.read_bytes() == original


def test_new_credentials_use_canonical_url(vault_path):
    vault.save_credentials("alice", "http://WORKER:80/", "a@example.com", "secret")

    assert set(vault._read()["alice"]) == {"http://worker"}

    assert vault.get_saved_credentials("alice", "http://worker:80")["password"] == "secret"


def test_canonical_credential_keys_preserve_distinct_paths_and_owners(vault_path):
    vault.save_credentials("alice", "https://WORKER:443/A/", "alice@example.com", "upper-password")
    vault.save_credentials("alice", "https://worker/a", "alice@example.com", "lower-password")
    vault.save_credentials("bob", "https://worker/A", "bob@example.com", "bob-password")
    vault.save_settings("alice", {"enabled": True})

    vault.save_credentials("alice", "https://worker/A", "alice@example.com", "replacement")
    assert vault.get_saved_credentials("alice", "https://WORKER:443/A")["password"] == "replacement"
    assert vault.get_saved_credentials("alice", "https://worker/a")["password"] == "lower-password"

    vault.delete_credentials("alice", "https://WORKER:443/A/")

    assert vault.get_saved_credentials("alice", "https://worker/A") is None
    assert vault.get_saved_credentials("alice", "https://worker/a")["password"] == "lower-password"
    assert vault.get_saved_credentials("bob", "https://worker/A")["password"] == "bob-password"
    assert vault.get_saved_settings("alice") == {"enabled": True}


def test_credential_account_storage_limit(vault_path):
    credentials = {
        "email": "a@example.com",
        "password": "secret",
        "remember_me": True,
    }

    vault._write({"alice": {f"http://worker-{index}": dict(credentials) for index in range(128)}})

    original = vault_path.read_bytes()

    with pytest.raises(ValueError, match="limit"):
        vault.save_credentials("alice", "http://additional-worker", "a@example.com", "secret")

    assert vault_path.read_bytes() == original

    # Updating an existing worker must still succeed.
    vault.save_credentials("alice", "http://WORKER-0:80", "a@example.com", "replacement")

    assert vault.get_saved_credentials("alice", "http://worker-0")["password"] == "replacement"

    # Another account must retain its own allowance.
    vault.save_credentials("bob", "http://additional-worker", "b@example.com", "secret")

    # Deletion must free capacity.
    vault.delete_credentials("alice", "http://worker-1")

    vault.save_credentials("alice", "http://additional-worker", "a@example.com", "secret")

    assert len(vault._read()["alice"]) == 128
    assert len(vault._read()["bob"]) == 1


@pytest.mark.parametrize(
    "settings",
    [
        {
            "workerUrls": "\n".join(f"http://worker-{index}" for index in range(129)),
        },
        {
            "workerNames": {f"http://worker-{index}": "Worker" for index in range(129)},
        },
        {
            "disabledWorkerUrls": [f"http://worker-{index}" for index in range(129)],
        },
        {
            "workerNames": {"http://worker": "x" * 257},
        },
        {
            "workerNames": {"http://worker/" + "x" * 2048: "Worker"},
        },
        {
            "disabledWorkerUrls": ["http://worker/" + "x" * 2048],
        },
        {
            "workerNames": {f"http://worker-{index}/" + "x" * 2000: "Worker" for index in range(128)},
            "disabledWorkerUrls": [f"http://worker-{index}/" + "x" * 2000 for index in range(128)],
        },
    ],
)
def test_settings_account_storage_limit(vault_path, settings):
    vault.save_settings("alice", {"enabled": True})

    vault.save_credentials("alice", "http://worker", "a@example.com", "secret")

    original = vault_path.read_bytes()

    with pytest.raises(ValueError, match="limit"):
        vault.save_settings("alice", settings)

    assert vault_path.read_bytes() == original
    assert vault.get_saved_settings("alice") == {"enabled": True}

    assert vault.get_saved_credentials("alice", "http://worker")["password"] == "secret"


def test_oversized_legacy_credential_account_can_be_reduced(vault_path):
    credentials = {
        "email": "a@example.com",
        "password": "secret",
        "remember_me": True,
    }

    vault._write({"alice": {f"http://worker-{index}": dict(credentials) for index in range(130)}})

    assert vault.get_saved_credentials("alice", "http://worker-0") == credentials

    vault.save_credentials("alice", "http://worker-0", "a@example.com", "replacement")

    vault.delete_credentials("alice", "http://worker-1")
    vault.delete_credentials("alice", "http://worker-2")

    assert len(vault._read()["alice"]) == 128


def test_concurrent_writes_respect_account_limit(vault_path, monkeypatch):
    monkeypatch.setattr(vault, "_MAX_SAVED_CREDENTIALS", 2)

    vault.save_settings("alice", {"enabled": True})

    vault.save_credentials("alice", "http://existing-worker", "a@example.com", "secret")

    def save_worker(index):
        try:
            vault.save_credentials(
                "alice",
                f"http://worker-{index}",
                "a@example.com",
                "secret",
            )
        except vault.RemoteWorkerStorageLimitError:
            return False

        return True

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(save_worker, range(8)))

    assert results.count(True) == 1
    assert results.count(False) == 7

    entries = vault._read()["alice"]

    assert len(entries) == 3
    assert vault.get_saved_settings("alice") == {"enabled": True}

    assert vault.get_saved_credentials("alice", "http://existing-worker")["password"] == "secret"


def test_settings_accept_maximum_worker_entries(vault_path):
    urls = [f"http://worker-{index}" for index in range(128)]

    settings = {
        "enabled": True,
        "workerUrls": "\n".join(urls),
        "workerNames": dict.fromkeys(urls, "x" * 256),
        "disabledWorkerUrls": urls,
    }

    vault.save_settings("alice", settings)

    assert vault.get_saved_settings("alice") == settings

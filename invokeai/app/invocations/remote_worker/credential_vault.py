"""Cross-platform, per-user remote-worker credential vault.

AES-256-GCM protects credentials at rest. The randomly generated key is stored
separately from the encrypted vault under InvokeAI's configured runtime root.
Protect the entire runtime directory and preserve both files when moving an
installation: anyone with both files can decrypt the credentials.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

from Cryptodome.Cipher import AES
from filelock import FileLock

from invokeai.app.util.remote_worker_security import canonical_worker_url
from invokeai.app.util.remote_worker_security import vault_path_for_root as vault_path_for_root

_LOCK = threading.RLock()
_AAD = b"invokeai-remote-workers-credentials-v1"
_NONCE_BYTES = 12
_TAG_BYTES = 16
_KEY_BYTES = 32
_SETTINGS_KEY = "__settings__"
_MAX_SAVED_CREDENTIALS = 128
_MAX_WORKER_ENTRIES = 128
_MAX_WORKER_NAME_LENGTH = 256
_MAX_WORKER_URL_LENGTH = 2048
_MAX_SETTINGS_BYTES = 256 * 1024


class RemoteWorkerStorageLimitError(ValueError):
    """A per-account Remote Worker storage limit was exceeded."""


def normalize_url(value: str) -> str:
    """Use the same URL identity as the Remote Worker destination policy."""
    try:
        return canonical_worker_url(value)
    except ValueError as exc:
        raise ValueError(
            f"Enter a worker URL beginning with http:// or https:// (without login details or query strings): {exc}"
        ) from exc


def _vault_path() -> Path:
    # Import configuration only when accessing the vault.
    from invokeai.app.services.config.config_default import get_config

    return vault_path_for_root(get_config().root_path)


def _ensure_directory(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.name == "posix":
        path.chmod(0o700)


@contextmanager
def _mutation_lock(path: Path, *, authorize: Callable[[], None] | None = None) -> Iterator[None]:
    # The server and invoke-userdel may be separate processes. Serialize the
    # whole read-modify-write, not just the atomic file replacement.
    with _LOCK:
        _ensure_directory(path.parent)
        with FileLock(str(path.with_suffix(".lock")), timeout=10, mode=0o600):
            # A request admitted before deletion must not recreate that account's entries.
            if authorize is not None:
                authorize()
            yield


def _read_key(path: Path, *, create: bool) -> bytes:
    key_path = path.with_name("credentials.key")
    if create:
        _ensure_directory(key_path.parent)
        # Exclusive creation prevents overwriting an existing encryption key.
        try:
            fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            pass
        else:
            try:
                with os.fdopen(fd, "wb") as key_file:
                    key_file.write(os.urandom(_KEY_BYTES))
                    key_file.flush()
                    os.fsync(key_file.fileno())
            except BaseException:
                key_path.unlink(missing_ok=True)
                raise
    try:
        key = key_path.read_bytes()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Remote Workers encryption key is missing; restore credentials.key with credentials.enc"
        ) from exc
    if len(key) != _KEY_BYTES:
        raise ValueError("Remote Workers encryption key is invalid; restore the original credentials.key")
    return key


def _read(path: Path | None = None) -> dict[str, dict[str, dict[str, object]]]:
    path = path if path is not None else _vault_path()
    if not path.exists():
        return {}
    # Require the original key for an existing vault to avoid credential loss.
    key = _read_key(path, create=False)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(envelope, dict) or envelope.get("version") != 1:
        raise ValueError("Remote Workers credentials file has an unsupported format")
    try:
        nonce = base64.b64decode(envelope["nonce"], validate=True)
        ciphertext = base64.b64decode(envelope["ciphertext"], validate=True)
        if len(nonce) != _NONCE_BYTES:
            raise ValueError("Invalid AES-GCM nonce")
        cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=_TAG_BYTES)
        cipher.update(_AAD)
        if len(ciphertext) < _TAG_BYTES:
            raise ValueError("Invalid AES-GCM ciphertext")
        plaintext = cipher.decrypt_and_verify(ciphertext[:-_TAG_BYTES], ciphertext[-_TAG_BYTES:])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Remote Workers credentials could not be authenticated; check the key and vault files"
        ) from exc
    data = json.loads(plaintext)
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("users"), dict):
        raise ValueError("Remote Workers credentials file has an unsupported format")
    return data["users"]


def _write(users: dict[str, dict[str, dict[str, object]]], path: Path | None = None) -> None:
    path = path if path is not None else _vault_path()
    _ensure_directory(path.parent)
    key = _read_key(path, create=True)
    plaintext = json.dumps({"version": 1, "users": users}, separators=(",", ":")).encode("utf-8")
    nonce = os.urandom(_NONCE_BYTES)
    cipher = AES.new(key, AES.MODE_GCM, nonce=nonce, mac_len=_TAG_BYTES)
    cipher.update(_AAD)
    encrypted, tag = cipher.encrypt_and_digest(plaintext)
    ciphertext = encrypted + tag  # The version-1 envelope stores ciphertext followed by its authentication tag.
    envelope = json.dumps(
        {
            "version": 1,
            "nonce": base64.b64encode(nonce).decode("ascii"),
            "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(envelope)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def get_saved_credentials(user_id: str, url: str) -> dict[str, object] | None:
    normalized = normalize_url(url)
    with _LOCK:
        entry = _read().get(user_id, {}).get(normalized)
        return dict(entry) if isinstance(entry, dict) else None


def get_saved_settings(user_id: str) -> dict[str, object] | None:
    """Return this InvokeAI user's encrypted remote-worker settings, if saved."""
    with _LOCK:
        entry = _read().get(user_id, {}).get(_SETTINGS_KEY)
        return dict(entry) if isinstance(entry, dict) else None


def _validate_settings_limits(settings: dict[str, object]) -> None:
    urls = settings.get("workerUrls", "")
    names = settings.get("workerNames", {})
    disabled = settings.get("disabledWorkerUrls", [])

    if not isinstance(urls, str):
        raise ValueError("Invalid worker URLs")
    if not isinstance(names, dict) or not isinstance(disabled, list):
        raise ValueError("Invalid worker settings")

    configured = [url.strip() for url in re.split("[,;\n\r]+", urls) if url.strip()]

    if len(urls) > 32768 or len(configured) > _MAX_WORKER_ENTRIES:
        raise RemoteWorkerStorageLimitError("Configured worker limit exceeded")

    if len(names) > _MAX_WORKER_ENTRIES:
        raise RemoteWorkerStorageLimitError("Worker name entry limit exceeded")

    if len(disabled) > _MAX_WORKER_ENTRIES:
        raise RemoteWorkerStorageLimitError("Disabled worker entry limit exceeded")

    if any(len(url) > _MAX_WORKER_URL_LENGTH for url in [*configured, *names, *disabled]):
        raise RemoteWorkerStorageLimitError("Worker URL length limit exceeded")

    if any(len(name) > _MAX_WORKER_NAME_LENGTH for name in names.values()):
        raise RemoteWorkerStorageLimitError("Worker name length limit exceeded")

    serialized = json.dumps(settings, separators=(",", ":")).encode("utf-8")
    if len(serialized) > _MAX_SETTINGS_BYTES:
        raise RemoteWorkerStorageLimitError("Remote Worker settings storage limit exceeded")


def save_settings(user_id: str, settings: dict[str, object], *, authorize: Callable[[], None] | None = None) -> None:
    """Persist this InvokeAI user's remote-worker settings in the encrypted vault."""
    if not user_id:
        raise ValueError("A user is required")

    _validate_settings_limits(settings)

    path = _vault_path()
    with _mutation_lock(path, authorize=authorize):
        users = _read(path)
        users.setdefault(user_id, {})[_SETTINGS_KEY] = dict(settings)
        _write(users, path)


def save_credentials(
    user_id: str,
    url: str,
    email: str,
    password: str,
    remember_me: bool = True,
    *,
    authorize: Callable[[], None] | None = None,
) -> None:
    if not user_id or not email.strip() or not password:
        raise ValueError("A user, email, and password are required")
    normalized = normalize_url(url)
    path = _vault_path()
    with _mutation_lock(path, authorize=authorize):
        users = _read(path)
        entries = users.setdefault(user_id, {})
        credential_count = len(entries) - int(_SETTINGS_KEY in entries)

        if normalized not in entries and credential_count >= _MAX_SAVED_CREDENTIALS:
            raise RemoteWorkerStorageLimitError("Saved Remote Worker credential limit exceeded")

        entries[normalized] = {
            "email": email.strip(),
            "password": password,
            "remember_me": remember_me,
        }
        _write(users, path)


def delete_credentials(user_id: str, url: str, *, authorize: Callable[[], None] | None = None) -> None:
    normalized = normalize_url(url)
    path = _vault_path()
    if not path.parent.exists():
        if authorize is not None:
            authorize()
        return
    with _mutation_lock(path, authorize=authorize):
        users = _read(path)
        entries = users.get(user_id, {})
        if normalized in entries:
            del entries[normalized]

            if not entries:
                del users[user_id]

            _write(users, path)


def delete_user_entries(user_id: str, *, path: Path) -> None:
    """Remove only a deleted account's credentials and preferences."""
    if not path.parent.exists():
        return
    with _mutation_lock(path):
        users = _read(path)
        if user_id in users:
            del users[user_id]
            _write(users, path)

"""Process-local coordination for operations on installed models."""

from __future__ import annotations

import contextlib
import pathlib
import threading
import unicodedata
from collections.abc import Generator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invokeai.app.services.model_records.model_records_base import ModelRecordChanges


class ModelOperationConflictError(RuntimeError):
    """A model operation cannot start while a conflicting operation is active."""


MODEL_CONVERSION_LOCK = threading.Lock()
MODEL_KEY_CLAIM_LOCK = threading.Lock()
CLAIMED_MODEL_KEYS: set[str] = set()


def _claim_token(key: str) -> str:
    """Canonical token for model keys that can address the same cover-image file."""
    # Cover-image paths alias on case-insensitive or Unicode-normalization-insensitive filesystems.
    return unicodedata.normalize("NFD", unicodedata.normalize("NFD", key).casefold())


@contextlib.contextmanager
def claim_model_key(key: str) -> Generator[None, None, None]:
    """Hold an exclusive model-key claim or fail immediately if one is already held."""
    if not MODEL_KEY_CLAIM_LOCK.acquire(blocking=False):
        raise ModelOperationConflictError(
            "Another model operation is already in progress. Wait for it to finish and try again."
        )
    token = _claim_token(key)
    try:
        if token in CLAIMED_MODEL_KEYS:
            raise ModelOperationConflictError(
                f"Another operation on model {key} is already in progress. Wait for it to finish and try again."
            )
        CLAIMED_MODEL_KEYS.add(token)
    finally:
        MODEL_KEY_CLAIM_LOCK.release()
    try:
        yield
    finally:
        with MODEL_KEY_CLAIM_LOCK:
            CLAIMED_MODEL_KEYS.discard(token)


@contextlib.contextmanager
def model_conversion_lock() -> Generator[None, None, None]:
    """Hold the exclusive conversion/copy admission lock or fail immediately."""
    if not MODEL_CONVERSION_LOCK.acquire(blocking=False):
        raise ModelOperationConflictError(
            "Another model conversion or quantized copy is already in progress. Wait for it to finish and try again."
        )
    try:
        yield
    finally:
        MODEL_CONVERSION_LOCK.release()


@contextlib.contextmanager
def install_and_claim_model(
    installer: Any, model_path: pathlib.Path, config: ModelRecordChanges
) -> Generator[str, None, None]:
    """Install a model and claim its key before another request can observe it."""
    # Serialize registration with key claims so deletion cannot observe an unclaimed new record.
    with MODEL_KEY_CLAIM_LOCK:
        new_key = installer.install_path(model_path, config=config)
        token = _claim_token(new_key)
        if token in CLAIMED_MODEL_KEYS:
            raise ModelOperationConflictError(
                f"Another operation on model {new_key} is already in progress. Wait for it to finish and try again."
            )
        CLAIMED_MODEL_KEYS.add(token)
    try:
        yield new_key
    finally:
        with MODEL_KEY_CLAIM_LOCK:
            CLAIMED_MODEL_KEYS.discard(token)

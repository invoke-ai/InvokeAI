"""Tests for account API-key generation and hashing."""

import base64
import hashlib
import re

import pytest

from invokeai.app.services.auth.api_key_utils import generate_api_key, hash_api_key


def test_generated_keys_have_the_expected_format_and_are_distinct() -> None:
    keys = [generate_api_key() for _ in range(64)]

    assert len(set(keys)) == len(keys)
    for key in keys:
        assert re.fullmatch(r"invk_[A-Za-z0-9_-]{43}", key)
        assert len(base64.urlsafe_b64decode(key[5:] + "=")) == 32
        assert hash_api_key(key) == hashlib.sha256(key.encode("ascii")).hexdigest()


def test_hash_matches_known_sha256_vector() -> None:
    key = "invk_" + "A" * 43

    assert hash_api_key(key) == "ce390fe62be55594816daf6eac76ddf03cc04897932c95ddabb2693eb2d626ca"


def test_hash_distinguishes_keys_with_the_same_prefix() -> None:
    key = "invk_" + "A" * 43
    changed = "invk_" + "A" * 42 + "E"

    assert hash_api_key(key) != hash_api_key(changed)


@pytest.mark.parametrize(
    "key",
    [
        "",
        "invk_",
        "invk_" + "A" * 42,
        "invk_" + "A" * 44,
        "invk_" + "A" * 100_000,
        "INVK_" + "A" * 43,
        "invk_" + "A" * 42 + "=",
        "invk_" + "A" * 42 + "/",
        "invk_" + "A" * 42 + "é",
        "invk_" + "A" * 42 + "\x00",
        " invk_" + "A" * 43,
        "invk_" + "A" * 43 + "\n",
        "header.payload.signature",
    ],
    ids=[
        "empty",
        "prefix-only",
        "short",
        "long",
        "oversized",
        "wrong-prefix-case",
        "padding",
        "non-url-safe",
        "non-ascii",
        "nul",
        "leading-space",
        "trailing-newline",
        "jwt-shaped",
    ],
)
def test_malformed_keys_are_rejected(key: str) -> None:
    assert hash_api_key(key) is None

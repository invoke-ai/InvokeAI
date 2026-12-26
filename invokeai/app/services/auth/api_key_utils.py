"""Generation and hashing of opaque account API keys."""

import hashlib
import re
import secrets

API_KEY_PREFIX = "invk_"
_KEY_BYTES = 32
# Unpadded URL-safe base64 encodes 32 random bytes as 43 ASCII characters.
_KEY_PATTERN = re.compile(rf"{API_KEY_PREFIX}[A-Za-z0-9_-]{{43}}")


def generate_api_key() -> str:
    """Generate a key with 256 bits of randomness for one-time disclosure."""
    return API_KEY_PREFIX + secrets.token_urlsafe(_KEY_BYTES)


def hash_api_key(api_key: str) -> str | None:
    """Return the SHA-256 hex digest of a well-formed key, or None for malformed input.

    Hash the entire key exactly as supplied, without trimming or normalizing it.
    These machine-generated secrets have high entropy, unlike user passwords.
    """
    if _KEY_PATTERN.fullmatch(api_key) is None:
        return None
    return hashlib.sha256(api_key.encode("ascii")).hexdigest()

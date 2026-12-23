"""The username rule as `2026_12_14_add_usernames` applies it, frozen with that migration.

Changing the live rule (`users_common.normalize_username`) must not change what a database migrated later keeps as a
username. `fold_case` is not frozen: the keys are meant to follow it.
"""

import unicodedata

MAX_USERNAME_LENGTH = 64
_REFUSED_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_LETTER_NUMBER_PUNCTUATION_SYMBOL = frozenset("LNPS")
# The Default_Ignorable_Code_Points that are not in a refused category, and U+2800, which renders blank. U+3164 and
# U+FFA0 are not listed: NFKC maps both to U+1160, which is, and Unicode keeps decomposition mappings stable.
_INVISIBLE = (
    {0x034F, 0x2800}
    | set(range(0x115F, 0x1161))
    | set(range(0x17B4, 0x17B6))
    | set(range(0x180B, 0x180E))
    | {0x180F}
    | set(range(0xFE00, 0xFE10))
    | set(range(0xE0100, 0xE01F0))
)


def normalize_username_v1(username: str) -> str:
    """The username as stored, or a ValueError saying why it is none."""
    username = unicodedata.normalize("NFKC", username.strip())
    if not username:
        raise ValueError("Username cannot be empty")
    if "@" in username:
        raise ValueError("Username cannot contain @")
    for character in username:
        if unicodedata.category(character) in _REFUSED_CATEGORIES or ord(character) in _INVISIBLE:
            raise ValueError("Username cannot contain control, invisible or unassigned characters")
    # Every space separator becomes U+0020, and runs of spaces collapse to one.
    spaced = "".join(" " if unicodedata.category(character) == "Zs" else character for character in username)
    username = " ".join(part for part in spaced.split(" ") if part)
    if not any(unicodedata.category(character)[0] in _LETTER_NUMBER_PUNCTUATION_SYMBOL for character in username):
        raise ValueError("Username needs a letter, number, punctuation mark or symbol")
    if len(username) > MAX_USERNAME_LENGTH:
        raise ValueError(f"Username must be at most {MAX_USERNAME_LENGTH} characters")
    return username

"""Unit tests for password utilities."""

import pytest

from invokeai.app.services.auth.password_utils import (
    get_password_strength,
    hash_password,
    validate_password_strength,
    verify_password,
)


class TestPasswordHashing:
    """Tests for password hashing functionality."""

    def test_verifies_hash_produced_by_the_former_passlib_implementation(self):
        """Stored hashes predate the move from passlib to bcrypt; they must keep working unchanged."""
        legacy_hash = "$2b$12$J970vy.cTtGocHG43lQjHumLWqfH52APLnkUnexH2QkzsCynrn6X2"  # passlib, "TestPassword123"
        assert verify_password("TestPassword123", legacy_hash)
        assert not verify_password("testpassword123", legacy_hash)

    # Produced by the former implementation (passlib 1.7.4 over bcrypt 3.2.2, truncating to 72 bytes first) and
    # by passlib's other bcrypt idents, which databases may also hold.
    @pytest.mark.parametrize(
        ("password", "legacy_hash"),
        [
            ("Aa1!" * 30, "$2b$12$ddt8q/BIWlmCzCMWijx2C.7XMy3T0dtKjrc8xgWdtfHoIGc5w56bG"),
            # The 72-byte cut falls inside "密", which both implementations drop whole.
            ("x" * 71 + "密码pass", "$2b$12$3bh/K5hWFVUW2OYgkzjFAOQRzXFhL9ZG3pFtLksqTUjhJya/ZS5uu"),
            ("TestPassword123", "$2a$04$GF5lRdgHdddHq4cmCheeKegk0r.woUyO/p2bMMJwCLdtqONSG1aG2"),
            ("TestPassword123", "$2y$04$ak.kp3tXjCw7ffU4dlHzOukAxsQWPbFtmTHc4pJE5bS1EBqYbGKEG"),
        ],
        ids=["over-72-ascii", "over-72-split-utf8", "2a", "2y"],
    )
    def test_verifies_other_legacy_passlib_hashes(self, password: str, legacy_hash: str):
        assert verify_password(password, legacy_hash)
        assert not verify_password("?" + password[1:], legacy_hash)

    @pytest.mark.parametrize(
        ("password", "mismatches"),
        [
            (
                "TestPassword123",
                (
                    "WrongPassword123",
                    "testpassword123",
                    "TESTPASSWORD123",
                    " TestPassword123",
                    "TestPassword123 ",
                    "Test Password123",
                ),
            ),
            ("Test!@#$%^&*()_+{}[]|:;<>?,./~`", ("Test!@#$%^&*()_+{}[]|:;<>?,./~`X",)),
            ("Test密码123パスワード", ("Test密码124パスワード",)),
            ("", ("notEmpty",)),
            ("Test\nPassword\n123", ("TestPassword123",)),
        ],
        ids=["case-and-whitespace", "punctuation", "unicode", "empty", "newlines"],
    )
    def test_hash_verifies_only_the_original_password(self, password: str, mismatches: tuple[str, ...]):
        hashed = hash_password(password)

        assert verify_password(password, hashed) is True
        for mismatch in mismatches:
            assert verify_password(mismatch, hashed) is False

    def test_hash_uses_the_first_72_bytes(self):
        password = "A" * 100
        hashed = hash_password(password)

        assert verify_password(password, hashed)
        assert verify_password("A" * 72, hashed)
        assert not verify_password("A" * 71, hashed)

    def test_verification_rejects_malformed_hashes(self):
        assert verify_password("TestPassword123", "not_a_valid_hash") is False
        assert verify_password("TestPassword123", "") is False


@pytest.mark.parametrize(
    ("password", "strength", "missing"),
    [
        ("", "weak", "at least 8 characters"),
        ("Ab1defg", "weak", "at least 8 characters"),
        ("密码Ab123", "weak", "at least 8 characters"),
        ("pass123a", "moderate", "uppercase"),
        ("lowercase123", "moderate", "uppercase"),
        ("UPPERCASE123", "moderate", "lowercase"),
        ("NoDigitsHere", "moderate", "number"),
        ("abcdefgh", "moderate", "uppercase"),
        ("Abcdefg1", "strong", None),
        ("StrongPass123", "strong", None),
        ("Pass!@#$123", "strong", None),
        ("Pass Word 123", "strong", None),
        ("密码Pass123", "strong", None),
        ("A" * 50 + "a" * 50 + "1" * 50, "strong", None),
    ],
)
def test_password_strength_and_validation(password: str, strength: str, missing: str | None):
    assert get_password_strength(password) == strength
    valid, message = validate_password_strength(password)

    assert valid is (strength == "strong")
    if missing is None:
        assert message == ""
    else:
        assert missing in message.lower()


class TestPasswordSecurityProperties:
    """Tests for security properties of password handling."""

    @pytest.mark.slow
    @pytest.mark.usefixtures("production_password_hashing")
    def test_timing_attack_resistance_same_length(self):
        """Test that password verification takes similar time for correct and incorrect passwords.

        Note: This is a basic check. Real timing attack resistance requires more sophisticated testing.

        Marked `slow`: 200 bcrypt verifications cost ~34s, and the ratio it asserts measures the
        machine as much as the code, so it cannot hold on xdist workers sharing a CI runner.
        """
        import time

        password = "TestPassword123"
        hashed = hash_password(password)

        # Measure time for correct password
        start = time.perf_counter()
        for _ in range(100):
            verify_password(password, hashed)
        correct_time = time.perf_counter() - start

        # Measure time for incorrect password of same length
        start = time.perf_counter()
        for _ in range(100):
            verify_password("WrongPassword12", hashed)
        incorrect_time = time.perf_counter() - start

        # Times should be relatively similar (within 50% difference)
        # This is a loose check as bcrypt is designed to be slow and timing-resistant
        ratio = max(correct_time, incorrect_time) / min(correct_time, incorrect_time)
        assert ratio < 1.5, "Timing difference too large, potential timing attack vulnerability"

    def test_different_hashes_for_same_password(self):
        """Test that the same password produces different hashes (salt randomization)."""
        password = "TestPassword123"
        hashes = {hash_password(password) for _ in range(10)}

        # All hashes should be unique due to random salt
        assert len(hashes) == 10

    def test_hash_output_format(self):
        """Test that hash output follows bcrypt format."""
        password = "TestPassword123"
        hashed = hash_password(password)

        # Bcrypt hashes start with $2b$ (or other valid bcrypt identifiers)
        assert hashed.startswith("$2")
        # Bcrypt hashes are 60 characters long
        assert len(hashed) == 60

    @pytest.mark.usefixtures("production_password_hashing")
    def test_hashing_cost_stays_at_a_defensible_work_factor(self):
        """The cost factor is what makes a stolen hash expensive to attack.

        Read from the hash rather than timed: a library default drift or a `BCRYPT_ROUNDS`
        low enough to make hashing trivial is invisible to every other assertion
        here -- the `$2`, length and round-trip checks all hold at cost factor 4 -- and a timing
        threshold could not run alongside the rest of the suite on a shared CI core anyway.
        """
        rounds = int(hash_password("TestPassword123").split("$")[2])

        assert rounds >= 12, f"bcrypt cost factor dropped to {rounds}"

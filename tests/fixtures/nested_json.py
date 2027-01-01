"""JSON text that `json` cannot parse for its depth rather than its syntax."""

# `json` raises RecursionError, not ValueError, for this, so a reader that catches only the latter lets it through.
JSON_NESTED_TOO_DEEP = "[" * 100_000 + "]" * 100_000

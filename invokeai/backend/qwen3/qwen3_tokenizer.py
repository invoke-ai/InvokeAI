"""Bundled Qwen3 tokenizer for Qwen3 encoders that bring none of their own.

Single-file (safetensors) and GGUF Qwen3 encoder checkpoints ship weights only —
no tokenizer files. Previously the tokenizer was pulled from HuggingFace
(``Qwen/Qwen3-4B``) on first use, which fails in offline / airgapped setups and
whenever the HF cache is not persisted. The Qwen3 BPE tokenizer is identical
across the 0.6B / 4B / 8B variants, so a single self-contained copy (Apache-2.0,
vendored from ``Qwen/Qwen3-4B``) serves every Qwen3 encoder, fully offline. That
includes encoder folders installed without a tokenizer vocabulary.
"""

from functools import lru_cache
from pathlib import Path

from transformers import PreTrainedTokenizerBase

from invokeai.backend.util.bundled_tokenizer import load_gzipped_tokenizer_dir

_TOKENIZER_DIR = Path(__file__).parent / "tokenizer"


@lru_cache(maxsize=1)
def load_bundled_qwen3_tokenizer() -> PreTrainedTokenizerBase:
    """Load the vendored Qwen3 fast tokenizer. Result is cached for the process."""
    return load_gzipped_tokenizer_dir(_TOKENIZER_DIR)

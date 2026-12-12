"""Tests for the bundled T5-XXL tokenizer.

The T5 v1.1 XXL tokenizer is vendored in the package so features that only need to tokenize prompts
(Anima's LLM Adapter, the GGUF T5 encoder loader) don't have to install a 9GB T5-XXL encoder just to
obtain a ~2MB tokenizer.
"""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

from invokeai.backend.t5.t5_tokenizer import T5_VOCAB_SIZE, load_bundled_t5_tokenizer


def test_bundled_tokenizer_is_fast() -> None:
    tokenizer = load_bundled_t5_tokenizer()
    assert tokenizer.is_fast


def test_bundled_tokenizer_known_ids() -> None:
    tokenizer = load_bundled_t5_tokenizer()
    ids = tokenizer("a cat sitting on a mat", truncation=True, max_length=512).input_ids
    assert ids == [3, 9, 1712, 3823, 30, 3, 9, 6928, 1]


def test_bundled_tokenizer_appends_eos() -> None:
    tokenizer = load_bundled_t5_tokenizer()
    assert tokenizer("", truncation=True, max_length=512).input_ids == [1]


def test_bundled_tokenizer_ids_within_vocab() -> None:
    tokenizer = load_bundled_t5_tokenizer()
    ids = tokenizer(
        "a very long and unusual prompt with rare tokens: zxqwv 12345",
        truncation=True,
        max_length=512,
    ).input_ids
    assert all(0 <= i < T5_VOCAB_SIZE for i in ids)


def test_workers_share_one_bundled_tokenizer_from_the_first_load() -> None:
    load_bundled_t5_tokenizer.cache_clear()
    start = Barrier(2)

    def load():
        start.wait(timeout=10)
        return load_bundled_t5_tokenizer()

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.submit(load), pool.submit(load)
        assert first.result() is second.result() is load_bundled_t5_tokenizer()


def test_concurrent_anima_and_flux_encodes_keep_their_own_padding() -> None:
    tokenizer = load_bundled_t5_tokenizer()
    start = Barrier(2)

    def encode(padded: bool) -> None:
        expected = [3, 9, 1712] * 100 + [1]
        if padded:
            expected += [0] * (512 - len(expected))
        start.wait(timeout=10)
        for _ in range(20):
            result = tokenizer(
                "a cat " * 100, padding="max_length" if padded else False, truncation=True, max_length=512
            )
            assert result.input_ids == expected

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(encode, [False, True]))

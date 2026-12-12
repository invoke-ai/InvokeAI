"""Deterministic weights and input for comparing BiRefNet implementations tensor for tensor.

Pure numpy and torch, no InvokeAI import, so that the upstream reference model (run in its own environment by
`tests/backend/birefnet/golden/generate_upstream_logits.py`, which imports this file by path) and InvokeAI's vendored copy get exactly
the same numbers. Every floating-point tensor is drawn from numpy's PCG64 generator seeded from a hash of its name, so
the values do not depend on the order tensors are visited in, on the torch version or on the platform. Integer buffers
(Swin's relative-position indices, batch-norm counters) are not touched: each side keeps what its own constructor built.
"""

import hashlib
from collections.abc import Mapping

import numpy as np
import torch

INPUT_SHAPE = (1, 3, 64, 96)
INPUT_SEED = 12345
GAIN = 1.8  # a little above He initialization (sqrt(2)), so deep paths keep their signal


def _rng(name: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "little"))


def seeded_tensor(name: str, shape: tuple[int, ...]) -> torch.Tensor:
    """The float32 values of the tensor `name`, drawn by its name alone.

    Scaled so that a forward through the whole network stays finite and varied: convolution and linear weights by their
    fan-in, norm scales around 1, biases and running means small, running variances positive.
    """
    values = _rng(name).standard_normal(shape)
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "running_var":
        values = 1.0 + 0.25 * np.abs(values)
    elif leaf == "running_mean":
        values = 0.1 * values
    elif leaf == "relative_position_bias_table":
        values = 0.5 * values
    elif leaf == "bias":
        values = 0.05 * values
    elif leaf == "weight" and len(shape) == 1:
        values = 1.0 + 0.1 * values
    elif leaf == "weight":
        fan_in = int(np.prod(shape[1:]))
        values = values * (GAIN / np.sqrt(fan_in))
    else:
        values = 0.1 * values
    return torch.from_numpy(values.astype(np.float32))


def seeded_floats(state_dict: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """A seeded tensor for every floating-point tensor of `state_dict` (by name and shape); the integer ones are left
    out, so that `state_dict.update(seeded_floats(state_dict))` keeps them as the model built them."""
    return {
        name: seeded_tensor(name, tuple(tensor.shape))
        for name, tensor in state_dict.items()
        if tensor.is_floating_point()
    }


def seeded_input() -> torch.Tensor:
    """The (1, 3, 64, 96) float32 input both sides run."""
    values = np.random.default_rng(INPUT_SEED).standard_normal(INPUT_SHAPE)
    return torch.from_numpy(values.astype(np.float32))

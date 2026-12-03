"""InvokeAI's BiRefNet against the upstream implementation, tensor for tensor.

`golden/upstream_swin_t_logits.npy` holds the logits upstream's own `BiRefNet` (the Hugging Face `birefnet.py` of
ZhengPeng7/BiRefNet_lite, swin_v1_t) computes on CPU in float32 from the weights and input of `seeded_weights.py`.
Regenerate it with `golden/generate_upstream_logits.py` (its docstring gives the command) in an environment that has
upstream's dependencies (timm, kornia, transformers). The vendored network must reproduce it, so that a changed wiring (which feature goes
where, the gradient-attention heads, the context concatenation) fails here and not in a user's cut-outs.
"""

from pathlib import Path

import numpy as np
import torch

from invokeai.backend.birefnet.checkpoint import BACKBONES, build_birefnet
from tests.backend.birefnet.seeded_weights import seeded_floats, seeded_input

GOLDEN = Path(__file__).parent / "golden" / "upstream_swin_t_logits.npy"


def test_the_vendored_network_reproduces_upstreams_logits_for_seeded_weights() -> None:
    assert GOLDEN.exists(), f"{GOLDEN.name} is missing: generate it as this module's docstring says"
    expected = torch.from_numpy(np.load(GOLDEN))
    model = build_birefnet(BACKBONES["swin_v1_t"])
    state_dict = model.state_dict()
    state_dict.update(seeded_floats(state_dict))
    model.load_state_dict(state_dict, strict=True)

    with torch.no_grad():
        logits = model.eval()(seeded_input())[-1]

    assert logits.shape == expected.shape
    # The logits must carry a signal for the comparison to mean anything.
    assert expected.std() > 1e-3
    torch.testing.assert_close(logits, expected, rtol=1e-3, atol=1e-3 * float(expected.std()))

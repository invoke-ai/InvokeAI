"""FLUX's bundled SDNQ T5 stores one packed copy of its tied token embedding."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from transformers import T5Config, T5EncoderModel

from invokeai.backend.model_manager.load.model_loaders.flux import FluxSDNQDiffusersModel
from invokeai.backend.quantization.sdnq.sdnq_tensor import SDNQTensor
from tests.fixtures.loader_seams import admission_cache


@pytest.mark.parametrize("admitted", [False, True])
def test_sdnq_t5_admits_then_reties_shared_embedding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, admitted: bool):
    config = T5Config(vocab_size=32, d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=4)
    config.save_pretrained(tmp_path)
    checkpoint = T5EncoderModel(config).state_dict()
    checkpoint.pop("encoder.embed_tokens.weight")
    shape = checkpoint["shared.weight"].shape
    checkpoint["shared.weight"] = torch.full(shape, 6, dtype=torch.int8)
    checkpoint["shared.scale"] = torch.full((shape[0], 1), 0.25)
    save_file(checkpoint, tmp_path / "model.safetensors")
    loader = object.__new__(FluxSDNQDiffusersModel)
    loader._ram_cache = admission_cache()
    if not admitted:
        loader._ram_cache.make_room.return_value = SimpleNamespace(ram_headroom_satisfied=False)
        monkeypatch.setattr(
            SDNQTensor, "get_dequantized_tensor", lambda _weight: pytest.fail("decoded before admission")
        )
        with pytest.raises(MemoryError, match="host memory"):
            loader._load_sdnq_t5(tmp_path)
        return

    loaded = loader._load_sdnq_t5(tmp_path)
    assert loaded.shared.weight is loaded.encoder.embed_tokens.weight
    assert not isinstance(loaded.shared.weight, SDNQTensor)
    torch.testing.assert_close(loaded.shared.weight, torch.full(shape, 1.5, dtype=torch.bfloat16))
    assert loader._ram_cache.make_room.call_args.kwargs == {
        "host_bytes_needed": 6 * shape.numel() * torch.bfloat16.itemsize
    }

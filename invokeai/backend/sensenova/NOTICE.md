# SenseNova vendored model implementation

The `_vendor/` package contains the NEO-unify model implementation
from OpenSenseNova/SenseNova-U1:

https://github.com/OpenSenseNova/SenseNova-U1

Upstream commit: `79389c582e6afa887207f0a377762b31c305c5de`

Source directory: `src/sensenova_u1/models/neo_unify`

The upstream repository is licensed under the Apache License,
Version 2.0. See `LICENSE.txt` for the license text.

The vendored Python files originate from the pinned upstream source.
InvokeAI-specific model loading, memory management and sampling
integration belong outside the vendored package.

The native sampling loop in `sampling.py` is adapted from
`NEOChatModel.t2i_generate` and `NEOChatModel.it2i_generate` at the
same upstream revision. Reference conditioning in
`editing_conditioning.py` is also adapted from the upstream editing
implementation. Both are integrated with InvokeAI's conditioning
and generation lifecycle.

Native interleaved inference in `interleaved_sampling.py`,
language and image-cache continuation in `text_generation.py`,
and generated-image feedback encoding in `editing_conditioning.py`
are adapted from `NEOChatModel.interleave_gen` at the same
upstream revision. These reuse InvokeAI's native flow-matching
sampler and independently loaded model components.

## Local vendor modifications

- `modeling_qwen3.py`: adds optional query-chunked eager attention
  for generated-image feedback, bounding temporary attention workspace
  while retaining the complete key/value context and attention mask.
  Request-local cancellation checks run at query-chunk boundaries.
  Existing callers retain the original attention path.

- Trailing whitespace is normalized in selected vendored Python files without changing their executable content.

- `modeling_qwen3.py`: defaults to SDPA instead of automatic
  attention backend selection, respecting InvokeAI's attention policy.
- `modeling_neo_chat.py`: accepts an optional request-local `t_eps`
  argument in velocity prediction, avoiding mutation of the cached
  model configuration during native sampling. Existing upstream
  callers retain their original behavior.

- `modeling_fm_modules.py`: removes unused alternative flow-matching
  heads and positional embedding implementations, including code
  referencing MAE and DiT, outside the supported pixel-head path.
- `modeling_neo_chat.py`: removes corresponding imports and rejects
  unsupported deep flow-matching heads.

- `cfg_batching.py`: omitted because native inference uses serial CFG.
- `modeling_neo_chat.py`: removes the optional batched CFG path,
  retaining the upstream serial prediction path.
- `modeling_qwen3.py`: removes the corresponding batched attention branch.

- `modeling_qwen3_moe.py` is omitted because the supported
  checkpoint uses dense Qwen3 backbones.
- `configuration_neo_chat.py` and `modeling_neo_chat.py` remove
  the corresponding MoE configuration and construction paths.
  Unsupported MoE configurations are rejected, including
  dictionary configurations declaring multiple experts.
- `_vendor/__init__.py`: removes exports for the omitted MoE classes
  and unused Transformers AutoConfig/AutoModel registration.
- `modeling_fm_modules.py`: removes unused normalization, convolutional
  smoothing and alternative patch decoder classes.

- `modeling_neo_chat.py`: removes the upstream image-to-image and
  interleaved-generation methods and their dedicated helpers.
  Native image editing is implemented outside the vendored package.
  The upstream text-to-image method is retained for numerical
  regression testing.
- Vendored Python files use absolute package imports and receive
  local lint corrections while retaining upstream formatting.

## GLIDE attribution

The sinusoidal timestep embedding in `modeling_fm_modules.py`
references OpenAI's GLIDE implementation:

https://github.com/openai/glide-text2im

MIT License

Copyright (c) 2021 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Additional upstream source references

The vendored source retains references to the following projects:

- FastChat: https://github.com/lm-sys/FastChat
- ChatGLM-6B: https://github.com/THUDM/ChatGLM-6B
- ChatGLM2-6B: https://github.com/THUDM/ChatGLM2-6B
- InternLM: https://github.com/InternLM/InternLM
- Qwen2.5-VL: https://github.com/QwenLM/Qwen2.5-VL

The upstream projects identify their source-code licenses as Apache
License, Version 2.0. The license text is included in `LICENSE.txt`.
Model-weight licensing is separate. Original source attribution comments,
including historical source references, are retained in the vendored files.

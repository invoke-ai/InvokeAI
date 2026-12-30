"""MiniMax H3 (Hailuo 3.0) audio-video generation: packing, conditioning, sampling and the pruned transformer.

The model classes and the scheduler are diffusers' own (>= 0.43). ``packing.py`` (the packed-sequence geometry and the
checkpoint constants) is vendored from huggingface/diffusers PR #14355 ("Add MiniMax-H3") at commit
abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc, with local additions for audio-only and keyframe-plus-reference requests:
released diffusers has no such module. It spreads the same geometry over pipeline blocks and private helpers.

``packing.py`` is Apache-2.0, copyright The HuggingFace Team / MiniMax (see its file header).
"""

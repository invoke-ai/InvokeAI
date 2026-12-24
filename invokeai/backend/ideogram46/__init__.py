"""Ideogram 4.6 dev backend.

The transformer is diffusers' own ``Ideogram46Transformer2DModel``; this package holds what InvokeAI owns around it:
the packed ``[text][reference latents][image]`` sequence, the logit-normal sampling schedule, reference-image
preparation, the prompt template and the denoise loop. Each is checked against the pinned diffusers
``Ideogram46Pipeline`` in ``tests/backend/ideogram46``.
"""

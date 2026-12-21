"""MiniMax-H3-Image building blocks: schedule and sampling, packed-sequence layout, reference-image
preparation, text conditioning and VAE pixel/latent transforms.

The model classes (transformer, VAE, scheduler) are the diffusers >= 0.43 ones, used directly; nothing is
vendored here. These modules reproduce the reference modular pipeline's pre- and post-processing as pure,
testable functions for InvokeAI's own invocations, which do not run the modular pipeline itself.
"""

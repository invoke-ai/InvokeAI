"""Checkpoint contracts of MiniMax-H3-Image (``MiniMaxAI/MiniMax-H3-Image``)."""

from invokeai.backend.minimax_h3.packing import (
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    MINIMAX_H3_TEXT_ENCODER_LAYER,
)

# The VAE's ImageNet pixel convention and the conditioner layer are shared with MiniMax-H3 video.
PIXEL_MEAN = MINIMAX_H3_PIXEL_MEAN
PIXEL_STD = MINIMAX_H3_PIXEL_STD
TEXT_ENCODER_LAYER = MINIMAX_H3_TEXT_ENCODER_LAYER

# Per-row modality tags. They index the transformer's AdaLN table, so the values are a checkpoint contract. A
# vision block of a reference carries the image tag.
IMAGE_TAG = 0
TEXT_TAG = 1

# The checkpoint samples on a fixed grid with one output head of the transformer per step: guidance is distilled in,
# so there is no CFG and no step-count input.
SAMPLE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)
NUM_STEPS = len(SAMPLE_SIGMAS) - 1

# Reference rows are noised to this `t` and held there for every step.
REFERENCE_T = 0.999

MAX_REFERENCES = 16
MAX_TEXT_TOKENS = 4096

# The generated canvas sides are multiples of 32 (VAE compression 16 times patch 2) and at most 6272.
DIMENSION_GRID = 32
MAX_DIMENSION = 6272
MIN_GENERATION_AREA = 2048 * 2048

# Transformer patch `(t, h, w)`, VAE spatial compression and latent channels.
PATCH_SIZE = (1, 2, 2)
VAE_SCALE_FACTOR = 16
LATENT_CHANNELS = 24

# Short-edge bounds of the two consumers of a reference image: the VAE keeps its own size within [1024, 2048], the
# text encoder's vision tower always sees a 1024 short edge.
REFERENCE_MIN_SHORT_EDGE = 1024
REFERENCE_MAX_SHORT_EDGE = 2048
VISION_SHORT_EDGE = 1024

"""A real PidNet small enough to run PiD's sampler on the CPU in milliseconds."""

from invokeai.backend.pid._src.networks.pid_net import PidNet

TINY_PID_LATENT_CHANNELS = 2
TINY_PID_CAPTION_WIDTH = 6


def tiny_pid_net() -> PidNet:
    """PiD's v1 network at toy widths: 2x2 patches, one block per stage, ``sr_scale=1``.

    It takes ``TINY_PID_LATENT_CHANNELS``-channel latents and ``TINY_PID_CAPTION_WIDTH``-wide caption
    embeddings; a latent of ``H x W`` decodes to ``8H x 8W`` pixels, and the network cuts captions to
    four tokens itself.
    """
    return PidNet(
        in_channels=3,
        num_groups=2,
        hidden_size=8,
        pixel_hidden_size=4,
        pixel_attn_hidden_size=8,
        pixel_num_groups=2,
        patch_depth=1,
        pixel_depth=1,
        num_text_blocks=1,
        patch_size=2,
        txt_embed_dim=TINY_PID_CAPTION_WIDTH,
        txt_max_length=4,
        rope_mode="original",
        rope_ref_h=4,
        rope_ref_w=4,
        lq_in_channels=0,
        lq_latent_channels=TINY_PID_LATENT_CHANNELS,
        lq_hidden_dim=4,
        lq_num_res_blocks=1,
        lq_interval=1,
        sr_scale=1,
        latent_spatial_down_factor=8,
    ).eval()

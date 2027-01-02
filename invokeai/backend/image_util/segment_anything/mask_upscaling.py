from typing import Callable

import torch


def upscale_masks_per_object(
    pred_masks: torch.Tensor, post_process: Callable[[torch.Tensor], list[torch.Tensor]]
) -> torch.Tensor:
    """Run a SAM processor's `post_process_masks` on one object at a time, collecting the results on the CPU.

    Upscaling all objects at once takes VRAM in proportion to objects × image size, which the model cache does not
    reserve. The processors treat the objects independently, so the result is the same.

    Args:
        pred_masks: The model's masks. shape: [1, num_objects, channels, height, width].
        post_process: Upscales and binarizes such a tensor, returning one tensor per image.

    Returns:
        The masks on the CPU. shape: [num_objects, channels, image_height, image_width].
    """
    num_objects = pred_masks.shape[1]
    result: torch.Tensor | None = None
    for index in range(num_objects):
        masks = post_process(pred_masks[:, index : index + 1])
        # There should be only one batch.
        assert len(masks) == 1
        if result is None:
            result = torch.empty((num_objects, *masks[0].shape[1:]), dtype=masks[0].dtype)
        result[index] = masks[0][0]
    assert result is not None, "The model returned no masks."
    return result

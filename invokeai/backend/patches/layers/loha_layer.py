from typing import Dict

import torch

from invokeai.backend.patches.layers.lora_layer_base import LoRALayerBase
from invokeai.backend.util.calc_tensor_size import calc_tensors_size


class LoHALayer(LoRALayerBase):
    """LoHA LyCoris layer.

    Example model for testing this layer type: https://civitai.com/models/27397/loha-renoir-the-dappled-light-style
    """

    def __init__(
        self,
        w1_a: torch.Tensor,
        w1_b: torch.Tensor,
        w2_a: torch.Tensor,
        w2_b: torch.Tensor,
        t1: torch.Tensor | None,
        t2: torch.Tensor | None,
        alpha: float | None,
        bias: torch.Tensor | None,
    ):
        super().__init__(alpha=alpha, bias=bias)
        self.w1_a = w1_a
        self.w1_b = w1_b
        self.w2_a = w2_a
        self.w2_b = w2_b
        self.t1 = t1
        self.t2 = t2
        assert (self.t1 is None) == (self.t2 is None)

    def _rank(self) -> int | None:
        return self.w1_b.shape[0]

    def _weight_elements(self) -> int | None:
        def elements(a: torch.Tensor, b: torch.Tensor, t: torch.Tensor | None) -> int:
            if t is None:
                return a.shape[0] * b.shape[1:].numel()
            return a.shape[1] * b.shape[1:].numel() * t.shape[2:].numel()

        # Both halves state the size. If they disagree, the layer is broken rather than made for another weight, and
        # multiplying them raises.
        first, second = elements(self.w1_a, self.w1_b, self.t1), elements(self.w2_a, self.w2_b, self.t2)
        return first if first == second else None

    def out_features(self) -> int:
        """The output rows of the update. A Tucker core's `w1_a` is (rank, rows)."""
        return self.w1_a.shape[1] if self.t1 is not None else self.w1_a.shape[0]

    def has_kernel(self) -> bool:
        """Whether the factors show that the update is a conv's, with a kernel: a Tucker core or a 4-D `w1_b`. Other
        factors are flattened, and cannot be told from a Linear's."""
        return self.t1 is not None or self.w1_b.dim() == 4

    def in_features(self) -> int:
        """The input columns of the update: the input channels of a conv whose factors show its kernel (see
        `has_kernel`) and the flattened columns, kernel included, of one whose factors do not."""
        return self.w1_b.shape[1]

    @classmethod
    def from_state_dict_values(
        cls,
        values: Dict[str, torch.Tensor],
    ):
        alpha = cls._parse_alpha(values.get("alpha", None))
        bias = cls._parse_bias(
            values.get("bias_indices", None), values.get("bias_values", None), values.get("bias_size", None)
        )
        layer = cls(
            w1_a=values["hada_w1_a"],
            w1_b=values["hada_w1_b"],
            w2_a=values["hada_w2_a"],
            w2_b=values["hada_w2_b"],
            t1=values.get("hada_t1", None),
            t2=values.get("hada_t2", None),
            alpha=alpha,
            bias=bias,
        )

        cls.warn_on_unhandled_keys(
            values=values,
            handled_keys={
                # Default keys.
                "alpha",
                "bias_indices",
                "bias_values",
                "bias_size",
                # Layer-specific keys.
                "hada_w1_a",
                "hada_w1_b",
                "hada_w2_a",
                "hada_w2_b",
                "hada_t1",
                "hada_t2",
            },
        )

        return layer

    def get_weight(self, orig_weight: torch.Tensor) -> torch.Tensor:
        if self.t1 is None:
            w1 = self.w1_a.reshape(self.w1_a.shape[0], -1) @ self.w1_b.reshape(self.w1_b.shape[0], -1)
            w2 = self.w2_a.reshape(self.w2_a.shape[0], -1) @ self.w2_b.reshape(self.w2_b.shape[0], -1)
            weight: torch.Tensor = w1 * w2
        else:
            rebuild1 = torch.einsum("i j k l, j r, i p -> p r k l", self.t1, self.w1_b, self.w1_a)
            rebuild2 = torch.einsum("i j k l, j r, i p -> p r k l", self.t2, self.w2_b, self.w2_a)
            weight = rebuild1 * rebuild2

        return weight

    def to(self, device: torch.device | None = None, dtype: torch.dtype | None = None):
        super().to(device=device, dtype=dtype)
        self.w1_a = self.w1_a.to(device=device, dtype=dtype)
        self.w1_b = self.w1_b.to(device=device, dtype=dtype)
        self.w2_a = self.w2_a.to(device=device, dtype=dtype)
        self.w2_b = self.w2_b.to(device=device, dtype=dtype)
        self.t1 = self.t1.to(device=device, dtype=dtype) if self.t1 is not None else self.t1
        self.t2 = self.t2.to(device=device, dtype=dtype) if self.t2 is not None else self.t2

    def calc_size(self) -> int:
        return super().calc_size() + calc_tensors_size([self.w1_a, self.w1_b, self.w2_a, self.w2_b, self.t1, self.t2])

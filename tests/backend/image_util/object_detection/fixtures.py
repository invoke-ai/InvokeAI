"""Tiny detector folders: the real transformers architectures with random, seeded weights."""

from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import (
    BertConfig,
    BertTokenizerFast,
    DFineConfig,
    DFineForObjectDetection,
    GroundingDinoConfig,
    GroundingDinoForObjectDetection,
    GroundingDinoImageProcessor,
    GroundingDinoProcessor,
    HGNetV2Config,
    RfDetrConfig,
    RfDetrDinov2Config,
    RfDetrForInstanceSegmentation,
    RfDetrForObjectDetection,
    RfDetrImageProcessor,
    RTDetrImageProcessor,
    SwinConfig,
)

D_FINE_LABELS = ["face", "hand", "person"]
# As in COCO's `id2label`: the numbers without a class are named `N/A`.
RF_DETR_ID2LABEL = {0: "N/A", 1: "person", 2: "bicycle", 3: "N/A", 4: "traffic light"}
_SIZE = {"height": 64, "width": 64}
_VOCABULARY = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?", "a", "cat", "dog", "face", "hand"]


def _d_fine_config() -> DFineConfig:
    backbone = HGNetV2Config(
        stem_channels=[3, 8, 8],
        stage_in_channels=[8, 16, 16, 16],
        stage_mid_channels=[8, 8, 8, 8],
        stage_out_channels=[16, 16, 16, 16],
        stage_num_blocks=[1, 1, 1, 1],
        stage_numb_of_layers=[1, 1, 1, 1],
        hidden_sizes=[16, 16, 16, 16],
        depths=[1, 1, 1, 1],
        embedding_size=8,
        out_indices=[2, 3, 4],
    )
    return DFineConfig(
        backbone_config=backbone,
        encoder_hidden_dim=16,
        encoder_in_channels=[16, 16, 16],
        encoder_ffn_dim=32,
        encoder_attention_heads=2,
        d_model=16,
        num_queries=6,
        decoder_in_channels=[16, 16, 16],
        decoder_ffn_dim=32,
        decoder_layers=2,
        decoder_attention_heads=2,
        num_denoising=0,
        depth_mult=0.34,
        id2label=dict(enumerate(D_FINE_LABELS)),
        label2id={label: index for index, label in enumerate(D_FINE_LABELS)},
    )


def _rf_detr_config() -> RfDetrConfig:
    backbone = RfDetrDinov2Config(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        image_size=64,
        patch_size=16,
        num_windows=2,
        out_indices=[1, 2],
    )
    return RfDetrConfig(
        backbone_config=backbone,
        d_model=16,
        num_queries=6,
        group_detr=2,
        decoder_layers=2,
        decoder_ffn_dim=32,
        decoder_self_attention_heads=2,
        decoder_cross_attention_heads=2,
        intermediate_size=16,
        id2label=RF_DETR_ID2LABEL,
        label2id={label: index for index, label in RF_DETR_ID2LABEL.items()},
    )


def write_d_fine(folder: Path) -> None:
    torch.manual_seed(0)
    DFineForObjectDetection(_d_fine_config()).save_pretrained(folder)
    RTDetrImageProcessor(size=_SIZE).save_pretrained(folder)


def write_rf_detr(folder: Path, *, segmentation: bool = False) -> None:
    torch.manual_seed(0)
    model_class = RfDetrForInstanceSegmentation if segmentation else RfDetrForObjectDetection
    model_class(_rf_detr_config()).save_pretrained(folder)
    RfDetrImageProcessor(size=_SIZE).save_pretrained(folder)


def write_grounding_dino(folder: Path) -> None:
    torch.manual_seed(0)
    folder.mkdir(parents=True, exist_ok=True)
    tokenizer = BertTokenizerFast(vocab={token: index for index, token in enumerate(_VOCABULARY)})
    backbone = SwinConfig(
        image_size=64,
        embed_dim=8,
        depths=[1, 1, 1, 1],
        num_heads=[1, 1, 2, 2],
        window_size=4,
        out_indices=[2, 3, 4],
    )
    text = BertConfig(
        vocab_size=len(_VOCABULARY),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    config = GroundingDinoConfig(
        backbone_config=backbone,
        text_config=text,
        d_model=32,
        num_queries=6,
        encoder_layers=1,
        encoder_ffn_dim=32,
        encoder_attention_heads=2,
        decoder_layers=2,
        decoder_ffn_dim=32,
        decoder_attention_heads=2,
        max_text_len=16,
    )
    GroundingDinoForObjectDetection(config).save_pretrained(folder)
    image_processor = GroundingDinoImageProcessor(size={"shortest_edge": 128, "longest_edge": 128})
    GroundingDinoProcessor(image_processor=image_processor, tokenizer=tokenizer).save_pretrained(folder)


class FixedOutputModel(torch.nn.Module):
    """Stands for a detector model whose forward returns chosen outputs, so that postprocessing has known inputs.

    `queries` are `(class scores by class number, (cx, cy, w, h))`, as probabilities and in fractions of the image."""

    def __init__(
        self,
        queries: list[tuple[dict[int, float], tuple[float, float, float, float]]],
        id2label: dict[int, str],
        masks: torch.Tensor | None = None,
    ):
        super().__init__()
        probabilities = torch.full((len(queries), len(id2label)), 1e-6)
        for row, (scores, _) in enumerate(queries):
            for index, score in scores.items():
                probabilities[row, index] = score
        self.config = SimpleNamespace(id2label=id2label)
        self.device = torch.device("cpu")
        self.outputs = SimpleNamespace(
            logits=torch.logit(probabilities)[None], pred_boxes=torch.tensor([[box for _, box in queries]])
        )
        if masks is not None:
            self.outputs.pred_masks = masks[None]

    def forward(self, **inputs):
        self.input_names = set(inputs)
        return self.outputs

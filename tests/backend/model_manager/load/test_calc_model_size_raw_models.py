import logging
from unittest.mock import MagicMock

import pytest
import torch

from invokeai.backend.image_util.object_detection.detr_object_detector import DetrObjectDetector
from invokeai.backend.image_util.segment_anything.segment_anything_2_pipeline import SegmentAnything2Pipeline
from invokeai.backend.model_manager.load.model_util import calc_model_size_by_data


def test_sam2_pipeline_size_counts_wrapped_weights():
    # The pipeline only stores the model, so a tiny module stands in for the multi-hundred-MB Sam2Model.
    sam2_model = torch.nn.Linear(8, 4)  # 32 + 4 float32 parameters
    pipeline = SegmentAnything2Pipeline(sam2_model=sam2_model, sam2_processor=MagicMock())
    logger = MagicMock(spec=logging.Logger)

    assert calc_model_size_by_data(logger, pipeline) == (8 * 4 + 4) * 4
    logger.warning.assert_not_called()


def test_detr_object_detector_size_counts_wrapped_weights():
    detector = DetrObjectDetector(torch.nn.Linear(8, 4), MagicMock())
    logger = MagicMock(spec=logging.Logger)

    assert calc_model_size_by_data(logger, detector) == (8 * 4 + 4) * 4
    logger.warning.assert_not_called()


def test_sparse_checkpoint_counts_indices_and_values_without_expanding_the_tensor():
    indices = torch.tensor([[1, 2], [4, 8]])
    values = torch.ones(2)
    sparse = torch.sparse_coo_tensor(indices, values, (1024, 1024), check_invariants=True)
    assert calc_model_size_by_data(logging.getLogger(), {"sparse": sparse, "alias": values}) == 4 * 8 + 2 * 4


@pytest.mark.parametrize("layout", [torch.sparse_csr, torch.sparse_bsr, torch.sparse_csc, torch.sparse_bsc], ids=str)
def test_compressed_sparse_checkpoint_counts_full_index_and_value_storage(layout: torch.layout) -> None:
    compressed = torch.tensor([0, 1, 2, 2])
    plain = torch.tensor([1, 0, 0])
    values = torch.ones((2, 2, 2) if layout in (torch.sparse_bsr, torch.sparse_bsc) else (2,))
    sparse = torch.sparse_compressed_tensor(compressed[:3], plain[:2], values, layout=layout, check_invariants=True)

    expected = compressed.nbytes + plain.nbytes + values.nbytes
    assert calc_model_size_by_data(logging.getLogger(), {"sparse": sparse}) == expected

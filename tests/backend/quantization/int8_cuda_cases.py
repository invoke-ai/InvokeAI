"""CUDA INT8 cases shared by the planner tests and hardware checks."""

from invokeai.backend.quantization import dense_weights

# Expected projection chunks are independent of the planner.
INT8_CUDA_CHUNKS = {
    (2048, 2048): 2048,
    (4096, 4096): 1024,
    (4096, 8192): 512,
    (8192, 16384): 256,
    (2560, 2560): 1280,
    (6912, 2560): 1152,
    (3840, 3840): 640,
    (10240, 3840): 640,
    (2560, 6912): 512,
    (6144, 6144): 512,
    (1536, 6144): 512,
    (16384, 6144): 512,
    (3840, 10240): 256,
}


def planned_int8_cuda_geometries() -> set[tuple[int, int]]:
    """Exercise each (chunk rows, input width) that can select a different reduction kernel."""
    return {
        (dense_weights._INT8_CUDA_ROW_CHUNK_ELEMENTS // width, width) for width in dense_weights._INT8_CUDA_WIDTHS
    } | {(row_chunk, width) for (_, width), row_chunk in dense_weights._INT8_CUDA_ROW_CHUNKS.items()}

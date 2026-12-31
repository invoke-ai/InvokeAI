"""Media upload constraints shared by the image and video routers."""

from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException

from invokeai.app.api.dependencies import ApiDependencies
from invokeai.app.services.shared.created_at import InvalidCreatedAtError
from invokeai.app.services.shared.media_references import MediaKind


def check_direct_upload_dimensions(width: int, height: int) -> None:
    """Check the frame before decoding pixels or starting a transcode."""
    if width * height > 4096 * 4096:
        raise HTTPException(status_code=413, detail="Direct upload pixel limit exceeded")


@contextmanager
def upload_http_errors(kind: MediaKind) -> Iterator[None]:
    """Translate storage failures only at the HTTP boundary. MCP needs the original receipt errors."""
    try:
        yield
    except HTTPException:
        raise
    except InvalidCreatedAtError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        ApiDependencies.invoker.services.logger.exception("Failed to create %s", kind)
        raise HTTPException(status_code=500, detail=f"Failed to create {kind}") from error

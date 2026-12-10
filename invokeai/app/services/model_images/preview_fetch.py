from __future__ import annotations

import io
import re
from typing import Any, Optional
from urllib.parse import quote, urljoin, urlparse

import requests
from PIL import Image

from invokeai.backend.model_manager.configs.factory import AnyModelConfig

_REQUEST_TIMEOUT_S = 15
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_README_BYTES = 256 * 1024

_CIVITAI_VERSION_RE = re.compile(
    r"civitai\.(?:com|red)/(?:api/download/models/(\d+)|models/\d+[^#]*[?&]modelVersionId=(\d+))",
    re.IGNORECASE,
)
_CIVITAI_MODEL_RE = re.compile(r"civitai\.(?:com|red)/models/(\d+)", re.IGNORECASE)
_HF_URL_RE = re.compile(r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", re.IGNORECASE)
_HF_REPO_ID_RE = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)")
_HTML_IMAGE_RE = re.compile(r'<img[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_VIDEO_EXTENSIONS = (".mp4", ".webm", ".mov", ".m4v")
_PREFERRED_PREVIEW_NAMES = ("preview", "cover", "thumbnail", "thumb", "sample", "banner", "example")


class PreviewImageNotFoundError(Exception):
    """Raised when no preview image can be resolved for a model."""


def _is_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _is_video_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in _VIDEO_EXTENSIONS)


def _collect_candidate_urls(config: AnyModelConfig) -> list[str]:
    candidates: list[str] = []
    for attr in ("source", "source_url"):
        value = getattr(config, attr, None)
        if isinstance(value, str) and value.strip():
            candidates.append(value.strip())
    source_urls = getattr(config, "source_urls", None)
    if isinstance(source_urls, list):
        for value in source_urls:
            if isinstance(value, str) and value.strip():
                candidates.append(value.strip())
    return candidates


def _pick_civitai_image_url(images: Any) -> Optional[str]:
    if not isinstance(images, list):
        return None
    for item in images:
        if not isinstance(item, dict):
            continue
        url = item.get("url")
        if not isinstance(url, str) or not _is_http_url(url):
            continue
        media_type = str(item.get("type") or "").lower()
        if media_type == "video" or _is_video_url(url):
            continue
        return url
    return None


def _civitai_headers(access_token: Optional[str]) -> dict[str, str]:
    headers = {"User-Agent": "InvokeAI"}
    if access_token:
        headers["Authorization"] = f"Bearer {access_token}"
    return headers


def _fetch_json(url: str, headers: dict[str, str]) -> Optional[dict[str, Any]]:
    try:
        response = requests.get(url, headers=headers, timeout=_REQUEST_TIMEOUT_S)
        if response.status_code != 200:
            return None
        data = response.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _resolve_civitai_preview(config: AnyModelConfig, access_token: Optional[str]) -> Optional[str]:
    headers = _civitai_headers(access_token)
    candidates = _collect_candidate_urls(config)

    for candidate in candidates:
        match = _CIVITAI_VERSION_RE.search(candidate)
        if match:
            version_id = match.group(1) or match.group(2)
            data = _fetch_json(f"https://civitai.com/api/v1/model-versions/{version_id}", headers)
            if data and (image_url := _pick_civitai_image_url(data.get("images"))):
                return image_url

    for candidate in candidates:
        match = _CIVITAI_MODEL_RE.search(candidate)
        if match:
            model_id = match.group(1)
            data = _fetch_json(f"https://civitai.com/api/v1/models/{model_id}", headers)
            versions = data.get("modelVersions") if data else None
            if isinstance(versions, list) and versions and isinstance(versions[0], dict):
                if image_url := _pick_civitai_image_url(versions[0].get("images")):
                    return image_url

    raw_hash = getattr(config, "hash", None)
    if isinstance(raw_hash, str) and raw_hash.strip():
        hash_value = raw_hash.strip()
        if ":" in hash_value:
            prefix, remainder = hash_value.split(":", 1)
            if prefix.lower() in ("sha256", "blake3", "autov2", "autov3"):
                hash_value = remainder
        if re.fullmatch(r"[0-9a-fA-F]{10,64}", hash_value):
            data = _fetch_json(f"https://civitai.com/api/v1/model-versions/by-hash/{hash_value}", headers)
            if data and (image_url := _pick_civitai_image_url(data.get("images"))):
                return image_url

    return None


def _extract_hf_repo_id(config: AnyModelConfig) -> Optional[str]:
    source = getattr(config, "source", "")
    source_type = getattr(config, "source_type", "")
    if source_type == "hf_repo_id" and isinstance(source, str):
        base = source.split(":", 1)[0].strip()
        match = _HF_REPO_ID_RE.match(base)
        if match:
            return match.group(1)

    for candidate in _collect_candidate_urls(config):
        match = _HF_URL_RE.search(candidate)
        if match:
            return match.group(1)
    return None


def _resolve_huggingface_preview(config: AnyModelConfig) -> Optional[str]:
    repo_id = _extract_hf_repo_id(config)
    if not repo_id:
        return None

    headers = {"User-Agent": "InvokeAI"}
    data = _fetch_json(f"https://huggingface.co/api/models/{repo_id}", headers)
    siblings = data.get("siblings") if data else None
    if isinstance(siblings, list):
        image_files: list[str] = []
        for entry in siblings:
            if not isinstance(entry, dict):
                continue
            filename = entry.get("rfilename")
            if isinstance(filename, str) and filename.lower().endswith(_IMAGE_EXTENSIONS):
                image_files.append(filename)
        if image_files:
            image_files.sort(
                key=lambda name: (
                    0 if any(token in name.lower() for token in _PREFERRED_PREVIEW_NAMES) else 1,
                    name.count("/"),
                    len(name),
                )
            )
            encoded = quote(image_files[0], safe="/")
            return f"https://huggingface.co/{repo_id}/resolve/main/{encoded}"

    try:
        readme_url = f"https://huggingface.co/{repo_id}/raw/main/README.md"
        response = requests.get(readme_url, headers=headers, timeout=_REQUEST_TIMEOUT_S, stream=True)
        if response.status_code == 200:
            chunks: list[bytes] = []
            total = 0
            for chunk in response.iter_content(chunk_size=16384):
                chunks.append(chunk)
                total += len(chunk)
                if total >= _MAX_README_BYTES:
                    break
            text = b"".join(chunks).decode("utf-8", errors="ignore")
            raw_base = f"https://huggingface.co/{repo_id}/resolve/main/"
            for pattern in (_MD_IMAGE_RE, _HTML_IMAGE_RE):
                for match in pattern.finditer(text):
                    raw_url = match.group(1).strip().strip("<>")
                    resolved = raw_url if _is_http_url(raw_url) else urljoin(raw_base, raw_url)
                    if not _is_http_url(resolved) or _is_video_url(resolved):
                        continue
                    if "shields.io" in resolved or "badge" in resolved.lower() or resolved.lower().endswith(".svg"):
                        continue
                    return resolved
    except Exception:
        return None

    return None


def _download_image(url: str, access_token: Optional[str] = None) -> Image.Image:
    headers = {"User-Agent": "InvokeAI"}
    if access_token and ("civitai.com" in url or "civitai.red" in url):
        headers["Authorization"] = f"Bearer {access_token}"

    with requests.get(url, headers=headers, timeout=_REQUEST_TIMEOUT_S, stream=True) as response:
        response.raise_for_status()
        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_content(chunk_size=65536):
            total += len(chunk)
            if total > _MAX_IMAGE_BYTES:
                raise PreviewImageNotFoundError("Preview image exceeds 20 MB limit")
            chunks.append(chunk)
    image = Image.open(io.BytesIO(b"".join(chunks)))
    image.load()
    return image


def fetch_model_preview_image(
    config: AnyModelConfig,
    access_token: Optional[str] = None,
) -> tuple[Image.Image, str]:
    """Resolve and download a preview image for a model from Civitai or Hugging Face."""
    preview_url = _resolve_civitai_preview(config, access_token) or _resolve_huggingface_preview(config)
    if not preview_url:
        raise PreviewImageNotFoundError(f"No preview image found for model '{config.name}'")

    try:
        image = _download_image(preview_url, access_token=access_token)
    except PreviewImageNotFoundError:
        raise
    except Exception as exc:
        raise PreviewImageNotFoundError(f"Failed to download preview image from {preview_url}: {exc}") from exc

    return image, preview_url

"""Shared helpers for VLM adapters."""

from __future__ import annotations
import base64
import io
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image
import tiktoken

logger = logging.getLogger(__name__)


ImageLike = Union[Path, Image.Image, np.ndarray, bytes, bytearray]


def encode_image_to_base64(image: ImageLike) -> Optional[str]:
    """Encode an image (path, PIL image, ndarray, or raw bytes) into base64."""

    try:
        if isinstance(image, Path):
            data = image.read_bytes()
        elif isinstance(image, Image.Image):
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            data = buffer.getvalue()
        elif isinstance(image, (bytes, bytearray)):
            data = bytes(image)
        else:
            array = np.asarray(image)
            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
            data = buffer.getvalue()
    except Exception as exc:  # pragma: no cover - conversion safety
        logger.warning("Failed to encode image %s: %s", type(image), exc)
        return None

    return base64.b64encode(data).decode("utf-8")


def get_image_dimensions(path: Path) -> Dict[str, Any]:
    try:
        with Image.open(path) as img:
            width, height = img.size
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to read image %s: %s", path, exc)
        return {"image_error": str(exc)}
    return {"image_width": width, "image_height": height}


def count_prompt_tokens(prompt: str, model: Optional[str]) -> Dict[str, Any]:
    data: Dict[str, Any] = {"prompt_chars": len(prompt)}
    try:
        encoding = tiktoken.get_encoding("cl100k_base")
        data["prompt_tokens_est"] = len(encoding.encode(prompt))
    except Exception as exc:  # pragma: no cover - optional dependency
        data["prompt_tokens_error"] = str(exc)
    if model:
        data["model_name"] = model
    return data

"""Qwen VLM adapter that targets a vLLM OpenAI-compatible endpoint."""

from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from .base import Message, VLM
from .utils import encode_image_to_base64
import dotenv

logger = logging.getLogger(__name__)

from openai import OpenAI


class QwenVLM(VLM):
    name = "qwen"

    def __init__(
        self,
        model: Optional[str] = None,
        *,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        dotenv.load_dotenv()
        self.model = model or os.getenv(
            "QWEN_VLLM_MODEL_NAME", "qwen25-vl-72b-instruct-awq"
        )
        host = os.getenv("QWEN_VLLM_HOST", "127.0.0.1")
        port = os.getenv("QWEN_VLLM_PORT", "10000")
        env_base_url = f"http://{host}:{port}/v1"
        self.base_url = base_url or env_base_url
        self.api_key = api_key or os.getenv("QWEN_VLLM_API_KEY", "dummy")

        logger.info("Initializing QwenVLM with model=%s base_url=%s", self.model, self.base_url)
        self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def generate(
        self,
        messages: Sequence[Message],
        images: Sequence[Any],
        stop: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> str:
        payload = []
        for message in messages:
            payload.append(
                {
                    "role": message.role,
                    "content": [{"type": "text", "text": message.content}],
                }
            )

        if images:
            try:
                encoded = encode_image_to_base64(images[0])
                if not encoded:
                    raise ValueError("Unable to encode image for VLM request.")
                payload[-1]["content"].append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    }
                )
            except Exception as exc:
                logger.error("Failed to encode image for Qwen VLM: %s", exc)
                raise
        try:
            logger.debug("Sending payload to Qwen endpoint")
            completion = self._client.chat.completions.create(
                model=self.model,
                messages=payload,
                stop=stop,
            )
        except Exception as exc:
            logger.error("Qwen API request failed: %s", exc)
            raise
        message = completion.choices[0].message
        content = getattr(message, "content", "")
        return content.strip() if content else ""

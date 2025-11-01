"""Base classes for Vision-Language Model adapters."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from .prompt import SYSTEM_PROMPT, USER_PROMPT
import logging

logger = logging.getLogger(__name__)

@dataclass
class Message:
    role: str
    content: str


class VLM:
    """Abstract interface for VLM adapters."""

    name: str = "vlm-base"

    def generate(
        self,
        messages: Sequence[Message],
        images: Sequence[Any],
        stop: Optional[Sequence[str]] = None,
        **kwargs,
    ) -> str:
        raise NotImplementedError

    def get_feedback(
        self,
        img,
        description,
    ) -> int:
        """Get feedback from the VLM based on the provided image and description.

        Args:
            img: The image to get feedback on.
            description: A description or prompt to guide the feedback.
        Returns:
            An integer representing the feedback (e.g., 1 for positive, -1 for negative feedback).

        """
        messages = [
            Message(role="system", content=SYSTEM_PROMPT),
            Message(role="user", content=USER_PROMPT.format(description=description)),
        ]
        logger.info("Requesting feedback via %s VLM", self.name)
        logger.debug("Feedback description: %s", description)
        response = self.generate(messages=messages, images=[img])
        response = response.strip()

        logger.info("VLM response: %s", response)
        
        last_line = response.splitlines()[-1]

        if "+1" in last_line:
            return 1
        elif "-1" in last_line:
            return -1
        else:
            raise ValueError(f"Unexpected VLM response: {response}")

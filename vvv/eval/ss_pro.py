"""ScreenSpot-Pro benchmark evaluator implementation."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
from PIL import Image

from .base import BaseVLMEVBEvaluator, BenchmarkInstance

LOGGER = logging.getLogger(__name__)


def _to_pixel_bbox(bbox: Iterable[float], width: float, height: float) -> List[float]:
    x1, y1, x2, y2 = map(float, bbox)
    if 0.0 <= x1 <= 1.0 and 0.0 <= y1 <= 1.0 and 0.0 <= x2 <= 1.0 and 0.0 <= y2 <= 1.0:
        x1 *= width
        x2 *= width
        y1 *= height
        y2 *= height
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


class SSProEvaluator(BaseVLMEVBEvaluator):
    """Evaluator for the ScreenSpot-Pro benchmark dataset."""

    def __init__(
        self,
        *,
        vlm,
        data_dir: Path,
        annotations_file: str = "annotations/all.json",
        images_subdir: str = "images",
        n_rounds: int = 100,
        default_description: str = "",
        algorithm_kwargs: Optional[Dict[str, Any]] = None,
        progress_callback=None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.annotations_path = self.data_dir / annotations_file
        self.images_dir = self.data_dir / images_subdir
        if not self.annotations_path.exists():
            raise FileNotFoundError(f"Annotations file not found: {self.annotations_path}")
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.images_dir}")
        super().__init__(
            vlm=vlm,
            n_rounds=n_rounds,
            default_description=default_description,
            algorithm_kwargs=algorithm_kwargs,
            progress_callback=progress_callback,
        )
        self._examples: Optional[List[Dict[str, Any]]] = None

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------

    def load_instances(self) -> Iterable[BenchmarkInstance]:
        examples = self._load_examples()
        for example in examples:
            image_path = self.images_dir / example["img_filename"]
            try:
                with Image.open(image_path) as img:
                    rgba = img.convert("RGBA")
                    observation = np.asarray(rgba)
                    image_width, image_height = rgba.size
            except FileNotFoundError:
                LOGGER.error("Image missing for instance %s at %s", example.get("id"), image_path)
                continue
            except Exception:
                LOGGER.exception("Failed to load image %s", image_path)
                continue

            annotated_size = example.get("img_size")
            if annotated_size and len(annotated_size) == 2:
                width, height = float(annotated_size[0]), float(annotated_size[1])
            else:
                width, height = float(image_width), float(image_height)

            bbox_pixels = _to_pixel_bbox(example.get("bbox", (0, 0, 0, 0)), width, height)
            metadata: Dict[str, Any] = {
                "group": example.get("group"),
                "platform": example.get("platform"),
                "application": example.get("application"),
                "ui_type": example.get("ui_type"),
                "image_path": str(image_path),
                "image_stem": Path(example["img_filename"]).stem,
                "bbox_pixels": bbox_pixels,
                "img_size": [width, height],
            }
            instance_id = str(example.get("id") or Path(example["img_filename"]).stem)
            description = example.get("instruction", "") or self.default_description
            yield BenchmarkInstance(
                instance_id=instance_id,
                observation=observation,
                description=description,
                metadata=metadata,
            )

    def _load_examples(self) -> List[Dict[str, Any]]:
        if self._examples is None:
            LOGGER.info("Loading ScreenSpot-Pro annotations from %s", self.annotations_path)
            with self.annotations_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if not isinstance(data, list):
                raise ValueError(f"Annotations file {self.annotations_path} must contain a list")
            self._examples = data
        return self._examples

    # ------------------------------------------------------------------
    # Result processing
    # ------------------------------------------------------------------

    def process_result(self, result):  # type: ignore[override]
        return result.extra

    def get_ground_truth_bbox(self, instance: BenchmarkInstance) -> Optional[Dict[str, float]]:  # type: ignore[override]
        bbox = instance.metadata.get("bbox_pixels")
        if not bbox:
            return None
        return {
            "left": float(bbox[0]),
            "top": float(bbox[1]),
            "right": float(bbox[2]),
            "bottom": float(bbox[3]),
        }

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------

    def _handle_failure(self, instance: BenchmarkInstance, exc: Exception) -> None:
        LOGGER.error("Evaluation failed for instance %s: %s", instance.instance_id, exc)

#!/usr/bin/env python3
"""Run a single VLMEVB session on a screenshot with unified logging."""

from __future__ import annotations

import argparse
import json
import logging
from logging.config import dictConfig
from datetime import datetime
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from vvv.algorithm import VLMEVB
from vvv.vlm.qwen import QwenVLM


LOGGER = logging.getLogger(__name__)


class LevelRangeFilter(logging.Filter):
    """Filter logging records to a specific inclusive severity range."""

    def __init__(self, low: int, high: int) -> None:
        super().__init__()
        self.low = low
        self.high = high

    def filter(self, record: logging.LogRecord) -> bool:  # pragma: no cover - simple
        return self.low <= record.levelno <= self.high


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the VLMEVB algorithm on a single screenshot."
    )
    parser.add_argument("--image", required=True, help="Path to the GUI screenshot")
    parser.add_argument(
        "--description",
        required=True,
        help="Textual description of the target GUI element",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=10,
        help="Number of acquisition rounds to execute",
    )
    parser.add_argument(
        "--highlight-interval",
        type=int,
        default=5,
        help="Interval for highlighting regions in the image",
    )
    parser.add_argument(
        "--n-posterior-samples",
        dest="n_posterior_samples",
        type=int,
        default=1_000,
        help="Number of posterior samples per iteration",
    )
    parser.add_argument(
        "--burnin",
        type=int,
        default=10_000,
        help="Burn-in iterations for Metropolis-Hastings",
    )
    parser.add_argument(
        "--lag",
        type=int,
        default=10,
        help="Lag between posterior samples in Metropolis-Hastings",
    )
    parser.add_argument(
        "--estimation-mode",
        choices=["mean", "max"],
        default="max",
        help="Posterior estimation strategy",
    )
    parser.add_argument(
        "--discount",
        type=float,
        default=0.2,
        help="Discount applied in likelihood computation",
    )
    parser.add_argument(
        "--vlm-model",
        dest="vlm_model",
        help="Override the VLM model identifier",
    )
    parser.add_argument(
        "--vlm-base-url",
        dest="vlm_base_url",
        help="Override the VLM service base URL",
    )
    parser.add_argument(
        "--vlm-api-key",
        dest="vlm_api_key",
        help="API key for the VLM endpoint, if required",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed for the NumPy random number generator",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Console log level (DEBUG, INFO, WARNING, ERROR)",
    )
    parser.add_argument(
        "--log-range",
        default="INFO:CRITICAL",
        help="Restrict emitted log records to an inclusive level range, e.g. DEBUG:INFO",
    )
    return parser.parse_args()


def prepare_run_directory() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("results") / "run_single" / f"run-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def configure_logging(run_dir: Path, console_level: str, *, level_range: Optional[str] = None) -> None:
    try:
        level_value = getattr(logging, console_level.upper())
    except AttributeError as exc:
        raise ValueError(f"Unknown log level: {console_level}") from exc

    range_filter_cfg: Optional[Dict[str, Any]] = None
    handler_filters: Optional[list[str]] = None
    if level_range:
        cleaned = level_range.replace(",", ":")
        parts = [part.strip() for part in cleaned.split(":") if part.strip()]
        if len(parts) != 2:
            raise ValueError(
                "log range must contain exactly two levels, e.g. DEBUG:INFO"
            )

        def resolve_level(name: str) -> int:
            value = getattr(logging, name.upper(), None)
            if not isinstance(value, int):
                raise ValueError(f"Unknown log level in range: {name}")
            return value

        low_value = resolve_level(parts[0])
        high_value = resolve_level(parts[1])
        if low_value > high_value:
            raise ValueError(
                f"Invalid log range: lower bound {parts[0]} above upper bound {parts[1]}"
            )

        range_filter_cfg = {
            "()": LevelRangeFilter,
            "low": low_value,
            "high": high_value,
        }
        handler_filters = ["level_range"]

    log_file = run_dir / "run.log"
    config: Dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
            },
            "brief": {"format": "%(levelname)s | %(message)s"},
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": level_value,
                "formatter": "brief",
                "stream": "ext://sys.stderr",
            },
            "file": {
                "class": "logging.FileHandler",
                "level": "DEBUG",
                "formatter": "standard",
                "filename": str(log_file),
                "encoding": "utf-8",
            },
        },
        "root": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
        },
    }

    if range_filter_cfg:
        config["filters"] = {"level_range": range_filter_cfg}
        config["handlers"]["console"]["filters"] = handler_filters
        config["handlers"]["file"]["filters"] = handler_filters

    dictConfig(config)
    logging.captureWarnings(True)
    LOGGER.debug("Logging configured; console level %s", console_level)
    if level_range:
        LOGGER.debug("Active log range filter: %s", level_range)


def load_observation(image_path: Path) -> Tuple[np.ndarray, Image.Image]:
    with Image.open(image_path) as img:
        rgba = img.convert("RGBA")
        observation = np.asarray(rgba)
        return observation, rgba


def persist_inputs(
    run_dir: Path,
    image_path: Path,
    rgba_image: Image.Image,
) -> Path:
    highlight_path = run_dir / "highlighted.png"
    rgba_image.save(highlight_path)
    destination = run_dir / image_path.name
    if image_path.resolve() != destination.resolve():
        shutil.copy2(image_path, destination)
    LOGGER.debug("Inputs persisted to %s", run_dir)
    return highlight_path


def visualize_mode_region(
    image: Image.Image,
    region: Dict[str, Any],
    destination: Path,
) -> Path:
    base = image.convert("RGBA").copy()
    draw = ImageDraw.Draw(base, "RGBA")
    outline_color = (255, 0, 0, 255)
    polygon = region.get("polygon")
    if polygon:
        coords = [(float(pt["x"]), float(pt["y"])) for pt in polygon]
        if len(coords) >= 2 and coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        draw.line(coords, fill=outline_color, width=3)
    else:
        bbox = region.get("bbox")
        if not bbox:
            raise ValueError("Region must provide polygon or bbox coordinates")
        coords = [
            (float(bbox["left"]), float(bbox["top"])),
            (float(bbox["right"]), float(bbox["top"])),
            (float(bbox["right"]), float(bbox["bottom"])),
            (float(bbox["left"]), float(bbox["bottom"])),
            (float(bbox["left"]), float(bbox["top"])),
        ]
        draw.line(coords, fill=outline_color, width=3)
    center = region.get("center")
    if center:
        cx = int(round(center.get("x", 0.0)))
        cy = int(round(center.get("y", 0.0)))
    draw.ellipse([(cx - 2, cy - 2), (cx + 2, cy + 2)], outline=outline_color, fill=outline_color)
    base.save(destination)
    return destination


def build_metadata(
    args: argparse.Namespace, estimation: Any, model: QwenVLM, run_dir: Path
) -> Dict[str, Any]:
    data: Dict[str, Any] = {
        "description": args.description,
        "rounds": args.rounds,
        "estimation_mode": args.estimation_mode,
        "discount": args.discount,
        "n_posterior_samples": args.n_posterior_samples,
        "burnin": args.burnin,
        "lag": args.lag,
        "vlm_model": model.model,
        "vlm_base_url": model.base_url,
        "run_directory": str(run_dir),
    }
    if estimation is not None:
        data["estimation"] = estimation.tolist()
    return data


def main() -> int:
    args = parse_args()
    run_dir = prepare_run_directory()
    try:
        configure_logging(run_dir, args.log_level, level_range=args.log_range)
    except ValueError as exc:
        print(f"Invalid logging configuration: {exc}", file=sys.stderr)
        return 1
    LOGGER.info("Run artifacts will be stored in %s", run_dir)
    LOGGER.debug("CLI arguments: %s", vars(args))

    if args.seed is not None:
        np.random.seed(args.seed)
        LOGGER.info("NumPy random seed set to %s", args.seed)

    image_path = Path(args.image)
    if not image_path.exists():
        LOGGER.error("Image not found at %s", image_path)
        return 1

    try:
        observation, rgba_image = load_observation(image_path)
    except Exception:
        LOGGER.exception("Failed to load observation image")
        return 1

    highlight_path = persist_inputs(run_dir, image_path, rgba_image)

    vlm_kwargs: Dict[str, Any] = {}
    if args.vlm_model:
        vlm_kwargs["model"] = args.vlm_model
    if args.vlm_base_url:
        vlm_kwargs["base_url"] = args.vlm_base_url
    if args.vlm_api_key:
        vlm_kwargs["api_key"] = args.vlm_api_key

    model = QwenVLM(**vlm_kwargs)

    algorithm = VLMEVB(
        observation=observation,
        description=args.description,
        model=model,
        estimation_mode=args.estimation_mode,
        discount=args.discount,
        n_posterior_samples=args.n_posterior_samples,
        burnin=args.burnin,
        lag=args.lag,
        output_dir=run_dir,
        highlight_interval=args.highlight_interval,
    )
    algorithm.highlight_path = highlight_path

    estimation: Optional[np.ndarray] = None
    interrupted = False
    run_failed = False
    region_info: Optional[Dict[str, Any]] = None
    mode_region_image_path: Optional[Path] = None
    mode_region_target = run_dir / "mode_region.png"

    try:
        estimation = algorithm.run(
            n_rounds=args.rounds,
            description=args.description,
        )
    except KeyboardInterrupt:
        interrupted = True
        LOGGER.warning("VLMEVB execution interrupted by user")
    except Exception:
        run_failed = True
        LOGGER.exception("VLMEVB execution failed")
    finally:
        try:
            region_info = algorithm.get_mode_region()
        except Exception:
            LOGGER.exception("Failed to compute mode region")
            region_info = None
        if region_info:
            try:
                mode_region_image_path = visualize_mode_region(
                    rgba_image,
                    region_info,
                    mode_region_target,
                )
                LOGGER.info(
                    "Mode region visualization saved to %s",
                    mode_region_image_path,
                )
            except Exception:
                LOGGER.exception("Failed to render mode region visualization")
                mode_region_image_path = None

    if run_failed:
        LOGGER.error("Execution aborted before completion")
    elif interrupted:
        LOGGER.warning("Run interrupted before completion")
    else:
        if estimation is not None:
            LOGGER.info("Final estimation (x, y): %s", estimation)
        else:
            LOGGER.warning("Run completed without a final estimation")

    metadata = build_metadata(args, estimation, model, run_dir)
    metadata["highlight_path"] = str(highlight_path)
    if args.log_range:
        metadata["log_range"] = args.log_range
    metadata["status"] = (
        "failed" if run_failed else "interrupted" if interrupted else "completed"
    )
    metadata["interrupted"] = interrupted
    metadata["rounds_completed"] = int(getattr(algorithm, "t", 0))
    if region_info:
        metadata["mode_region"] = region_info
    if mode_region_image_path:
        metadata["mode_region_image"] = str(mode_region_image_path)
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(metadata, indent=2))
    LOGGER.info("Summary written to %s", summary_path)

    if run_failed:
        return 1
    if interrupted:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

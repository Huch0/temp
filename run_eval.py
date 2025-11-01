#!/usr/bin/env python3
"""Evaluate VLMEVB across benchmarks and persist per-instance artifacts."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
from logging.config import dictConfig
from datetime import datetime
from pathlib import Path
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Type, TypeVar

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from vvv.eval.base import AlgorithmRunResult, BaseVLMEVBEvaluator, BenchmarkInstance
from vvv.vlm import QwenVLM, VLM

LOGGER = logging.getLogger(__name__)

EvaluatorT = TypeVar("EvaluatorT", bound=BaseVLMEVBEvaluator)

MODEL_REGISTRY: Dict[str, Type[VLM]] = {
    "qwen": QwenVLM,
    QwenVLM.__name__.lower(): QwenVLM,
    QwenVLM.__name__: QwenVLM,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate VLMEVB on benchmarks")
    parser.add_argument("model_family", help="Registered VLM model family (e.g. qwen)")
    parser.add_argument(
        "benchmark_name",
        help="Benchmark module name under vvv.eval (e.g. android_studio_mac)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=50,
        help="Number of acquisition rounds per instance",
    )
    parser.add_argument(
        "--highlight-interval",
        type=int,
        default=5,
        help="Interval for snapshotting highlight overlays",
    )
    parser.add_argument(
        "--description",
        default="",
        help="Fallback description passed to the evaluator",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="NumPy random seed",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Console log level",
    )
    parser.add_argument(
        "--log-range",
        default="INFO:CRITICAL",
        help="Optional inclusive range filter for log levels",
    )
    parser.add_argument(
        "--vlm-base-url",
        dest="vlm_base_url",
        help="Override VLM service base URL",
    )
    parser.add_argument(
        "--vlm-api-key",
        dest="vlm_api_key",
        help="Override VLM API key",
    )
    parser.add_argument(
        "--vlm-model",
        dest="vlm_model",
        help="Override VLM model identifier",
    )
    parser.add_argument(
        "--benchmark-arg",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra keyword argument forwarded to the benchmark evaluator",
    )
    return parser.parse_args()


def prepare_run_directory() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("results") / "run_eval" / f"run-{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def configure_logging(run_dir: Path, console_level: str, *, level_range: Optional[str]) -> None:
    try:
        level_value = getattr(logging, console_level.upper())
    except AttributeError as exc:
        raise ValueError(f"Unknown log level: {console_level}") from exc

    range_filter_cfg: Optional[Dict[str, Any]] = None
    handler_filters: Optional[List[str]] = None
    if level_range:
        cleaned = level_range.replace(",", ":")
        parts = [part.strip() for part in cleaned.split(":") if part.strip()]
        if len(parts) != 2:
            raise ValueError("log range must contain exactly two levels, e.g. DEBUG:INFO")

        def resolve(name: str) -> int:
            value = getattr(logging, name.upper(), None)
            if not isinstance(value, int):
                raise ValueError(f"Unknown log level in range: {name}")
            return value

        low_value = resolve(parts[0])
        high_value = resolve(parts[1])
        if low_value > high_value:
            raise ValueError(
                f"Invalid log range: lower bound {parts[0]} above upper bound {parts[1]}"
            )
        range_filter_cfg = {"()": LevelRangeFilter, "low": low_value, "high": high_value}
        handler_filters = ["level_range"]

    log_file = run_dir / "run.log"
    config: Dict[str, Any] = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {"format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s"},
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
        "root": {"level": "DEBUG", "handlers": ["console", "file"]},
    }

    if range_filter_cfg:
        config["filters"] = {"level_range": range_filter_cfg}
        config["handlers"]["console"]["filters"] = handler_filters
        config["handlers"]["file"]["filters"] = handler_filters

    dictConfig(config)
    logging.captureWarnings(True)


class LevelRangeFilter(logging.Filter):
    """Restrict logging to a severity interval."""

    def __init__(self, low: int, high: int) -> None:
        super().__init__()
        self.low = low
        self.high = high

    def filter(self, record: logging.LogRecord) -> bool:  # pragma: no cover - simple
        return self.low <= record.levelno <= self.high


def load_model(model_family: str, *, model: Optional[str], base_url: Optional[str], api_key: Optional[str]) -> VLM:
    key = model_family.lower()
    vlm_cls = MODEL_REGISTRY.get(key)
    if vlm_cls is None:
        raise ValueError(f"Unsupported model family: {model_family}")
    kwargs: Dict[str, Any] = {}
    if model:
        kwargs["model"] = model
    if base_url:
        kwargs["base_url"] = base_url
    if api_key:
        kwargs["api_key"] = api_key
    LOGGER.info("Instantiating VLM %s", vlm_cls.__name__)
    return vlm_cls(**kwargs)


def load_benchmark_class(name: str) -> Type[EvaluatorT]:
    module_name = f"vvv.eval.{name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"Unknown benchmark module: {module_name}") from exc
    candidates = []
    for value in vars(module).values():
        if isinstance(value, type) and issubclass(value, BaseVLMEVBEvaluator) and value is not BaseVLMEVBEvaluator:
            candidates.append(value)
    if not candidates:
        raise ValueError(f"Benchmark module {module_name} does not define an evaluator")
    if len(candidates) > 1:
        LOGGER.warning(
            "Multiple evaluator subclasses found in %s; using %s",
            module_name,
            candidates[0].__name__,
        )
    return candidates[0]


def sanitize_token(token: Any, fallback: str) -> str:
    value = str(token).strip() if token is not None else ""
    if not value:
        value = fallback
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value)
    return safe or fallback


def parse_benchmark_kwargs(items: Sequence[str]) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Invalid benchmark argument '{item}'; expected KEY=VALUE")
        key, value = item.split("=", 1)
        key = key.strip()
        val = value.strip()
        if not key:
            raise ValueError(f"Invalid benchmark argument '{item}'; empty key")
        if key.endswith("_dir") or key.endswith("_path"):
            kwargs[key] = Path(val)
        else:
            kwargs[key] = val
    return kwargs


def derive_instance_subpath(instance: BenchmarkInstance) -> Path:
    metadata = instance.metadata or {}
    group = sanitize_token(
        metadata.get("group")
        or metadata.get("split")
        or metadata.get("dataset")
        or "default",
        "default",
    )
    application = sanitize_token(
        metadata.get("application")
        or metadata.get("app")
        or metadata.get("suite")
        or instance.instance_id,
        instance.instance_id,
    )
    image_stem = metadata.get("image_stem")
    if not image_stem and metadata.get("image_path"):
        image_stem = Path(str(metadata["image_path"]))
        image_stem = image_stem.stem
    if not image_stem:
        image_stem = instance.instance_id
    image_stem = sanitize_token(image_stem, instance.instance_id)
    return Path(group) / application / image_stem


def array_to_image(array: np.ndarray) -> Image.Image:
    arr = np.asarray(array)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        mode = "L"
    else:
        mode = "RGBA" if arr.shape[-1] == 4 else "RGB"
    return Image.fromarray(arr, mode=mode).convert("RGBA")


def visualize_mode_region(
    image: Image.Image,
    region: Dict[str, Any],
    destination: Path,
    *,
    ground_truth_bbox: Optional[Dict[str, Any]] = None,
) -> Path:
    base = image.convert("RGBA").copy()
    draw = ImageDraw.Draw(base, "RGBA")
    outline_color = (255, 0, 0, 255)
    gt_color = (0, 200, 0, 255)
    polygon = region.get("polygon")
    if polygon:
        coords = [(float(pt["x"]), float(pt["y"])) for pt in polygon]
        if len(coords) >= 2 and coords[0] != coords[-1]:
            coords = coords + [coords[0]]
        draw.line(coords, fill=outline_color, width=3)
    else:
        bbox = region.get("bbox")
        if bbox:
            coords = [
                (float(bbox["left"]), float(bbox["top"])),
                (float(bbox["right"]), float(bbox["top"])),
                (float(bbox["right"]), float(bbox["bottom"])),
                (float(bbox["left"]), float(bbox["bottom"])),
                (float(bbox["left"]), float(bbox["top"])),
            ]
            draw.line(coords, fill=outline_color, width=3)
    center = region.get("center") if region else None
    if center:
        cx = int(round(center.get("x", 0.0)))
        cy = int(round(center.get("y", 0.0)))
        draw.ellipse([(cx - 2, cy - 2), (cx + 2, cy + 2)], outline=outline_color, fill=outline_color)

    if ground_truth_bbox:
        gt_coords = [
            (float(ground_truth_bbox["left"]), float(ground_truth_bbox["top"])),
            (float(ground_truth_bbox["right"]), float(ground_truth_bbox["top"])),
            (float(ground_truth_bbox["right"]), float(ground_truth_bbox["bottom"])),
            (float(ground_truth_bbox["left"]), float(ground_truth_bbox["bottom"])),
            (float(ground_truth_bbox["left"]), float(ground_truth_bbox["top"])),
        ]
        draw.line(gt_coords, fill=gt_color, width=3)
    base.save(destination)
    return destination


def persist_instance_artifacts(
    run_result: "AlgorithmRunResult",
    processed_result: Any,
    observation_image: Image.Image,
    run_dir: Path,
) -> Dict[str, Any]:
    instance = run_result.instance
    extra = run_result.extra
    output_dir = Path(extra.get("output_dir", run_dir / instance.instance_id))
    output_dir.mkdir(parents=True, exist_ok=True)

    highlight_path = Path(extra.get("highlight_path", output_dir / "highlighted.png"))
    if not highlight_path.exists():
        observation_image.save(highlight_path)

    observation_path = output_dir / "observation.png"
    if not observation_path.exists():
        observation_image.save(observation_path)

    metadata = dict(instance.metadata or {})
    image_path = metadata.get("image_path")
    if image_path:
        try:
            src = Path(image_path)
            dest = output_dir / src.name
            if src.exists() and src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        except Exception:
            LOGGER.exception("Failed to copy original image %s", image_path)

    mode_region = extra.get("mode_region")
    mode_region_image_path = None
    if mode_region:
        mode_region_image_path = visualize_mode_region(
            observation_image,
            mode_region,
            output_dir / "mode_region.png",
            ground_truth_bbox=extra.get("ground_truth_bbox"),
        )

    mode_center_within_bbox = extra.get("mode_center_within_bbox")
    correctness = bool(mode_center_within_bbox) if mode_center_within_bbox is not None else False

    summary = {
        "instance_id": instance.instance_id,
        "output_dir": str(output_dir),
        "observation_path": str(observation_path),
        "highlight_path": str(highlight_path),
        "mode_region": mode_region,
        "mode_region_image": str(mode_region_image_path) if mode_region_image_path else None,
        "mode_region_center": extra.get("mode_region_center"),
        "ground_truth_bbox": extra.get("ground_truth_bbox"),
        "mode_center_within_bbox": mode_center_within_bbox,
        "correct": correctness,
        "description": run_result.instance.description,
        "estimation": run_result.estimation.tolist() if run_result.estimation is not None else None,
        "posterior_sample_shape": list(run_result.posterior_samples.shape),
        "processed_result": processed_result if isinstance(processed_result, (dict, list, str, int, float, bool, type(None))) else repr(processed_result),
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def build_instrumented_evaluator(
    benchmark_cls: Type[EvaluatorT],
    *,
    vlm: VLM,
    output_root: Path,
    highlight_interval: Optional[int],
    n_rounds: int,
    default_description: str,
    algorithm_kwargs: Dict[str, Any],
    benchmark_kwargs: Dict[str, Any],
) -> BaseVLMEVBEvaluator:
    class InstrumentedEvaluator(benchmark_cls):  # type: ignore[misc]
        def __init__(self) -> None:
            self._output_root = output_root
            self._highlight_interval = highlight_interval
            kwargs = dict(algorithm_kwargs)
            if self._highlight_interval is not None:
                kwargs.setdefault("highlight_interval", self._highlight_interval)
            super().__init__(
                vlm=vlm,
                n_rounds=n_rounds,
                default_description=default_description,
                algorithm_kwargs=kwargs,
                progress_callback=None,
                **benchmark_kwargs,
            )

        def _create_algorithm(self, instance: BenchmarkInstance):  # type: ignore[override]
            output_dir = self._output_root / derive_instance_subpath(instance)
            output_dir.mkdir(parents=True, exist_ok=True)
            kwargs = dict(self.algorithm_kwargs)
            kwargs["output_dir"] = output_dir
            algorithm = self.algorithm_cls(
                observation=instance.observation,
                description=self._resolve_description(instance),
                model=self.vlm,
                **kwargs,
            )
            highlight_path = output_dir / "highlighted.png"
            image = array_to_image(instance.observation)
            image.save(highlight_path)
            algorithm.highlight_path = highlight_path
            return algorithm

        def _collect_extra(self, instance, algorithm, posterior_samples):  # type: ignore[override]
            extra = super()._collect_extra(instance, algorithm, posterior_samples)
            extra.update(
                {
                    "output_dir": str(getattr(algorithm, "output_dir", self._output_root)),
                    "highlight_path": str(getattr(algorithm, "highlight_path", "")),
                }
            )
            return extra

    return InstrumentedEvaluator()


def evaluate_instances(evaluator: BaseVLMEVBEvaluator, run_dir: Path) -> List[Dict[str, Any]]:
    instances = evaluator.load_instances()
    iterator = iter(instances)
    total = evaluator._infer_length(instances)

    summaries: List[Dict[str, Any]] = []
    processed_results: List[Any] = []

    progress = tqdm(iterator, total=total, desc="Instances", unit="inst")
    for index, instance in enumerate(progress, start=1):
        progress.set_postfix_str(instance.instance_id)
        LOGGER.info("Processing instance %s (%s/%s)", instance.instance_id, index, total or "?")
        try:
            run_result = evaluator._evaluate_instance(instance)
        except KeyboardInterrupt:
            LOGGER.warning("Evaluation interrupted by user")
            raise
        except Exception as exc:  # pragma: no cover - surfaced to caller
            evaluator._handle_failure(instance, exc)
            continue

        processed = evaluator.process_result(run_result)
        processed_results.append(processed)
        observation_image = array_to_image(instance.observation)
        summary = persist_instance_artifacts(run_result, processed, observation_image, run_dir)
        summaries.append(summary)

    evaluator._on_complete(processed_results)
    return summaries


def main() -> int:
    args = parse_args()
    run_dir = prepare_run_directory()
    try:
        configure_logging(run_dir, args.log_level, level_range=args.log_range)
    except ValueError as exc:
        print(f"Invalid logging configuration: {exc}", file=sys.stderr)
        return 1

    LOGGER.info("Evaluation artifacts will be stored in %s", run_dir)
    LOGGER.debug("CLI arguments: %s", vars(args))

    if args.seed is not None:
        np.random.seed(args.seed)
        LOGGER.info("NumPy random seed set to %s", args.seed)

    try:
        vlm = load_model(
            args.model_family,
            model=args.vlm_model,
            base_url=args.vlm_base_url,
            api_key=args.vlm_api_key,
        )
    except ValueError as exc:
        LOGGER.error("Failed to create VLM: %s", exc)
        return 1

    try:
        benchmark_cls = load_benchmark_class(args.benchmark_name)
    except ValueError as exc:
        LOGGER.error("Failed to load benchmark: %s", exc)
        return 1

    try:
        benchmark_kwargs = parse_benchmark_kwargs(args.benchmark_arg)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 1

    highlight_interval = args.highlight_interval if args.highlight_interval and args.highlight_interval > 0 else None
    algorithm_kwargs = {}
    if highlight_interval is not None:
        algorithm_kwargs["highlight_interval"] = highlight_interval

    evaluator = build_instrumented_evaluator(
        benchmark_cls,
        vlm=vlm,
        output_root=run_dir,
        highlight_interval=highlight_interval,
        n_rounds=args.rounds,
        default_description=args.description,
        algorithm_kwargs=algorithm_kwargs,
        benchmark_kwargs=benchmark_kwargs,
    )

    try:
        summaries = evaluate_instances(evaluator, run_dir)
    except KeyboardInterrupt:
        LOGGER.warning("Evaluation interrupted")
        return 130

    total_instances = len(summaries)
    correct = sum(1 for item in summaries if item.get("mode_center_within_bbox"))
    with_bbox = sum(1 for item in summaries if item.get("mode_center_within_bbox") is not None)

    run_summary = {
        "run_directory": str(run_dir),
        "model_name": args.vlm_model,
        "benchmark_name": args.benchmark_name,
        "rounds": args.rounds,
        "highlight_interval": args.highlight_interval,
        "total_instances": total_instances,
        "instances_with_bbox": with_bbox,
        "center_hits": correct,
        "center_accuracy": (correct / with_bbox) if with_bbox else None,
        "instances": summaries,
    }

    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(run_summary, indent=2))
    LOGGER.info(
        "Evaluation completed: %s/%s centers inside ground-truth bbox", correct, with_bbox
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

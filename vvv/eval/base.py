"""Evaluation framework for running the VLMEVB algorithm on benchmarks.

The base class defined here orchestrates loading benchmark instances,
running the algorithm on each instance, and delegating result processing
to concrete subclasses. The concrete evaluators only need to provide
instance loading and result post-processing logic specific to the
benchmark they target.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from vvv.algorithm import Algorithm, VLMEVB
from vvv.vlm.base import VLM


@dataclass
class BenchmarkInstance:
	"""Container holding the minimum information required for evaluation."""

	instance_id: str
	observation: np.ndarray
	description: str = ""
	metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AlgorithmRunResult:
	"""Artifacts produced after running the algorithm on a single instance."""

	instance: BenchmarkInstance
	posterior_samples: np.ndarray
	estimation: Optional[np.ndarray]
	history: Sequence[Any]
	extra: Dict[str, Any] = field(default_factory=dict)


class BaseVLMEVBEvaluator(abc.ABC):
	"""Base class that evaluates the VLMEVB algorithm over a benchmark."""

	algorithm_cls = VLMEVB

	def __init__(
		self,
		*,
		vlm: VLM,
		n_rounds: int = 100,
		default_description: str = "",
		algorithm_kwargs: Optional[Dict[str, Any]] = None,
		progress_callback: Optional[
			Callable[[int, Optional[int], BenchmarkInstance], None]
		] = None,
	) -> None:
		self.vlm = vlm
		self.n_rounds = n_rounds
		self.default_description = default_description
		self.algorithm_kwargs = dict(algorithm_kwargs or {})
		self.progress_callback = progress_callback

	# --- Template methods -------------------------------------------------

	@abc.abstractmethod
	def load_instances(self) -> Iterable[BenchmarkInstance]:
		"""Yield benchmark instances to evaluate."""

	@abc.abstractmethod
	def process_result(self, result: AlgorithmRunResult) -> Any:
		"""Convert the raw run result into benchmark-specific outputs."""

	@abc.abstractmethod
	def get_ground_truth_bbox(self, instance: BenchmarkInstance) -> Optional[Dict[str, float]]:
		"""Return the ground-truth bounding box for ``instance``.

		The bounding box must be expressed as a mapping with ``left``, ``top``,
		``right``, and ``bottom`` coordinates in the same pixel space as the
		observation. Return ``None`` if no ground truth is available.
		"""

	# --- Public API -------------------------------------------------------

	def evaluate(self) -> List[Any]:
		"""Run evaluation for every instance in the benchmark."""

		instances = self.load_instances()
		iterator = iter(instances)
		total = self._infer_length(instances)
		results: List[Any] = []

		for index, instance in enumerate(iterator, start=1):
			if self.progress_callback:
				self.progress_callback(index, total, instance)
			try:
				run_result = self._evaluate_instance(instance)
				processed = self.process_result(run_result)
				results.append(processed)
			except KeyboardInterrupt:
				raise
			except Exception as exc:  # pragma: no cover - surfaced to caller
				self._handle_failure(instance, exc)
		self._on_complete(results)
		return results

	# --- Hooks ------------------------------------------------------------

	def _handle_failure(self, instance: BenchmarkInstance, exc: Exception) -> None:
		"""Hook for subclasses to customise exception handling."""

		raise

	def _on_complete(self, results: Sequence[Any]) -> None:
		"""Hook invoked after all instances have been processed."""

	# --- Core evaluation workflow ----------------------------------------

	def _evaluate_instance(self, instance: BenchmarkInstance) -> AlgorithmRunResult:
		algorithm = self._create_algorithm(instance)
		description = self._resolve_description(instance)
		algorithm.run(n_rounds=self._resolve_rounds(instance), description=description)
		posterior_samples = self._draw_posterior_samples(algorithm, instance)
		estimation = self._estimate_solution(algorithm, posterior_samples)
		history = list(algorithm.history)
		mode_region = algorithm.get_mode_region()
		mode_center = None
		if mode_region:
			mode_center = mode_region.get("center")
		bbox = self.get_ground_truth_bbox(instance)
		center_within_bbox: Optional[bool] = None
		if bbox and mode_center:
			cx = mode_center.get("x")
			cy = mode_center.get("y")
			if cx is not None and cy is not None:
				center_within_bbox = self._point_in_bbox(cx, cy, bbox)
		extra = self._collect_extra(instance, algorithm, posterior_samples)
		extra.update(
			{
				"mode_region": mode_region,
				"mode_region_center": mode_center,
				"ground_truth_bbox": bbox,
				"mode_center_within_bbox": center_within_bbox,
			}
		)
		return AlgorithmRunResult(
			instance=instance,
			posterior_samples=posterior_samples,
			estimation=estimation,
			history=history,
			extra=extra,
		)

	def _create_algorithm(self, instance: BenchmarkInstance) -> Algorithm:
		kwargs = dict(self.algorithm_kwargs)
		return self.algorithm_cls(
			observation=instance.observation,
			description=self._resolve_description(instance),
			model=self.vlm,
			**kwargs,
		)

	def _resolve_description(self, instance: BenchmarkInstance) -> str:
		return instance.description or self.default_description

	def _resolve_rounds(self, instance: BenchmarkInstance) -> int:
		return self.n_rounds

	def _draw_posterior_samples(
		self, algorithm: Algorithm, instance: BenchmarkInstance
	) -> np.ndarray:
		init = self._sampler_initial_state(algorithm, instance)
		return algorithm.posterior_sampler.sample(
			n_samples=algorithm.n_posterior_samples,
			init=init,
		)

	def _sampler_initial_state(
		self, algorithm: Algorithm, instance: BenchmarkInstance
	) -> Sequence[float]:
		return [algorithm.width / 2.0, algorithm.height / 2.0]

	def _estimate_solution(
		self, algorithm: Algorithm, posterior_samples: np.ndarray
	) -> Optional[np.ndarray]:
		if posterior_samples.size == 0:
			return None

		mode = getattr(algorithm, "estimation_mode", "mean")
		if mode == "mean":
			return posterior_samples.mean(axis=0)
		if mode == "max":
			probabilities = algorithm.unnormalized_posterior(posterior_samples)
			max_prob = probabilities.max()
			indices = np.flatnonzero(probabilities == max_prob)
			return posterior_samples[np.random.choice(indices)]
		raise ValueError(f"Unsupported estimation mode: {mode}")

	def _collect_extra(
		self,
		instance: BenchmarkInstance,
		algorithm: Algorithm,
		posterior_samples: np.ndarray,
	) -> Dict[str, Any]:
		return {
			"n_rounds": self._resolve_rounds(instance),
			"estimation_mode": getattr(algorithm, "estimation_mode", None),
		}

	@staticmethod
	def _point_in_bbox(x: float, y: float, bbox: Dict[str, float]) -> bool:
		left = float(bbox["left"])
		right = float(bbox["right"])
		top = float(bbox["top"])
		bottom = float(bbox["bottom"])
		return left <= x <= right and top <= y <= bottom

	# --- Utilities --------------------------------------------------------

	@staticmethod
	def _infer_length(instances: Iterable[BenchmarkInstance]) -> Optional[int]:
		try:
			return len(instances)  # type: ignore[arg-type]
		except TypeError:
			return None


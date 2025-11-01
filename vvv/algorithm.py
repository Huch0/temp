import abc
import logging
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import vvv.random

from pydantic import BaseModel
from PIL import Image
from .vlm import VLM

logger = logging.getLogger(__name__)


def get_query(observation, cut):
    logger.debug("Creating query masks for cut: %s", cut)
    h, w, *_ = observation.shape
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    coords = np.column_stack([xx.flatten(), yy.flatten()])
    dot = np.dot(coords.astype(float) - cut[np.newaxis, ...], cut)

    observation_p = np.array(observation)
    at = coords[dot < 0]
    observation_p[at[:, 1], at[:, 0]] = 0

    observation_n = np.array(observation)
    at = coords[dot >= 0]
    observation_n[at[:, 1], at[:, 0]] = 0

    return observation_p, observation_n


def highlight(cut, side, highlighted_path):
    highlighted_path = Path(highlighted_path)
    base_path = highlighted_path.with_name(
        f"{highlighted_path.stem}_base{highlighted_path.suffix}"
    )
    density_path = highlighted_path.with_suffix(".density.npy")
    logger.debug(
        "Updating highlight overlay at %s for side %s", highlighted_path, side
    )
    with Image.open(base_path if base_path.exists() else highlighted_path) as base:
        base = base.convert("RGBA")
        base_array = np.array(base)
    if not base_path.exists():
        base.save(base_path)
    h, w, *_ = base_array.shape
    if density_path.exists():
        density = np.load(density_path)
        if density.shape != (h, w):
            logger.warning(
                "Stored density map shape %s mismatches base size (%s, %s); resetting",
                density.shape,
                h,
                w,
            )
            density = np.zeros((h, w), dtype=np.float32)
    else:
        density = np.zeros((h, w), dtype=np.float32)
    xx, yy = np.meshgrid(np.arange(w), np.arange(h))
    index = np.column_stack([xx.flatten(), yy.flatten()])
    dot = np.dot(index.astype(float) - cut[np.newaxis, ...], cut)
    if side == +1:
        at = index[dot >= 0]
    else:
        at = index[dot < 0]
    if at.size:
        density[at[:, 1], at[:, 0]] += 1.0
    total = float(density.sum())
    if total > 0:
        prob = density / total
    else:
        prob = density
    peak = float(prob.max())
    if peak > 0:
        scaled = prob / peak
    else:
        scaled = prob
    heat_overlay = np.zeros((h, w, 4), dtype=np.uint8)
    # Simple blue-yellow-red gradient for visualizing probability mass.
    stops = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    colors = np.array(
        [
            [0, 0, 130],
            [255, 255, 0],
            [255, 0, 0],
        ],
        dtype=np.float32,
    )
    scaled = np.clip(np.power(scaled, 0.5), 0.0, 1.0)
    for channel in range(3):
        heat_overlay[..., channel] = np.interp(
            scaled, stops, colors[:, channel]
        ).astype(np.uint8)
    heat_overlay[..., 3] = (scaled * 200).astype(np.uint8)
    combined = Image.alpha_composite(
        Image.fromarray(base_array), Image.fromarray(heat_overlay)
    )
    combined.save(highlighted_path)
    np.save(density_path, density)
    logger.debug(
        "Highlight image saved to %s (mass=%s)", highlighted_path, total
    )


class Query(BaseModel): ...


class Feedback(BaseModel): ...


class Algorithm:

    def __init__(
        self,
        observation,
        *,
        estimation_mode: str = "max",
        discount: float = 0.0,
        n_posterior_samples: int = 1_000,
        burnin: int = 10_000,
        lag: int = 10,
        output_dir=None,
        highlight_interval: Optional[int] = None,
    ):
        self.observation = observation
        self.height, self.width, *_ = observation.shape
        self.estimation_mode = estimation_mode
        self.discount = discount
        self.n_posterior_samples = n_posterior_samples
        self.output_dir = Path(output_dir) if output_dir else Path.cwd()
        if output_dir:
            self.output_dir.mkdir(parents=True, exist_ok=True)
        if highlight_interval is not None and highlight_interval <= 0:
            raise ValueError("highlight_interval must be positive when provided")
        self.highlight_interval = highlight_interval
        self.highlight_path = self.output_dir / "highlighted.png"
        self.positive_path = self.output_dir / "+1.png"
        self.negative_path = self.output_dir / "-1.png"
        self.prior = vvv.random.MultivariateUniform(
            min=[0, 0],
            max=[self.width, self.height],
        )
        self._p = self.prior.prob
        self.posterior_sampler = vvv.random.MetropolisHastings(
            unnormalized_target_pdf=self.unnormalized_posterior,
            proposal=vvv.random.MultivariateUniformProposal(
                min=[0, 0],
                max=[self.width, self.height],
            ),
            burnin=burnin,
            lag=lag,
        )
        self.history = []
        logger.debug(
            "Initialized %s with observation size (%s, %s)",
            self.__class__.__name__,
            self.width,
            self.height,
        )

    def run(self, n_rounds: int = 100, description: str = ""):
        logger.info(
            "Starting run for %s rounds with estimation mode '%s'",
            n_rounds,
            self.estimation_mode,
        )
        samples = self.posterior_sampler.sample(
            n_samples=self.n_posterior_samples,
            init=[self.width / 2, self.height / 2],
        )
        logger.debug("Initial posterior sample shape: %s", samples.shape)
        estimation = None
        for self.t in range(1, n_rounds + 1):
            logger.info("Round %s/%s", self.t, n_rounds)
            cut = self.acquire(posterior_samples=samples)
            logger.debug("Selected cut: %s", cut)
            side = self.feedback(cut, description)
            logger.info("Received feedback: %s", side)
            self.update_posterior(cut, side)
            samples = self.posterior_sampler.sample(
                n_samples=self.n_posterior_samples,
                init=samples.mean(axis=0),
            )
            logger.debug("Posterior resampled; shape: %s", samples.shape)
            if self.estimation_mode == "mean":
                estimation = samples.mean(axis=0)
            elif self.estimation_mode == "max":
                prob = self.unnormalized_posterior(samples)
                max_prob_index = np.arange(len(prob))[prob == prob.max()]
                estimation = samples[np.random.choice(max_prob_index)]
            else:
                raise ValueError(f"Unknown estimation mode: {self.estimation_mode}")
            logger.debug("Current estimation: %s", estimation)
        if estimation is not None:
            logger.info("Run completed with final estimation: %s", estimation)
        else:
            logger.warning("Run completed without producing an estimation")
        return estimation

    @abc.abstractmethod
    def acquire(self, posterior_samples, *args, **kwargs): ...

    @abc.abstractmethod
    def feedback(self, query, description, *args, **kwargs): ...

    @abc.abstractmethod
    def likelihood(self, x, query, feedback):
        """Calculates the likelihood of observing feedback given a query and a hypothesis.

        This method computes P(feedback | query, x), where 'x' represents a
        hypothesized "true" state (e.g., a pixel coordinate).

        Args:
            x (np.ndarray): An array of pixel coordinates.
                Its shape is `(..., 2)`, where `...` denotes any number of
                leading dimensions (`x_dims`).
            query (np.ndarray): An array of `Query` objects.
                The elements can be of any typeinheriting from a base `Query` class.
                Its shape is `(...,)`, where `...` denotes the query dimensions
                (`query_dims`).
            feedback (np.ndarray): An array of `Feedback` objects, or a single
                `Feedback` object. Its shape must be either the same as `query`'s
                shape or an empty tuple `()`.

        Returns:
            np.ndarray: An array of likelihood values. The output shape is
                `(x_dims..., query_dims...)`. The value at each index is calculated
                as follows:
                - If `feedback` shape is `()`:
                `output[i..., j...] = P(feedback | query[j...], x[i...])`
                - Otherwise:
                `output[i..., j...] = P(feedback[j...] | query[j...], x[i...])`
        """
        ...

    def unnormalized_posterior(self, x):
        prob = self.prior.prob(x)
        for query, feedback in self.history:
            prob = prob * self.likelihood(x, query, feedback)
        return prob

    def update_posterior(self, query, feedback):
        self.history.append((query, feedback))
        logger.debug(
            "Posterior updated; history length now %s", len(self.history)
        )
        if self.highlight_path.exists():
            highlight(query, feedback, self.highlight_path)
        else:
            logger.warning(
                "Highlight path %s does not exist; skipping overlay update",
                self.highlight_path,
            )
        self._snapshot_round_artifacts()

    def _snapshot_round_artifacts(self):
        if not self.highlight_interval:
            return
        if getattr(self, "t", None) is None:
            return
        interval = self.highlight_interval
        if interval is None:
            return
        if self.t % interval != 0:
            return
        round_dir = self.output_dir / f"{self.t}"
        round_dir.mkdir(parents=True, exist_ok=True)
        highlight_target = round_dir / "highlighted.png"
        if self.highlight_path.exists():
            shutil.copy2(self.highlight_path, highlight_target)
        else:
            logger.debug(
                "No highlight image at %s for round %s; skipping copy",
                self.highlight_path,
                self.t,
            )
        positive_target = round_dir / "+1.png"
        if self.positive_path.exists():
            shutil.copy2(self.positive_path, positive_target)
        else:
            logger.debug(
                "No positive query image at %s for round %s; skipping copy",
                self.positive_path,
                self.t,
            )
        logger.debug("Round %s artifacts written to %s", self.t, round_dir)


class EquiVolumeBisection(Algorithm):

    def acquire(self, posterior_samples):
        cuts = np.array(
            list(
                vvv.random.divide_rect_in_two(
                    x=0,
                    y=0,
                    w=self.width,
                    h=self.height,
                )
                for _ in range(5_000)
            )
        )
        logger.debug("Sampled %s candidate cuts", cuts.shape[0])
        likelihood = self.likelihood(posterior_samples, cuts, side=+1)
        likelihood = np.stack([likelihood, 1 - likelihood], axis=-1)
        score = likelihood.mean(axis=0).min(axis=-1)
        max_score_index = np.arange(len(score))[score == score[~np.isnan(score)].max()]
        chosen_cut = cuts[np.random.choice(max_score_index)]
        logger.debug("Chosen cut for acquisition: %s", chosen_cut)
        return chosen_cut

    def feedback(self, query, description=""):
        imgs = get_query(observation=self.observation, cut=query)
        positive_path = self.output_dir / "+1.png"
        negative_path = self.output_dir / "-1.png"
        Image.fromarray(imgs[0]).save(positive_path)
        Image.fromarray(imgs[1]).save(negative_path)
        logger.info("Saved feedback query image to %s", positive_path, negative_path)
        return int(input("Which side?"))

    def likelihood(self, x, cut, side):
        x = np.asarray(x, dtype=float)
        cut = np.asarray(cut, dtype=float)
        side = np.asarray(side, dtype=float)
        assert x.shape[-1] == cut.shape[-1]
        assert side.ndim == 0 or cut.shape[:-1] == side.shape
        x_shape = x.shape
        cut_shape = cut.shape
        X = np.reshape(
            x,
            x_shape[:-1] + (1,) * len(cut_shape[:-1]) + (x_shape[-1],),
        )
        Cut = np.reshape(
            cut,
            (1,) * len(x_shape[:-1]) + cut_shape,
        )
        test = side * ((X - Cut) * Cut).sum(axis=-1)
        return np.where(test >= 0, 1.0 - self.discount, self.discount)


class VLMEVB(Algorithm):
    def __init__(self, observation, description: str = "", model: VLM = None, **kwargs):
        """VLM-guided EVB algorithm.

        Args:
            observation: image array passed to Algorithm.
            description: textual description for the VLM to use when requesting feedback.
            model: a VLM instance with a get_feedback(img, description) method.
            **kwargs: forwarded to Algorithm.__init__ (estimation_mode, discount, etc.).
        """
        super().__init__(observation, **kwargs)
        self.model = model
        self.description = description

    def acquire(self, posterior_samples):
        cuts = np.array(
            list(
                vvv.random.divide_rect_in_two(
                    x=0,
                    y=0,
                    w=self.width,
                    h=self.height,
                )
                for _ in range(5_000)
            )
        )
        logger.debug("Sampled %s candidate cuts", cuts.shape[0])
        likelihood = self.likelihood(posterior_samples, cuts, side=+1)
        likelihood = np.stack([likelihood, 1 - likelihood], axis=-1)
        score = likelihood.mean(axis=0).min(axis=-1)
        max_score_index = np.arange(len(score))[score == score[~np.isnan(score)].max()]
        chosen_cut = cuts[np.random.choice(max_score_index)]
        logger.debug("Chosen cut for acquisition: %s", chosen_cut)
        return chosen_cut

    def feedback(self, query, description):
        imgs = get_query(observation=self.observation, cut=query)
        positive_img = Image.fromarray(imgs[0])
        negative_img = Image.fromarray(imgs[1])
        positive_path = self.output_dir / "+1.png"
        negative_path = self.output_dir / "-1.png"
        positive_img.save(positive_path)
        negative_img.save(negative_path)
        logger.info(
            "Saved VLM query images to %s and %s", positive_path, negative_path
        )
        # Use VLM to get feedback without writing temporary files for encoding
        desc = description or self.description
        if self.model is None:
            raise ValueError("VLMEVB requires a VLM model for automated feedback")
        feedback = self.model.get_feedback(positive_img, desc)
        logger.info("VLM provided feedback: %s", feedback)
        return feedback


    def likelihood(self, x, cut, side):
        x = np.asarray(x, dtype=float)
        cut = np.asarray(cut, dtype=float)
        side = np.asarray(side, dtype=float)
        assert x.shape[-1] == cut.shape[-1]
        assert side.ndim == 0 or cut.shape[:-1] == side.shape
        x_shape = x.shape
        cut_shape = cut.shape
        X = np.reshape(
            x,
            x_shape[:-1] + (1,) * len(cut_shape[:-1]) + (x_shape[-1],),
        )
        Cut = np.reshape(
            cut,
            (1,) * len(x_shape[:-1]) + cut_shape,
        )
        test = side * ((X - Cut) * Cut).sum(axis=-1)
        return np.where(test >= 0, 1.0 - self.discount, self.discount)

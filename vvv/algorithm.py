import abc
import logging
import shutil
from pathlib import Path
from typing import Any, Dict, Optional
import matplotlib.pyplot as plt
import pickle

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


def _highlight_base_path(highlighted_path: Path) -> Path:
    return highlighted_path.with_name(
        f"{highlighted_path.stem}_base{highlighted_path.suffix}"
    )


def _highlight_density_path(highlighted_path: Path) -> Path:
    return highlighted_path.with_suffix(".density.npy")


def _convex_hull(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    if pts.size == 0:
        return pts.reshape(0, 2)
    pts = np.unique(pts, axis=0)
    if len(pts) <= 1:
        return pts
    order = np.lexsort((pts[:, 1], pts[:, 0]))
    pts = pts[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)

    upper = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)

    hull = lower[:-1] + upper[:-1]
    if not hull:
        hull = lower or upper
    return np.asarray(hull, dtype=float)


def highlight(cut, side, highlighted_path):
    highlighted_path = Path(highlighted_path)
    base_path = _highlight_base_path(highlighted_path)
    density_path = _highlight_density_path(highlighted_path)
    logger.debug("Updating highlight overlay at %s for side %s", highlighted_path, side)
    with Image.open(base_path if base_path.exists() else highlighted_path) as base:
        base = base.convert("RGBA")
        base_array = np.array(base)
    if not base_path.exists():
        base.save(base_path)
    h, w, *_ = base_array.shape
    if density_path.exists():
        density = np.load(density_path, allow_pickle=False)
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
    scaled_flat = scaled.reshape(-1)
    for channel in range(3):
        channel_values = np.interp(scaled_flat, stops, colors[:, channel]).reshape(h, w)
        heat_overlay[..., channel] = channel_values.astype(np.uint8)
    heat_overlay[..., 3] = (scaled * 200).astype(np.uint8)
    combined = Image.alpha_composite(
        Image.fromarray(base_array), Image.fromarray(heat_overlay)
    )
    combined.save(highlighted_path)
    np.save(density_path, density)
    logger.debug("Highlight image saved to %s (mass=%s)", highlighted_path, total)


class Query(BaseModel): ...


class Feedback(BaseModel): ...


class Algorithm:

    def __init__(
        self,
        observation,
        *,
        estimation_mode: str = "max",
        discount: float = 0.2,
        n_posterior_samples: int = 1_000,
        burnin: int = 10_000,
        lag: int = 10,
        output_dir=None,
        highlight_interval: Optional[int] = None,
        crop_interval: Optional[int] = 10,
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
        if crop_interval is not None and crop_interval <= 0:
            raise ValueError("crop_interval must be positive when provided")
        self.highlight_interval = highlight_interval
        self.crop_interval = crop_interval
        self.highlight_path = self.output_dir / "highlighted.png"
        self.positive_path = self.output_dir / "+1.png"
        self.negative_path = self.output_dir / "-1.png"
        self.crop_dir = self.output_dir / "crops"
        if self.crop_interval:
            self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.burnin = burnin
        self.lag = lag
        # self.prior = vvv.random.MultivariateUniform(
        #     min=[0, 0],
        #     max=[self.width, self.height],
        # )
        # self._p = self.prior.prob
        # self.posterior_sampler = vvv.random.MetropolisHastings(
        #     unnormalized_target_pdf=self.unnormalized_posterior,
        #     proposal=vvv.random.MultivariateUniformProposal(
        #         min=[0, 0],
        #         max=[self.width, self.height],
        #     ),
        #     burnin=burnin,
        #     lag=lag,
        # )
        # self.history = []\
        self.init_posterior()
        logger.debug(
            "Initialized %s with observation size (%s, %s)",
            self.__class__.__name__,
            self.width,
            self.height,
        )

    def init_posterior(self):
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
            burnin=self.burnin,
            lag=self.lag,
        )
        self.history = []



    def run(self, n_rounds: int = 100, description: str = ""):

        self.t = 0
        for _ in range(n_rounds // self.crop_interval):
            estimation = self._run(n_rounds=self.crop_interval, description=description, t=self.t)
            self.observation = self._maybe_crop_region(estimation)
            print(self.observation.shape)
            self.height, self.width, *_ = self.observation.shape
            self.init_posterior()

            # init highlighted_base.png and highlighted_density.npy
            # replace base_path img to self.observation
            # remove highlighted_density.npy
            base_path = _highlight_base_path(self.highlight_path)                
            with Image.fromarray(self.observation) as base:
                base = base.convert("RGBA")
                base.save(base_path)
                
            if (self.output_dir / "highlighted.density.npy").exists():
                (self.output_dir / "highlighted.density.npy").unlink()

    def _run(self, n_rounds: int = 100, description: str = "", t=None):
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
        for self.t in range(t, t + n_rounds + 1):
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
            # # plot samples

            # fig, ax = plt.subplots()
            # ax.imshow(self.observation)
            # ax.scatter(samples[:, 0], samples[:, 1], alpha=0.1)

            logger.debug("Posterior resampled; shape: %s", samples.shape)
            if self.estimation_mode == "mean":
                estimation = samples.mean(axis=0)
            elif self.estimation_mode == "max":
                prob = self.unnormalized_posterior(samples)
                max_prob_index = np.arange(len(prob))[prob == prob.max()]
                estimation = samples[np.random.choice(max_prob_index)]
            else:
                raise ValueError(f"Unknown estimation mode: {self.estimation_mode}")

            # save estimations.npy
            with open(self.output_dir / f"estimations_{self.t}.npy", "wb") as f:
                np.save(f, estimation)

            # logger.debug("Current estimation: %s", estimation)
            # mean_sample = samples.mean(axis=0)
            # prob = self.unnormalized_posterior(samples)
            # max_prob_index = np.arange(len(prob))[prob == prob.max()]
            # max_sample = samples[np.random.choice(max_prob_index)]
            # ax.scatter(mean_sample[0], mean_sample[1], color="blue", label="Mean")
            # ax.scatter(max_sample[0], max_sample[1], color="red", label="Max")
            # fig.savefig(self.output_dir / f"samples_round.png")
            # plt.close(fig)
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
        logger.debug("Posterior updated; history length now %s", len(self.history))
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

    def _density_path(self) -> Path:
        return _highlight_density_path(self.highlight_path)        

    def _maybe_crop_region(self, estimation):
        if not self.crop_interval:
            return
        if getattr(self, "t", None) is None:
            return
        if self.t % self.crop_interval != 0:
            return
        if estimation is None:
            return
        try:
            cx, cy = float(estimation[0]), float(estimation[1])
        except (TypeError, ValueError, IndexError):
            logger.debug("Invalid estimation %s; skipping crop", estimation)
            return
        if not np.isfinite(cx) or not np.isfinite(cy):
            logger.debug("Non-finite estimation (%s, %s); skipping crop", cx, cy)
            return
        crop_width = max(1, int(round(self.width / 2)))
        crop_height = max(1, int(round(self.height / 2)))
        half_w = crop_width / 2.0
        half_h = crop_height / 2.0
        left = int(round(cx - half_w))
        top = int(round(cy - half_h))
        left = min(max(0, left), max(0, self.width - crop_width))
        top = min(max(0, top), max(0, self.height - crop_height))
        right = left + crop_width
        bottom = top + crop_height
        if right <= left or bottom <= top:
            logger.debug("Degenerate crop bounds (%s, %s, %s, %s); skipping", left, top, right, bottom)
            return
        crop = Image.fromarray(self.observation).crop((left, top, right, bottom))
        
        # upscale crop to original image size for better visibility
        crop = crop.resize((self.width, self.height), Image.NEAREST)
        
        crop_path = self.crop_dir / f"crop_{self.t}.png"
        crop.save(crop_path)
        logger.debug(
            "Saved crop for round %s to %s with bounds (%s, %s, %s, %s)",
            self.t,
            crop_path,
            left,
            top,
            right,
            bottom,
        )
        
        return np.asarray(crop)

    def _load_density_map(self) -> Optional[np.ndarray]:
        density_path = self._density_path()
        if not density_path.exists():
            logger.debug("Density map not found at %s", density_path)
            return None
        try:
            density = np.load(density_path, allow_pickle=False)
        except Exception:  # pragma: no cover - defensive path
            logger.exception("Failed to load density map from %s", density_path)
            return None
        if density.ndim != 2:
            logger.warning(
                "Density map at %s has unexpected shape %s; ignoring",
                density_path,
                density.shape,
            )
            return None
        return np.asarray(density, dtype=np.float64)

    def get_mode_region(self) -> Optional[Dict[str, Any]]:
        """Return the connected component around the maximum posterior mode.

        The returned polygon corresponds to the set of pixels that share the
        maximum probability density and are 4-connected to the global mode.
        """

        density = self._load_density_map()
        if density is None:
            return None
        total = float(density.sum())
        if not np.isfinite(total) or total <= 0.0:
            logger.debug("Density map total mass non-positive; returning None")
            return None
        prob = density / total
        flat = prob.reshape(-1)
        if flat.size == 0:
            return None

        peak_idx = int(np.argmax(flat))
        peak_y, peak_x = np.unravel_index(peak_idx, prob.shape)
        peak_value = float(prob[peak_y, peak_x])
        tolerance = max(1e-9, peak_value * 1e-6)
        plateau_mask = np.isclose(prob, peak_value, rtol=1e-6, atol=tolerance)

        h, w = prob.shape
        component_mask = np.zeros_like(plateau_mask, dtype=bool)
        stack = [(peak_y, peak_x)]
        while stack:
            y, x = stack.pop()
            if component_mask[y, x] or not plateau_mask[y, x]:
                continue
            component_mask[y, x] = True
            if y > 0:
                stack.append((y - 1, x))
            if y + 1 < h:
                stack.append((y + 1, x))
            if x > 0:
                stack.append((y, x - 1))
            if x + 1 < w:
                stack.append((y, x + 1))

        ys, xs = np.nonzero(component_mask)
        if xs.size == 0:
            return None

        weights = prob[component_mask]
        mass_selected = float(weights.sum())
        xs_f = xs.astype(np.float64)
        ys_f = ys.astype(np.float64)
        center_x = float(np.average(xs_f + 0.5, weights=weights))
        center_y = float(np.average(ys_f + 0.5, weights=weights))

        corners = []
        for y, x in zip(ys_f, xs_f):
            x0, y0 = x, y
            corners.extend(
                [
                    (x0, y0),
                    (x0 + 1.0, y0),
                    (x0 + 1.0, y0 + 1.0),
                    (x0, y0 + 1.0),
                ]
            )
        corners = np.asarray(corners, dtype=float)
        hull = _convex_hull(corners)
        if hull.shape[0] < 3:
            x0 = xs_f.min()
            x1 = xs_f.max() + 1.0
            y0 = ys_f.min()
            y1 = ys_f.max() + 1.0
            hull = np.array(
                [
                    [x0, y0],
                    [x1, y0],
                    [x1, y1],
                    [x0, y1],
                ],
                dtype=float,
            )

        polygon = [{"x": float(pt[0]), "y": float(pt[1])} for pt in hull]

        bbox = {
            "left": float(xs_f.min()),
            "right": float(xs_f.max() + 1.0),
            "top": float(ys_f.min()),
            "bottom": float(ys_f.max() + 1.0),
        }

        region = {
            "mass": mass_selected,
            "threshold": peak_value,
            "peak": {
                "x": int(peak_x),
                "y": int(peak_y),
                "probability": peak_value,
            },
            "center": {"x": center_x, "y": center_y},
            "polygon": polygon,
            "bbox": bbox,
            "image_size": {
                "width": int(prob.shape[1]),
                "height": int(prob.shape[0]),
            },
            "selected_pixel_count": int(weights.size),
            "probability_map_path": str(self._density_path()),
        }
        logger.debug(
            "Mode region mass %.4f with %s vertices",
            region["mass"],
            len(polygon),
        )
        return region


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
        Image.fromarray(imgs[0]).save(self.positive_path)
        Image.fromarray(imgs[1]).save(self.negative_path)
        logger.info(
            "Saved feedback query images to %s and %s",
            self.positive_path,
            self.negative_path,
        )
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
        self.xy_mode = "y"

    def acquire(self, posterior_samples):
        cuts = np.array(
            list(
                vvv.random.divide_rect_in_two(
                    x=0,
                    y=0,
                    w=self.width,
                    h=self.height,
                    mode=self.xy_mode,
                )
                for _ in range(5_000)
            )
        )
        self.xy_mode = "x" if self.xy_mode == "y" else "y"
        logger.debug("Sampled %s candidate cuts", cuts.shape[0])
        likelihood = self.likelihood(posterior_samples, cuts, side=+1)
        likelihood = np.stack([likelihood, 1 - likelihood], axis=-1)
        score = likelihood.mean(axis=0).min(axis=-1)
        max_score_index = np.arange(len(score))[score == score[~np.isnan(score)].max()]
        chosen_cut = cuts[np.random.choice(max_score_index)]
        logger.debug("Chosen cut for acquisition: %s", chosen_cut)
        return chosen_cut

    # def feedback(self, query, description):
    #     imgs = get_query(observation=self.observation, cut=query)
    #     positive_img = Image.fromarray(imgs[0])
    #     negative_img = Image.fromarray(imgs[1])
    #     positive_img.save(self.positive_path)
    #     negative_img.save(self.negative_path)
    #     logger.info(
    #         "Saved VLM query images to %s and %s",
    #         self.positive_path,
    #         self.negative_path,
    #     )
    #     # Use VLM to get feedback without writing temporary files for encoding
    #     desc = description or self.description
    #     if self.model is None:
    #         raise ValueError("VLMEVB requires a VLM model for automated feedback")
    #     feedback = self.model.get_feedback(positive_img, desc)
    #     logger.info("VLM provided feedback: %s", feedback)
    #     return feedback

    def feedback(self, query, description):
        imgs = get_query(observation=self.observation, cut=query)
        positive_img = Image.fromarray(imgs[0])
        negative_img = Image.fromarray(imgs[1])
        positive_img.save(self.positive_path)
        negative_img.save(self.negative_path)
        logger.info(
            "Saved VLM query images to %s and %s",
            self.positive_path,
            self.negative_path,
        )
        # Use VLM to get feedback without writing temporary files for encoding
        desc = description or self.description
        if self.model is None:
            raise ValueError("VLMEVB requires a VLM model for automated feedback")
        # randomly select one of the two images to send to the VLM
        selected = "negative" if np.random.rand() < 0.5 else "positive"
        selected_img = positive_img if selected == "positive" else negative_img
        feedback = self.model.get_feedback(selected_img, desc)
        if selected == "positive":
            feedback = +1 if feedback == 1 else -1
        else:
            feedback = -1 if feedback == 1 else +1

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

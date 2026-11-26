"""Engagement scorers: features -> probability that the person wants a greeting.

RuleScorer is the hand-tuned MVP and the fallback. ModelScorer loads a
scikit-learn pipeline trained by analysis/train_classifier.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .features import FEATURE_NAMES, feature_vector


@dataclass
class RuleWeights:
    bias: float = -3.0
    facing: float = 2.5  # facing the robot is the strongest cue
    approach: float = 2.0  # per m/s of approach speed
    slowing: float = 1.0  # per m/s^2 of deceleration, clipped
    near: float = 1.5  # 1 at the robot, 0 at max_range
    max_range: float = 4.0


class RuleScorer:
    def __init__(self, w: RuleWeights | None = None):
        self.w = w or RuleWeights()

    def score(self, f: dict[str, float]) -> float:
        w = self.w
        near = max(0.0, 1.0 - f["distance"] / w.max_range)
        z = (
            w.bias
            + w.facing * f["facing"]
            + w.approach * max(-1.0, min(1.5, f["approach_speed"]))
            + w.slowing * max(0.0, min(1.0, f["deceleration"]))
            + w.near * near
        )
        return 1.0 / (1.0 + math.exp(-z))


class ModelScorer:
    """Wraps a joblib-saved sklearn estimator with predict_proba."""

    def __init__(self, path: str):
        import joblib

        bundle = joblib.load(path)
        self.model = bundle["model"]
        names = bundle.get("feature_names", FEATURE_NAMES)
        if list(names) != FEATURE_NAMES:
            raise ValueError("Model was trained on a different feature set; retrain it.")

    def score(self, f: dict[str, float]) -> float:
        return float(self.model.predict_proba([feature_vector(f)])[0][1])


def make_scorer(model_path: str = "", weights: RuleWeights | None = None):
    """Model if a path is given and loads, else the rule scorer."""
    if model_path:
        return ModelScorer(model_path)
    return RuleScorer(weights)

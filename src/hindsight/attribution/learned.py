"""Learned attributor over execution-graph features (CPU, scikit-learn).

This is the deployable model: it predicts the decisive step from a *single* trace,
in one forward pass, using only observable graph/text features — no replay and no
oracle at inference time. It is trained on labels that the counterfactual search
(or any auto-labeler) provides, distilling that expensive causal signal into a
cheap predictor.

A GPU graph-neural-network variant lives in ``attribution.gnn`` (optional).
"""

from __future__ import annotations

import time
from typing import List

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression

from ..graph.features import featurize_run
from ..schema import Run
from .base import Attribution, Attributor


class LearnedAttributor(Attributor):
    requires_training = True

    # consistency features carry the causal signal; structural ones are positional.
    CONSISTENCY_KEYS = {"has_value", "sibling_outlier", "n_consumed_numeric",
                        "copy_break", "agg_break"}

    def __init__(self, model: str = "logreg", target: str = "step", seed: int = 0,
                 feature_set: str = "all"):
        self.model_kind = model
        self.target = target  # "step" (decisive event) or "agent" (culprit agent)
        self.seed = seed
        self.feature_set = feature_set  # "all" | "structural" | "consistency"
        suffix = "" if feature_set == "all" else f"_{feature_set}"
        self.name = f"learned_{model}{suffix}"
        self.vec = DictVectorizer(sparse=False)
        if model == "logreg":
            self.clf = LogisticRegression(max_iter=2000, class_weight="balanced")
        elif model == "gbm":
            self.clf = GradientBoostingClassifier(random_state=seed)
        else:
            raise ValueError(f"Unknown model: {model}")
        self._fitted = False

    def _filter(self, f: dict) -> dict:
        if self.feature_set == "structural":
            return {k: v for k, v in f.items() if k not in self.CONSISTENCY_KEYS}
        if self.feature_set == "consistency":
            return {k: v for k, v in f.items()
                    if k in self.CONSISTENCY_KEYS or k in ("agent", "role", "type")}
        return f

    def fit(self, runs: List[Run]) -> "LearnedAttributor":
        X, y = [], []
        for run in runs:
            if run.ground_truth is None:
                continue
            feats, events = featurize_run(run)
            for f, ev in zip(feats, events):
                X.append(self._filter(f))
                if self.target == "agent":
                    y.append(1 if ev.agent == run.ground_truth.culprit_agent else 0)
                else:
                    y.append(1 if ev.id == run.ground_truth.decisive_event_id else 0)
        if not X or sum(y) == 0:
            raise ValueError("No usable training data (need labeled runs with positives).")
        Xv = self.vec.fit_transform(X)
        self.clf.fit(Xv, y)
        self._fitted = True
        return self

    def _scores(self, feats) -> np.ndarray:
        Xv = self.vec.transform(feats)
        if hasattr(self.clf, "predict_proba"):
            return self.clf.predict_proba(Xv)[:, 1]
        return self.clf.decision_function(Xv)

    def attribute(self, run: Run) -> Attribution:
        if not self._fitted:
            raise RuntimeError("LearnedAttributor must be fit() before use.")
        t0 = time.time()
        feats, events = featurize_run(run)
        if not events:
            return Attribution(run.run_id, self.name, overhead_s=time.time() - t0)
        feats = [self._filter(f) for f in feats]
        scores = self._scores(feats)
        best = int(np.argmax(scores))
        ev = events[best]

        agent_scores = {}
        for s, e in zip(scores, events):
            agent_scores[e.agent] = max(agent_scores.get(e.agent, float("-inf")), float(s))

        return Attribution(
            run_id=run.run_id,
            method=self.name,
            predicted_agent=ev.agent,
            predicted_event_id=ev.id,
            predicted_step_index=ev.step_index,
            agent_scores=agent_scores,
            overhead_s=time.time() - t0,
        )

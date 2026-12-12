"""Rank pangenome features with tree-ensemble importances."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier


def _xgboost_classifier(random_state, n_estimators):
    """Return an XGBoost classifier, or None when xgboost is not installed."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    return XGBClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        eval_metric="logloss",
        verbosity=0,
    )


class Feature_Selector_Class:
    """Rank gene clusters by importance under three tree ensembles.

    Each ensemble is fitted on the full matrix and its ``feature_importances_``
    are returned as a sorted Series. The three rankings rarely agree exactly;
    comparing them is the point, and the shared top features are the ones worth
    carrying into the classifier stage.
    """

    def __init__(self, n_estimators=100, random_state=42, class_weight="balanced"):
        self.n_estimators = int(n_estimators)
        self.random_state = int(random_state)
        self.class_weight = class_weight
        self.rankings = {}
        self.models = {}

    def _build_models(self):
        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                class_weight=self.class_weight,
            ),
            "extra_trees": ExtraTreesClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                class_weight=self.class_weight,
            ),
        }
        xgb = _xgboost_classifier(self.random_state, self.n_estimators)
        if xgb is not None:
            models = {"xgboost": xgb, **models}
        else:
            print("[Features] xgboost is not installed; ranking with the two sklearn ensembles only.")
        return models

    def rank(self, features, labels):
        """Fit each ensemble and return {model name: importance Series}."""
        features = pd.DataFrame(features)
        self.models = self._build_models()
        self.rankings = {}

        for name, model in self.models.items():
            model.fit(features, np.asarray(labels))
            importance = pd.Series(
                model.feature_importances_, index=features.columns, name=name
            ).sort_values(ascending=False)
            self.rankings[name] = importance
            non_zero = int((importance > 0).sum())
            print(f"[Features] {name}: {non_zero}/{len(importance)} clusters with non-zero importance")

        return self.rankings

    def top_features(self, method="random_forest", n_features=20):
        """Return the top ``n_features`` cluster names under one ranking."""
        if not self.rankings:
            raise RuntimeError("Call rank() before top_features().")
        if method not in self.rankings:
            raise KeyError(
                f"No ranking named '{method}'. Available: {sorted(self.rankings)}"
            )
        return list(self.rankings[method].head(n_features).index)

    def consensus(self, n_features=20):
        """Average the per-model ranks and return the clusters all models agree on.

        A cluster missing from one model's top list is still scored, so the
        result is an ordering over every feature, not an intersection.
        """
        if not self.rankings:
            raise RuntimeError("Call rank() before consensus().")
        rank_frame = pd.DataFrame(
            {name: series.rank(ascending=False) for name, series in self.rankings.items()}
        )
        mean_rank = rank_frame.mean(axis=1).sort_values()
        summary = rank_frame.loc[mean_rank.index].copy()
        summary["mean_rank"] = mean_rank
        return summary.head(n_features)

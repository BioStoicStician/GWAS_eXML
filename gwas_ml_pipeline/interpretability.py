"""Rank gene clusters by their SHAP contribution to the predicted phenotype."""

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

TREE_MODEL_HINT = (
    "SHAP's TreeExplainer needs a tree ensemble (RandomForest, ExtraTrees, "
    "GradientBoosting, XGBoost, LightGBM or CatBoost). Fit one of those for the "
    "explanation stage, even when another model scored higher."
)


class Shap_Ranker_Class:
    """Explain a fitted tree model's phenotype probabilities with SHAP.

    Contributions are reported for the positive class on the probability scale,
    so a value of 0.04 means that cluster moved the predicted probability up by
    four percentage points for that strain. The additivity check verifies that
    the baseline plus the contributions reproduces the model's own probability;
    it fails loudly rather than returning numbers that do not add up.
    """

    def __init__(self, model, features, background_size=100, random_state=42, positive_class=1):
        self.model = self._unwrap(model)
        self.features = pd.DataFrame(features)
        self.background_size = int(background_size)
        self.random_state = int(random_state)
        self.positive_class = positive_class
        self.explanation = None

    @staticmethod
    def _unwrap(model):
        if isinstance(model, Pipeline):
            raise TypeError(
                "A scikit-learn Pipeline was passed. " + TREE_MODEL_HINT
            )
        if not hasattr(model, "estimators_") and not hasattr(model, "get_booster"):
            raise TypeError(
                f"{type(model).__name__} is not a tree ensemble. " + TREE_MODEL_HINT
            )
        return model

    def explain(self):
        """Compute SHAP values for every strain. Returns a shap.Explanation."""
        background = self.features.sample(
            n=min(self.background_size, len(self.features)), random_state=self.random_state
        )
        explainer = shap.TreeExplainer(
            self.model,
            background,
            feature_perturbation="interventional",
            model_output="probability",
        )
        explanation = explainer(self.features)

        if explanation.values.ndim == 3:
            class_index = list(self.model.classes_).index(self.positive_class)
            explanation = explanation[:, :, class_index]
        else:
            class_index = 1

        predicted_probability = self.model.predict_proba(self.features)[:, class_index]
        reconstructed = explanation.base_values + explanation.values.sum(axis=1)
        np.testing.assert_allclose(reconstructed, predicted_probability, atol=1e-5)
        print(
            f"[SHAP] Additivity check passed for {len(self.features)} strains "
            f"(baseline probability {float(np.mean(explanation.base_values)):.3f})"
        )

        self.explanation = explanation
        return explanation

    def _require_explanation(self):
        if self.explanation is None:
            self.explain()
        return self.explanation

    def importance(self):
        """Mean absolute SHAP value per cluster, highest first."""
        explanation = self._require_explanation()
        return pd.Series(
            np.abs(explanation.values).mean(axis=0),
            index=self.features.columns,
            name="mean absolute SHAP",
        ).sort_values(ascending=False)

    def values_frame(self, strain_ids=None):
        """SHAP values as a strain x cluster DataFrame."""
        explanation = self._require_explanation()
        index = self.features.index if strain_ids is None else pd.Index(strain_ids)
        return pd.DataFrame(explanation.values, index=index, columns=self.features.columns)

    def group_means(self, labels, predictions=None, correct_only=False, group_names=None):
        """Mean signed SHAP per cluster within each phenotype group.

        The sign is what separates the groups: a cluster can push the severe
        strains up and the non-severe strains down, and averaging across all
        strains would hide that. With ``correct_only`` the average is taken over
        the strains the model classified correctly, so misclassified strains do
        not blur the contrast.
        """
        shap_frame = self.values_frame()
        labels = pd.Series(np.asarray(labels), index=shap_frame.index, name="label")

        if correct_only:
            if predictions is None:
                predictions = self.model.predict(self.features)
            predictions = pd.Series(np.asarray(predictions), index=shap_frame.index)
            correct = labels == predictions
            print(
                f"[SHAP] Averaging over {int(correct.sum())}/{len(correct)} correctly "
                "classified strains"
            )
            shap_frame = shap_frame[correct]
            labels = labels[correct]

        grouped = shap_frame.groupby(labels).mean().T
        if group_names:
            grouped = grouped.rename(columns=group_names)
        else:
            grouped = grouped.rename(columns=lambda value: f"class {value}")
        grouped.index.name = "gene"

        order = grouped.abs().max(axis=1).sort_values(ascending=False).index
        return grouped.loc[order]

    def top_table(self, n_features=20, annotation=None):
        """Importance table for the top clusters, with Roary annotations when given."""
        importance = self.importance().head(n_features).to_frame()
        importance["carried_by_strains"] = self.features[importance.index].sum().astype(int)
        importance["fraction_of_strains"] = (
            importance["carried_by_strains"] / len(self.features)
        ).round(3)
        if annotation is not None:
            importance["annotation"] = pd.Series(annotation).reindex(importance.index).fillna("")
        return importance

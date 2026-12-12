"""Benchmark classifiers on the labelled pangenome matrix."""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def _optional_models(random_state):
    """Gradient-boosting libraries that may or may not be installed."""
    models = {}
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=200, random_state=random_state, eval_metric="logloss", verbosity=0
        )
    except ImportError:
        pass
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(random_state=random_state, verbose=-1)
    except ImportError:
        pass
    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(random_state=random_state, verbose=0)
    except ImportError:
        pass
    return models


def build_model_zoo(random_state=42, class_weight="balanced"):
    """Return the default classifiers, keyed by display name.

    Models that need scaled inputs are wrapped in a pipeline so the scaler is
    fitted inside each cross-validation fold rather than on the whole matrix.
    """
    zoo = {
        "LogisticRegression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000, random_state=random_state, class_weight=class_weight
            ),
        ),
        "LDA": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()),
        "SVC": make_pipeline(
            StandardScaler(),
            SVC(probability=True, random_state=random_state, class_weight=class_weight),
        ),
        "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "MLP": make_pipeline(
            StandardScaler(),
            MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state),
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=random_state, class_weight=class_weight
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=200, random_state=random_state, class_weight=class_weight
        ),
        "AdaBoost": AdaBoostClassifier(random_state=random_state),
        "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
    }
    zoo.update(_optional_models(random_state))
    return zoo


def score_predictions(labels, predicted, probability=None):
    """Accuracy, precision, recall, F1 and (when available) ROC AUC."""
    scores = {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
    }
    if probability is not None and len(np.unique(labels)) == 2:
        scores["roc_auc"] = roc_auc_score(labels, probability)
    else:
        scores["roc_auc"] = np.nan
    return scores


class Classifier_Benchmark_Class:
    """Cross-validated comparison of classifiers on gene presence/absence.

    Every metric comes from out-of-fold predictions produced by
    ``cross_val_predict``: each strain is scored by a model that never saw it
    during fitting. Pangenome matrices are wide and short, so a single
    train/test split is noisy; the default is stratified k-fold, and
    ``n_repeats`` averages over several shuffles of it.
    """

    def __init__(self, n_splits=5, n_repeats=1, random_state=42, class_weight="balanced"):
        self.n_splits = int(n_splits)
        self.n_repeats = max(1, int(n_repeats))
        self.random_state = int(random_state)
        self.class_weight = class_weight
        self.models = build_model_zoo(random_state=random_state, class_weight=class_weight)
        self.out_of_fold_probability = {}
        self.results = None
        self._reported_splits = None

    def _n_splits_for(self, labels):
        smallest_class = int(pd.Series(np.asarray(labels)).value_counts().min())
        n_splits = min(self.n_splits, smallest_class)
        if n_splits < 2:
            raise ValueError(
                f"The smaller class has {smallest_class} strain(s); cross-validation "
                "needs at least two per class."
            )
        if n_splits < self.n_splits and self._reported_splits != n_splits:
            print(
                f"[Benchmark] Smallest class has {smallest_class} strains; "
                f"using {n_splits}-fold instead of {self.n_splits}-fold."
            )
            self._reported_splits = n_splits
        return n_splits

    def _splitters(self, labels):
        """One stratified k-fold per repeat.

        ``cross_val_predict`` needs a partition - every strain in exactly one
        test fold - so repeats are run as separate splits and averaged, rather
        than handed to the cross-validator as RepeatedStratifiedKFold.
        """
        n_splits = self._n_splits_for(labels)
        return [
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state + repeat)
            for repeat in range(self.n_repeats)
        ]

    def _out_of_fold_probability(self, model, features, labels, splitters):
        """Mean out-of-fold positive-class probability across the repeats."""
        probabilities = [
            cross_val_predict(model, features, labels, cv=splitter, method="predict_proba")[:, 1]
            for splitter in splitters
        ]
        return np.mean(probabilities, axis=0)

    def evaluate(self, features, labels, models=None):
        """Score every model with out-of-fold predictions. Returns a DataFrame.

        A strain is called positive when its mean out-of-fold probability
        reaches 0.5, so the reported threshold metrics and the ROC AUC describe
        the same predictions.
        """
        features = pd.DataFrame(features)
        labels = np.asarray(labels)
        models = self.models if models is None else models
        splitters = self._splitters(labels)

        rows = []
        self.out_of_fold_probability = {}

        for name, model in models.items():
            try:
                probability = self._out_of_fold_probability(model, features, labels, splitters)
            except Exception as error:  # a single broken model must not sink the table
                print(f"[Benchmark] {name} failed: {type(error).__name__}: {error}")
                continue

            predicted = (probability >= 0.5).astype(int)
            self.out_of_fold_probability[name] = probability
            scores = score_predictions(labels, predicted, probability)
            scores["classifier"] = name
            rows.append(scores)

        if not rows:
            raise RuntimeError("Every classifier failed; nothing to report.")

        self.results = (
            pd.DataFrame(rows).set_index("classifier")[METRIC_COLUMNS].sort_values("f1", ascending=False)
        )
        return self.results

    def feature_sweep(self, features, labels, ranked_features, model_name="RandomForest", max_features=20):
        """Re-score one model as ranked features are added one at a time.

        This is the sweep the original notebook ran by hand: it shows how many
        of the top-ranked clusters are needed before the score stops moving.
        """
        features = pd.DataFrame(features)
        labels = np.asarray(labels)
        if model_name not in self.models:
            raise KeyError(f"No model named '{model_name}'. Available: {sorted(self.models)}")
        model = self.models[model_name]
        splitters = self._splitters(labels)

        ranked_features = [f for f in ranked_features if f in features.columns]
        rows = []
        for count in range(1, min(max_features, len(ranked_features)) + 1):
            subset = features[ranked_features[:count]]
            probability = self._out_of_fold_probability(model, subset, labels, splitters)
            predicted = (probability >= 0.5).astype(int)
            scores = score_predictions(labels, predicted, probability)
            scores["n_features"] = count
            scores["added_feature"] = ranked_features[count - 1]
            rows.append(scores)

        sweep = pd.DataFrame(rows).set_index("n_features")
        best = sweep["f1"].idxmax()
        print(
            f"[Benchmark] {model_name}: best F1 {sweep.loc[best, 'f1']:.3f} "
            f"with the top {best} feature(s)"
        )
        return sweep

    def stack(self, features, labels, base_models=None, meta_model=None, n_base=3):
        """Stack the best base models and score the ensemble the same way."""
        features = pd.DataFrame(features)
        labels = np.asarray(labels)

        if base_models is None:
            if self.results is None:
                raise RuntimeError("Call evaluate() first, or pass base_models explicitly.")
            base_models = list(self.results.head(n_base).index)

        missing = [name for name in base_models if name not in self.models]
        if missing:
            raise KeyError(f"Unknown base model(s): {missing}")

        if meta_model is None:
            meta_model = LogisticRegression(max_iter=2000, random_state=self.random_state)

        # The stack's own cross-validation runs inside each outer training fold, which
        # holds fewer strains than the full matrix, so it gets one fold fewer.
        inner_splits = max(2, self._n_splits_for(labels) - 1)
        stacking = StackingClassifier(
            estimators=[(name, self.models[name]) for name in base_models],
            final_estimator=meta_model,
            cv=StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=self.random_state),
            passthrough=False,
        )
        splitters = self._splitters(labels)
        probability = self._out_of_fold_probability(stacking, features, labels, splitters)
        predicted = (probability >= 0.5).astype(int)

        scores = score_predictions(labels, predicted, probability)
        label = "Stacking (" + " + ".join(base_models) + ")"
        self.out_of_fold_probability[label] = probability
        stacked_row = pd.DataFrame([scores], index=[label])[METRIC_COLUMNS]
        stacked_row.index.name = "classifier"

        if self.results is not None:
            self.results = pd.concat([self.results, stacked_row]).sort_values("f1", ascending=False)
        return stacked_row

    def fit_best(self, features, labels, model_name=None):
        """Fit one model on every strain, for the SHAP stage."""
        if model_name is None:
            if self.results is None:
                raise RuntimeError("Call evaluate() first, or pass model_name explicitly.")
            model_name = next(
                (name for name in self.results.index if name in self.models), None
            )
        if model_name not in self.models:
            raise KeyError(
                f"No model named '{model_name}'. Available: {sorted(self.models)}"
            )
        model = self.models[model_name]
        model.fit(pd.DataFrame(features), np.asarray(labels))
        print(f"[Benchmark] Fitted {model_name} on all {len(labels)} strains for explanation")
        return model_name, model

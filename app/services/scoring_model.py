"""Predictive scoring model.

Wraps a gradient boosted regression model (XGBoost when available,
falling back to scikit-learn's :class:`GradientBoostingRegressor`) inside
a stable interface (:class:`ScoringModel`) that handles:

* feature scaling via :class:`~sklearn.preprocessing.StandardScaler`
* training on the synthetic dataset shipped with the project
* persistence to disk via ``joblib``
* a confidence estimate based on bootstrap-style ensemble variance when
  available, with a deterministic feature-quality fallback otherwise
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.config import get_settings
from app.logger import get_logger
from app.schemas import LLMReasoning, ProductInput
from app.services.feature_engineering import FEATURE_NAMES, build_feature_vector
from app.services.synthetic_data import SyntheticBatch, build_training_matrix, generate_dataset

logger = get_logger(__name__)


def _build_regressor() -> Tuple[Any, str]:
    """Return ``(estimator, backend_name)`` for the current environment."""

    try:  # pragma: no cover - import guard
        from xgboost import XGBRegressor

        estimator = XGBRegressor(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=42,
            tree_method="hist",
            n_jobs=2,
        )
        return estimator, "xgboost"
    except Exception as exc:  # noqa: BLE001
        logger.info("XGBoost unavailable (%s); using sklearn GradientBoostingRegressor.", exc)
        from sklearn.ensemble import GradientBoostingRegressor

        estimator = GradientBoostingRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            random_state=42,
        )
        return estimator, "sklearn-gbr"


@dataclass
class TrainingMetrics:
    """Container for training metrics."""

    n_samples: int
    train_r2: float
    test_r2: float
    test_mae: float
    test_rmse: float
    backend: str


class ScoringModel:
    """Trainable + persistable sustainability scoring model."""

    def __init__(self, pipeline: Optional[Pipeline] = None, backend: str = "uninitialised") -> None:
        self.pipeline: Optional[Pipeline] = pipeline
        self.backend: str = backend
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self._train_target_std: float = 1.0

    @property
    def is_trained(self) -> bool:
        return self.pipeline is not None

    def train(
        self,
        batch: Optional[SyntheticBatch] = None,
        n_samples: int = 2000,
        random_state: int = 42,
    ) -> TrainingMetrics:
        """Train the model on a synthetic batch and return metrics."""

        if batch is None:
            batch = generate_dataset(n_samples=n_samples, random_state=random_state)

        X, y = build_training_matrix(batch)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=random_state
        )

        estimator, backend = _build_regressor()
        pipeline = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("regressor", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)

        metrics = TrainingMetrics(
            n_samples=len(y),
            train_r2=float(r2_score(y_train, train_pred)),
            test_r2=float(r2_score(y_test, test_pred)),
            test_mae=float(mean_absolute_error(y_test, test_pred)),
            test_rmse=float(np.sqrt(mean_squared_error(y_test, test_pred))),
            backend=backend,
        )

        self.pipeline = pipeline
        self.backend = backend
        self._train_target_std = float(np.std(y_train)) or 1.0

        logger.info(
            "Trained scoring model (backend=%s, n=%d, train_r2=%.3f, test_r2=%.3f, "
            "test_mae=%.3f, test_rmse=%.3f).",
            backend,
            metrics.n_samples,
            metrics.train_r2,
            metrics.test_r2,
            metrics.test_mae,
            metrics.test_rmse,
        )
        return metrics

    def predict(self, product: ProductInput, llm: Optional[LLMReasoning] = None) -> float:
        """Return a raw model score in [0, 100] for a single product."""

        if not self.is_trained or self.pipeline is None:
            raise RuntimeError("ScoringModel must be trained before predict().")

        features = build_feature_vector(product, llm).values.reshape(1, -1)
        prediction = float(self.pipeline.predict(features)[0])
        return float(np.clip(prediction, 0.0, 100.0))

    def predict_with_confidence(
        self,
        product: ProductInput,
        llm: Optional[LLMReasoning] = None,
    ) -> Tuple[float, float]:
        """Return ``(score, confidence)`` where confidence is in [0, 1]."""

        if not self.is_trained or self.pipeline is None:
            raise RuntimeError("ScoringModel must be trained before predict().")

        features = build_feature_vector(product, llm).values.reshape(1, -1)
        scaled = self.pipeline.named_steps["scaler"].transform(features)
        regressor = self.pipeline.named_steps["regressor"]

        prediction = float(np.clip(regressor.predict(scaled)[0], 0.0, 100.0))
        confidence = self._estimate_confidence(regressor, scaled)
        return prediction, confidence

    def _estimate_confidence(self, regressor: Any, scaled_features: np.ndarray) -> float:
        """Estimate prediction confidence in [0, 1].

        Strategy:

        1. If the underlying regressor exposes per-tree predictions
           (``staged_predict`` or ``estimators_``), compute the standard
           deviation across the ensemble and convert it to a confidence
           score via :math:`\\exp(-\\sigma / \\sigma_{train})`.
        2. Otherwise, fall back to a deterministic confidence proxy
           that rewards informative inputs (large absolute scaled
           features) and penalises pure-zero feature vectors.
        """

        try:
            if hasattr(regressor, "staged_predict"):
                preds = list(regressor.staged_predict(scaled_features))
                if len(preds) > 5:
                    tail = np.asarray(preds[-min(20, len(preds)):]).ravel()
                    sigma = float(np.std(tail))
                    confidence = float(np.exp(-sigma / max(self._train_target_std, 1.0)))
                    return float(np.clip(confidence, 0.05, 1.0))
        except Exception as exc:  # noqa: BLE001
            logger.debug("Ensemble-variance confidence unavailable: %s", exc)

        magnitude = float(np.mean(np.abs(scaled_features)))
        confidence = float(np.tanh(magnitude + 0.3))
        return float(np.clip(confidence, 0.1, 0.99))

    def save(self, path: Path) -> Path:
        """Persist the model pipeline to disk."""

        if not self.is_trained:
            raise RuntimeError("Cannot save an untrained model.")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": self.pipeline,
                "backend": self.backend,
                "feature_names": list(self.feature_names),
                "train_target_std": self._train_target_std,
            },
            path,
        )
        logger.info("Saved scoring model to %s", path)
        return path

    @classmethod
    def load(cls, path: Path) -> "ScoringModel":
        """Load a previously saved model from disk."""

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"No model file at {path}")
        payload = joblib.load(path)
        model = cls(pipeline=payload["pipeline"], backend=payload.get("backend", "unknown"))
        model._train_target_std = float(payload.get("train_target_std", 1.0))
        logger.info("Loaded scoring model from %s", path)
        return model


_default_model: Optional[ScoringModel] = None


def get_scoring_model(auto_train: bool = True) -> ScoringModel:
    """Return a process-wide :class:`ScoringModel` singleton.

    If a serialised model exists on disk it is loaded. Otherwise a fresh
    one is trained on the synthetic dataset and persisted. Set
    ``auto_train`` to ``False`` to disable the implicit training step
    (useful for testing).
    """

    global _default_model
    if _default_model is not None:
        return _default_model

    settings = get_settings()
    if settings.model_path.exists():
        try:
            _default_model = ScoringModel.load(settings.model_path)
            return _default_model
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load model at %s (%s); retraining.", settings.model_path, exc)

    if not auto_train:
        raise RuntimeError(
            "No persisted scoring model and auto_train=False. Train the model first."
        )

    model = ScoringModel()
    model.train()
    model.save(settings.model_path)
    _default_model = model
    return _default_model


def reset_default_model() -> None:
    """Reset the cached singleton (useful after retraining)."""

    global _default_model
    _default_model = None


__all__ = [
    "ScoringModel",
    "TrainingMetrics",
    "get_scoring_model",
    "reset_default_model",
]

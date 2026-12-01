"""Model loading and inference. Contains no UI code.

The saved scikit-learn Pipeline handles all preprocessing (imputation, scaling,
one-hot encoding). This module only builds the input DataFrame with the exact
feature names the pipeline expects and reads metadata (valid categories, class
labels) from the fitted model itself.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .utils import REFERENCE_YEAR

MODEL_FILENAME = "automatch_car_model.pkl"

# Feature schema used during training.
FEATURE_COLUMNS = ["brand", "year", "km_numeric", "fuel", "transmission", "price_numeric", "car_age"]
CATEGORICAL_COLUMNS = ["brand", "fuel", "transmission"]


class ModelNotFoundError(FileNotFoundError):
    """Raised when the model file cannot be located."""

    def __init__(self, searched: list[Path]):
        self.searched = searched
        super().__init__("Model file not found.")


class ModelLoadError(RuntimeError):
    """Raised when the file exists but is not a usable pipeline."""


class PredictionError(RuntimeError):
    """Raised when inference fails."""


@dataclass
class Prediction:
    label: str
    top_scores: list[tuple[str, float]] = field(default_factory=list)  # empty if unsupported


def candidate_model_paths() -> list[Path]:
    """Possible model locations, independent of the current working directory."""
    project_root = Path(__file__).resolve().parent.parent
    candidates: list[Path] = []
    env_path = os.environ.get("AUTOMATCH_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path).expanduser())
    candidates.append(project_root / "models" / MODEL_FILENAME)
    candidates.append(Path.cwd() / "models" / MODEL_FILENAME)
    unique: list[Path] = []
    for path in candidates:
        if path not in unique:
            unique.append(path)
    return unique


def find_model_path() -> Path:
    paths = candidate_model_paths()
    for path in paths:
        if path.is_file():
            return path
    raise ModelNotFoundError(paths)


def _find_preprocessor(pipeline: Pipeline) -> ColumnTransformer | None:
    for _, step in getattr(pipeline, "steps", []):
        if isinstance(step, ColumnTransformer):
            return step
    return None


def _find_encoder(transformer: object) -> OneHotEncoder | None:
    if isinstance(transformer, OneHotEncoder):
        return transformer
    if isinstance(transformer, Pipeline):
        for _, step in reversed(transformer.steps):
            if isinstance(step, OneHotEncoder):
                return step
    return None


def extract_categories(pipeline: Pipeline) -> dict[str, list[str]]:
    """Read the categories learned by the fitted OneHotEncoder, per column."""
    preprocessor = _find_preprocessor(pipeline)
    if preprocessor is None or not hasattr(preprocessor, "transformers_"):
        return {}
    categories: dict[str, list[str]] = {}
    for _, transformer, columns in preprocessor.transformers_:
        encoder = _find_encoder(transformer)
        if encoder is None:
            continue
        cols = [columns] if isinstance(columns, str) else list(columns)
        if cols and all(isinstance(c, (int, np.integer)) for c in cols):
            names = getattr(preprocessor, "feature_names_in_", None)
            if names is None:
                continue
            cols = [names[c] for c in cols]
        for col, values in zip(cols, encoder.categories_):
            categories[str(col)] = sorted(str(v) for v in values if pd.notna(v))
    return categories


class AutoMatchPredictor:
    """Thin wrapper around the existing trained pipeline."""

    def __init__(self, pipeline: Pipeline, path: Path):
        self.pipeline = pipeline
        self.path = path
        self.categories = extract_categories(pipeline)
        self.expected_columns = self._expected_columns()
        self.supports_scores = hasattr(pipeline, "predict_proba") and hasattr(pipeline, "classes_")

    @classmethod
    def load(cls) -> "AutoMatchPredictor":
        path = find_model_path()
        try:
            pipeline = joblib.load(path)
        except Exception as exc:  # unpickling can fail for many reasons (e.g. sklearn version)
            raise ModelLoadError(
                "The model file exists but could not be loaded. "
                "Make sure the installed scikit-learn version matches the one used for training."
            ) from exc
        if not hasattr(pipeline, "predict"):
            raise ModelLoadError("The loaded object is not a scikit-learn model or pipeline.")
        return cls(pipeline, path)

    def _expected_columns(self) -> list[str]:
        names = getattr(self.pipeline, "feature_names_in_", None)
        if names is None:
            preprocessor = _find_preprocessor(self.pipeline)
            names = getattr(preprocessor, "feature_names_in_", None)
        expected = [str(n) for n in names] if names is not None else list(FEATURE_COLUMNS)
        missing = [c for c in expected if c not in FEATURE_COLUMNS]
        if missing:
            raise ModelLoadError(f"The model expects unknown feature(s): {', '.join(missing)}.")
        return expected

    def options(self, column: str) -> list[str]:
        """Valid values for a categorical column, as learned by the model."""
        return self.categories.get(column, [])

    def build_input(self, brand: str, year: int, km: int, fuel: str,
                    transmission: str, price: int) -> pd.DataFrame:
        row = {
            "brand": brand,
            "year": year,
            # Zero mileage was treated as missing during training; the pipeline imputes NaN.
            "km_numeric": np.nan if km == 0 else float(km),
            "fuel": fuel,
            "transmission": transmission,
            "price_numeric": float(price),
            "car_age": REFERENCE_YEAR - year,
        }
        return pd.DataFrame([row])[self.expected_columns]

    def predict(self, brand: str, year: int, km: int, fuel: str,
                transmission: str, price: int, top_k: int = 3) -> Prediction:
        try:
            frame = self.build_input(brand, year, km, fuel, transmission, price)
            label = str(self.pipeline.predict(frame)[0])
            top_scores: list[tuple[str, float]] = []
            if self.supports_scores:
                probabilities = self.pipeline.predict_proba(frame)[0]
                classes = self.pipeline.classes_
                order = np.argsort(probabilities)[::-1][:top_k]
                top_scores = [(str(classes[i]), float(probabilities[i])) for i in order]
            return Prediction(label=label, top_scores=top_scores)
        except Exception as exc:
            raise PredictionError("The model could not produce a prediction for these inputs.") from exc

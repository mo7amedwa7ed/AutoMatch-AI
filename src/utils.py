"""Shared constants, validation helpers and formatting utilities."""
from __future__ import annotations

import html

# The model was trained with car_age = 2026 - year. Keep identical at inference.
REFERENCE_YEAR = 2026

# Input limits mirror the preprocessing decisions used for training.
YEAR_MIN, YEAR_MAX = 1980, REFERENCE_YEAR
KM_MIN, KM_MAX = 0, 1_000_000          # > 1,000,000 KM was removed as unrealistic
PRICE_MIN, PRICE_MAX = 10_000, 30_000_000  # > 30,000,000 EGP was removed as unrealistic

# Real evaluation results of the tuned Random Forest (provided with the project).
TEST_METRICS = {"Accuracy": 71.34, "Macro F1": 66.12, "Weighted F1": 69.81}
VALIDATION_METRICS = {"Accuracy": 70.91, "Macro F1": 65.51, "Weighted F1": 69.25}

BEST_PARAMS = {
    "n_estimators": 300,
    "min_samples_split": 10,
    "min_samples_leaf": 2,
    "max_features": 0.5,
    "max_depth": "None",
    "class_weight": "None",
}


def esc(value: object) -> str:
    """HTML-escape any value before injecting it into custom markup."""
    return html.escape(str(value), quote=True)


def validate_inputs(year: int, km: int, price: int) -> list[str]:
    """Return a list of human-readable problems (empty when inputs are valid)."""
    problems: list[str] = []
    if not YEAR_MIN <= year <= YEAR_MAX:
        problems.append(f"Year must be between {YEAR_MIN} and {YEAR_MAX}.")
    if not KM_MIN <= km <= KM_MAX:
        problems.append(f"Mileage must be between {KM_MIN:,} and {KM_MAX:,} KM.")
    if not PRICE_MIN <= price <= PRICE_MAX:
        problems.append(f"Price must be between {PRICE_MIN:,} and {PRICE_MAX:,} EGP.")
    return problems


def format_km(km: int) -> str:
    return f"{km:,} KM"


def format_price(price: int) -> str:
    return f"{price:,} EGP"

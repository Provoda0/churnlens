"""Feature engineering that runs identically during training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .config import CATEGORICAL_FEATURES, RAW_MODEL_COLUMNS

ADDON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
SUPPORT_COLUMNS = ["OnlineSecurity", "TechSupport"]

ENGINEERED_NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_paid_per_month",
    "current_vs_avg_monthly",
    "is_new_customer",
    "is_month_to_month",
    "has_fiber_optic",
    "is_electronic_check",
    "has_autopay",
    "addon_count",
    "support_addon_count",
]

ENGINEERED_FEATURE_NOTES = {
    "avg_paid_per_month": "TotalCharges / max(tenure, 1); equals MonthlyCharges when tenure is 0.",
    "current_vs_avg_monthly": "MonthlyCharges minus avg_paid_per_month; positive when the current bill is above the historical average.",
    "is_new_customer": "1 when tenure is 6 months or less, else 0.",
    "is_month_to_month": "1 for a month-to-month contract, else 0.",
    "has_fiber_optic": "1 when InternetService is Fiber optic, else 0.",
    "is_electronic_check": "1 when PaymentMethod is Electronic check, else 0.",
    "has_autopay": "1 for bank-transfer or credit-card automatic payment, else 0.",
    "addon_count": "Number of Yes values across the six internet add-ons.",
    "support_addon_count": "Number of Yes values across OnlineSecurity and TechSupport.",
}


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain-informed numeric signals while keeping the raw categorical columns.

    The transformer accepts the raw, dataset-shaped customer frame and returns a
    DataFrame with engineered numeric columns plus the untouched categorical columns.
    """

    def fit(self, frame: pd.DataFrame, y: object = None) -> "ChurnFeatureEngineer":
        missing = [column for column in RAW_MODEL_COLUMNS if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing raw columns: {missing}")
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        data = pd.DataFrame(frame).copy()
        missing = [column for column in RAW_MODEL_COLUMNS if column not in data.columns]
        if missing:
            raise ValueError(f"Missing raw columns: {missing}")

        tenure = data["tenure"].astype(float)
        monthly = data["MonthlyCharges"].astype(float)
        total = data["TotalCharges"].astype(float)
        safe_tenure = np.maximum(tenure.to_numpy(), 1.0)

        output = pd.DataFrame(index=data.index)
        output["tenure"] = tenure
        output["MonthlyCharges"] = monthly
        output["TotalCharges"] = total
        output["avg_paid_per_month"] = np.where(
            tenure.to_numpy() > 0,
            total.to_numpy() / safe_tenure,
            monthly.to_numpy(),
        )
        output["current_vs_avg_monthly"] = output["MonthlyCharges"] - output["avg_paid_per_month"]
        output["is_new_customer"] = (tenure <= 6).astype(float)
        output["is_month_to_month"] = (data["Contract"] == "Month-to-month").astype(float)
        output["has_fiber_optic"] = (data["InternetService"] == "Fiber optic").astype(float)
        output["is_electronic_check"] = (data["PaymentMethod"] == "Electronic check").astype(float)
        output["has_autopay"] = (
            data["PaymentMethod"].isin(["Bank transfer (automatic)", "Credit card (automatic)"])
        ).astype(float)
        output["addon_count"] = (data[ADDON_COLUMNS] == "Yes").sum(axis=1).astype(float)
        output["support_addon_count"] = (data[SUPPORT_COLUMNS] == "Yes").sum(axis=1).astype(float)

        for column in CATEGORICAL_FEATURES:
            output[column] = data[column].astype(str)
        return output

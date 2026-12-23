"""Inference, risk tiers, Integrated Gradients explanations and batch scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from .config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    MODEL_VERSION,
    RAW_TO_FEATURE,
    REFERENCE_PROFILE,
)
from .features import (
    customer_to_raw,
    customers_to_frame,
    feature_label,
    format_feature_value,
)
from .model import ChurnMLP
from .preprocessing import ENGINEERED_NUMERIC_FEATURES
from .recommendations import build_actions
from .schemas import BatchRow, BatchSummary, CustomerFeatures, Driver, PredictionResponse

NEUTRAL_IMPACT_PP = 0.05
EXPLANATION_STEPS = 64
BATCH_EXPLANATION_STEPS = 24
ADDON_FEATURES = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]

# Transformed numeric feature -> explanation group shown to the user.
NUMERIC_GROUP_MAP = {
    "tenure": "tenure",
    "MonthlyCharges": "monthly_charges",
    "TotalCharges": "total_charges",
    "avg_paid_per_month": "billing_history",
    "current_vs_avg_monthly": "price_vs_history",
    "is_new_customer": "tenure",
    "is_month_to_month": "contract",
    "has_fiber_optic": "internet_service",
    "is_electronic_check": "payment_method",
    "has_autopay": "payment_method",
    "addon_count": "addon_bundle",
    "support_addon_count": "addon_bundle",
}


class ModelArtifactsMissing(RuntimeError):
    """Raised when the deployment artifacts have not been trained yet."""


def _reference_customer() -> CustomerFeatures:
    """The stable reference profile expressed as an API customer."""

    profile = REFERENCE_PROFILE
    return CustomerFeatures(
        partner=profile["Partner"] == "Yes",
        dependents=profile["Dependents"] == "Yes",
        tenure=int(profile["tenure"]),
        phone_service=profile["PhoneService"] == "Yes",
        multiple_lines=profile["MultipleLines"] == "Yes",
        internet_service=profile["InternetService"],
        online_security=profile["OnlineSecurity"] == "Yes",
        online_backup=profile["OnlineBackup"] == "Yes",
        device_protection=profile["DeviceProtection"] == "Yes",
        tech_support=profile["TechSupport"] == "Yes",
        streaming_tv=profile["StreamingTV"] == "Yes",
        streaming_movies=profile["StreamingMovies"] == "Yes",
        contract=profile["Contract"],
        paperless_billing=profile["PaperlessBilling"] == "Yes",
        payment_method=profile["PaymentMethod"],
        monthly_charges=float(profile["MonthlyCharges"]),
        total_charges=float(profile["TotalCharges"]),
    )


class ChurnPredictor:
    """Loads exported artifacts and serves predictions without any training code."""

    def __init__(self, artifacts_dir: Path | str = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        card_path = self.artifacts_dir / "model_card.json"
        preprocessor_path = self.artifacts_dir / "preprocessor.joblib"
        weights_path = self.artifacts_dir / "churn_mlp.pt"
        missing = [
            path.name
            for path in (card_path, preprocessor_path, weights_path)
            if not path.exists()
        ]
        if missing:
            raise ModelArtifactsMissing(
                f"Missing model artifacts in {self.artifacts_dir}: {', '.join(missing)}. "
                "Run `python scripts/train.py` first."
            )

        self.card: dict[str, Any] = json.loads(card_path.read_text(encoding="utf-8"))
        self.preprocessor = joblib.load(preprocessor_path)

        architecture = self.card["architecture"]
        self.model = ChurnMLP(
            input_dim=int(architecture["input_dim"]),
            hidden_dims=tuple(int(width) for width in architecture["hidden_dims"]),
            dropout=tuple(float(rate) for rate in architecture["dropout"]),
        )
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()

        self.threshold = float(self.card["threshold"])
        self.risk_tiers = self.card["risk_tiers"]
        self.feature_order = {feature: index for index, feature in enumerate(FEATURE_LABELS)}
        self.groups = self._build_explanation_groups()

        reference_frame = customers_to_frame([_reference_customer()])
        self.reference_matrix = self._matrix(reference_frame)
        self.reference_tensor = torch.from_numpy(self.reference_matrix)
        self.reference_probability = float(
            self._predict_matrix(self.reference_matrix)[0]
        )

    # ------------------------------------------------------------------ plumbing
    def _matrix(self, frame: pd.DataFrame) -> np.ndarray:
        matrix = np.asarray(self.preprocessor.transform(frame), dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return matrix

    def _predict_matrix(self, matrix: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        if len(matrix) == 0:
            return np.empty(0, dtype=np.float64)
        outputs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(matrix), batch_size):
                batch = torch.from_numpy(matrix[start : start + batch_size])
                outputs.append(torch.sigmoid(self.model(batch)).cpu().numpy())
        return np.concatenate(outputs).astype(np.float64)

    def _build_explanation_groups(self) -> dict[str, list[int]]:
        """Map transformed columns back to user-facing feature groups."""

        columns = self.preprocessor.named_steps["columns"]
        encoder = columns.named_transformers_["categorical"].named_steps["onehot"]
        categorical_names = list(encoder.get_feature_names_out(CATEGORICAL_FEATURES))
        transformed_names = list(ENGINEERED_NUMERIC_FEATURES) + categorical_names
        if len(transformed_names) != int(self.card["architecture"]["input_dim"]):
            raise RuntimeError("Preprocessor output does not match the exported model input size")

        raw_to_feature = {raw: feature for feature, raw in RAW_TO_FEATURE.items()}
        groups: dict[str, list[int]] = {}
        numeric_count = len(ENGINEERED_NUMERIC_FEATURES)
        for index, name in enumerate(transformed_names):
            if index < numeric_count:
                key = NUMERIC_GROUP_MAP[name]
            else:
                raw_column = name.split("_", 1)[0]
                key = raw_to_feature[raw_column]
            groups.setdefault(key, []).append(index)
        return groups

    def _integrated_gradients(self, inputs: np.ndarray, steps: int) -> np.ndarray:
        """Integrated Gradients from the reference profile to each input row.

        The path is traced in the transformed feature space, so correlated raw
        features and engineered ratios stay consistent. Summing attributions
        reconstructs ``probability - reference_probability``.
        """

        if len(inputs) == 0:
            return np.zeros_like(inputs, dtype=np.float64)
        x = torch.from_numpy(np.asarray(inputs, dtype=np.float32))
        baseline = self.reference_tensor.expand_as(x)
        difference = x - baseline
        grad_sum = torch.zeros_like(x)
        for step in range(steps):
            alpha = (step + 0.5) / steps
            interpolated = (baseline + alpha * difference).detach().requires_grad_(True)
            probabilities = torch.sigmoid(self.model(interpolated))
            (gradient,) = torch.autograd.grad(probabilities.sum(), interpolated)
            grad_sum.add_(gradient.detach())
        average_grad = grad_sum / steps
        return (difference * average_grad).cpu().numpy().astype(np.float64)

    # ------------------------------------------------------------------ scoring
    def risk_tier(self, probability: float) -> str:
        if probability < float(self.risk_tiers["low"]["max"]):
            return "low"
        if probability < float(self.risk_tiers["watch"]["max"]):
            return "watch"
        return "high"

    def predict_proba(self, customers: list[CustomerFeatures]) -> np.ndarray:
        return self._predict_matrix(self._matrix(customers_to_frame(customers)))

    # -------------------------------------------------------------- explanations
    @staticmethod
    def _display_values(customer: CustomerFeatures) -> dict[str, str]:
        raw = customer_to_raw(customer)
        values = {
            feature: format_feature_value(feature, raw[column])
            for feature, column in RAW_TO_FEATURE.items()
        }
        tenure = float(customer.tenure)
        monthly = float(customer.monthly_charges)
        total = float(customer.total_charges)
        average_paid = total / tenure if tenure > 0 else monthly
        gap = monthly - average_paid
        values["billing_history"] = f"Avg ${average_paid:,.2f}/mo paid"
        if gap >= 0:
            values["price_vs_history"] = f"+${gap:,.2f}/mo vs. avg paid"
        else:
            values["price_vs_history"] = f"-${abs(gap):,.2f}/mo vs. avg paid"
        active_addons = sum(bool(getattr(customer, feature)) for feature in ADDON_FEATURES)
        values["addon_bundle"] = f"{active_addons} of 6 add-ons active"
        return values

    @staticmethod
    def _driver(feature: str, feature_value: str, impact: float) -> Driver:
        rounded = round(float(impact), 1)
        if abs(impact) < NEUTRAL_IMPACT_PP:
            direction, rounded = "neutral", 0.0
        elif impact > 0:
            direction = "increases"
        else:
            direction = "reduces"
        return Driver(
            feature=feature,
            label=FEATURE_LABELS.get(feature, feature_label(feature)),
            value=feature_value,
            impact_pp=rounded,
            direction=direction,  # type: ignore[arg-type]
        )

    def explain(self, customer: CustomerFeatures, probability: float | None = None) -> list[Driver]:
        """Group Integrated Gradients attributions into readable risk drivers."""

        matrix = self._matrix(customers_to_frame([customer]))
        attributions = self._integrated_gradients(matrix, steps=EXPLANATION_STEPS)[0]
        display = self._display_values(customer)
        drivers: list[Driver] = []
        for feature, indices in self.groups.items():
            group_impact = float(attributions[indices].sum() * 100.0)
            drivers.append(self._driver(feature, display.get(feature, ""), group_impact))
        drivers.sort(key=lambda driver: (-abs(driver.impact_pp), self.feature_order[driver.feature]))
        return drivers

    # ------------------------------------------------------------------ single
    def predict(self, customer: CustomerFeatures) -> PredictionResponse:
        probability = float(self.predict_proba([customer])[0])
        tier = self.risk_tier(probability)
        drivers = self.explain(customer, probability)
        actions = build_actions(customer, tier, drivers)
        return PredictionResponse(
            probability=round(probability, 4),
            percent=round(probability * 100, 1),
            risk_tier=tier,  # type: ignore[arg-type]
            risk_label=str(self.risk_tiers[tier]["label"]),
            threshold=self.threshold,
            predicted_churn=probability >= self.threshold,
            summary=self._summary_text(probability, tier, drivers),
            drivers=drivers,
            actions=actions,
            model_version=str(self.card.get("version", MODEL_VERSION)),
        )

    @staticmethod
    def _summary_text(probability: float, tier: str, drivers: list[Driver]) -> str:
        percent = probability * 100
        positive = [driver for driver in drivers if driver.impact_pp > 0.2]
        protective = [driver for driver in drivers if driver.impact_pp < -0.2]
        if tier == "high":
            labels = [driver.label for driver in positive[:2]]
            if len(labels) == 2:
                drivers_text = f"The largest risk drivers are {labels[0]} and {labels[1]}."
            elif labels:
                drivers_text = f"The largest risk driver is {labels[0]}."
            else:
                drivers_text = "No single factor dominates, so review the full profile."
            return f"High churn risk: {percent:.0f}% probability. {drivers_text}"
        if tier == "watch":
            if positive:
                return (
                    f"Elevated churn risk: {percent:.0f}% probability. The strongest "
                    f"signal to address is {positive[0].label}."
                )
            return (
                f"Elevated churn risk: {percent:.0f}% probability. No single driver "
                "stands out, so review the full profile."
            )
        if protective:
            return (
                f"Low churn risk: {percent:.0f}% probability. The strongest protective "
                f"factor is {protective[0].label}."
            )
        return (
            f"Low churn risk: {percent:.0f}% probability. No single factor dominates "
            "the score."
        )

    # ------------------------------------------------------------------- batch
    def top_drivers_for_batch(
        self,
        customers: list[CustomerFeatures],
        probabilities: np.ndarray,
    ) -> list[str | None]:
        """Top positive Integrated Gradients group for every row in a batch."""

        if not customers:
            return []
        matrix = self._matrix(customers_to_frame(customers))
        attributions = self._integrated_gradients(matrix, steps=BATCH_EXPLANATION_STEPS)
        group_names = list(self.groups)
        grouped = np.column_stack(
            [attributions[:, self.groups[name]].sum(axis=1) * 100.0 for name in group_names]
        )
        best_indices = np.argmax(grouped, axis=1)
        top: list[str | None] = []
        for row_index, best_index in enumerate(best_indices):
            impact = float(grouped[row_index, best_index])
            if impact <= 0.2:
                top.append(None)
            else:
                top.append(f"{FEATURE_LABELS[group_names[int(best_index)]]} (+{impact:.1f} pp)")
        return top

    def score_batch(
        self,
        customers: list[CustomerFeatures],
    ) -> tuple[BatchSummary, list[BatchRow]]:
        probabilities = self.predict_proba(customers)
        top_drivers = self.top_drivers_for_batch(customers, probabilities)
        rows: list[BatchRow] = []
        counts = {"low": 0, "watch": 0, "high": 0}
        for index, probability in enumerate(probabilities):
            tier = self.risk_tier(float(probability))
            counts[tier] += 1
            rows.append(
                BatchRow(
                    row=index + 2,  # CSV row number, with the header on row 1
                    probability=round(float(probability), 4),
                    percent=round(float(probability) * 100, 1),
                    risk_tier=tier,  # type: ignore[arg-type]
                    risk_label=str(self.risk_tiers[tier]["label"]),
                    top_driver=top_drivers[index],
                )
            )
        total = len(customers)
        summary = BatchSummary(
            total=total,
            low=counts["low"],
            watch=counts["watch"],
            high=counts["high"],
            average_probability=round(float(probabilities.mean()), 4) if total else 0.0,
            high_risk_share=round(counts["high"] / total, 4) if total else 0.0,
        )
        return summary, rows

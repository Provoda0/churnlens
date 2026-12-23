"""Artifact loading, preprocessing and explanation invariants."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from churnlens.config import RAW_MODEL_COLUMNS, REFERENCE_PROFILE
from churnlens.features import customers_to_frame
from churnlens.inference import ChurnPredictor, _reference_customer
from churnlens.model import ChurnMLP
from churnlens.preprocessing import ChurnFeatureEngineer

from conftest import FIBER_CUSTOMER, HIGH_RISK_CUSTOMER, LOYAL_CUSTOMER, make_customer


@pytest.fixture(scope="module")
def predictor() -> ChurnPredictor:
    return ChurnPredictor()


def test_exported_architecture_matches_model(predictor: ChurnPredictor) -> None:
    architecture = predictor.card["architecture"]
    model = ChurnMLP(
        input_dim=architecture["input_dim"],
        hidden_dims=tuple(architecture["hidden_dims"]),
        dropout=tuple(architecture["dropout"]),
    )
    assert model.parameter_count() == architecture["parameters"] == 15361
    assert architecture["input_dim"] == predictor.reference_matrix.shape[1] == 51
    assert architecture["hidden_dims"] == [128, 64]


def test_training_metadata_is_complete(predictor: ChurnPredictor) -> None:
    card = predictor.card
    assert card["dataset"]["rows_used"] == 7043
    assert card["split"] == {
        "train": 4929,
        "validation": 1057,
        "test": 1057,
        "strategy": "Stratified 70 / 15 / 15 random split",
        "random_seed": 42,
    }
    assert card["training"]["epochs_run"] <= card["training"]["max_epochs"]
    assert card["training"]["early_stopping_patience"] == 25
    assert 0.05 <= card["threshold"] <= 0.95
    assert len(card["explanations"]["reference_profile"]) == 17
    assert "Integrated Gradients" in card["explanations"]["method"]


def test_test_metrics_are_consistent(predictor: ChurnPredictor) -> None:
    metrics = predictor.card["metrics"]["mlp"]
    matrix = metrics["confusion_matrix"]
    assert sum(matrix.values()) == 1057
    assert metrics["accuracy"] == pytest.approx(
        (matrix["true_negative"] + matrix["true_positive"]) / 1057, abs=1e-3
    )
    assert metrics["roc_auc"] >= 0.84
    assert metrics["pr_auc"] >= 0.63
    assert metrics["recall"] >= 0.65
    baseline = predictor.card["metrics"]["baseline_logistic_regression"]
    assert baseline["roc_auc"] >= 0.84
    # The baseline is documented, not hidden: parity on ROC-AUC is reported honestly.
    assert "class_weight" in baseline["note"]


def test_reference_profile_reproduces_card_probability(predictor: ChurnPredictor) -> None:
    reference = _reference_customer()
    probability = float(predictor.predict_proba([reference])[0])
    assert probability == pytest.approx(predictor.reference_probability, abs=1e-6)
    assert probability == pytest.approx(
        predictor.card["explanations"]["reference_probability"], abs=1e-4
    )


def test_reference_profile_is_a_valid_model_row() -> None:
    assert set(REFERENCE_PROFILE) == set(RAW_MODEL_COLUMNS)


def test_risk_tier_boundaries(predictor: ChurnPredictor) -> None:
    assert predictor.risk_tier(0.0) == "low"
    assert predictor.risk_tier(0.3499) == "low"
    assert predictor.risk_tier(0.35) == "watch"
    assert predictor.risk_tier(0.5999) == "watch"
    assert predictor.risk_tier(0.60) == "high"
    assert predictor.risk_tier(1.0) == "high"


def test_predictions_stay_in_probability_range(predictor: ChurnPredictor) -> None:
    customers = [make_customer(**FIBER_CUSTOMER), make_customer(**LOYAL_CUSTOMER), make_customer(**HIGH_RISK_CUSTOMER)]
    probabilities = predictor.predict_proba(customers)
    assert probabilities.shape == (3,)
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    # The high-risk profile must score above the watch profile, which scores above the loyal one.
    assert probabilities[2] > probabilities[0] > probabilities[1]


def test_explanations_reconstruct_probability_and_are_grouped(predictor: ChurnPredictor) -> None:
    customer = make_customer(**HIGH_RISK_CUSTOMER)
    result = predictor.predict(customer)
    drivers = result.drivers
    assert len(drivers) == 20
    reconstructed = predictor.reference_probability + sum(driver.impact_pp for driver in drivers) / 100
    assert reconstructed == pytest.approx(result.probability, abs=0.02)
    assert sum(driver.direction == "increases" for driver in drivers) > 0
    # Sensitive raw columns are not features and must not appear in explanations.
    features = {driver.feature for driver in drivers}
    assert "gender" not in features
    assert "senior_citizen" not in features
    assert {"internet_service", "contract", "tenure", "addon_bundle"} <= features


def test_feature_engineer_is_deterministic_and_preserves_index() -> None:
    frame = customers_to_frame([make_customer(**FIBER_CUSTOMER), make_customer(**HIGH_RISK_CUSTOMER)])
    frame.index = [7, 11]
    engineer = ChurnFeatureEngineer().fit(frame)
    transformed = engineer.transform(frame)
    assert list(transformed.index) == [7, 11]
    assert transformed.loc[7, "addon_count"] == 1.0
    # tenure=8, average paid=79.99, so the current bill is exactly at the historical average.
    assert transformed.loc[7, "current_vs_avg_monthly"] == pytest.approx(0.0, abs=0.02)
    assert transformed.loc[11, "is_new_customer"] == 1.0
    assert transformed.loc[11, "is_month_to_month"] == 1.0
    assert transformed.loc[11, "has_fiber_optic"] == 1.0
    assert transformed.loc[11, "has_autopay"] == 0.0
    assert transformed.loc[11, "is_electronic_check"] == 1.0


def test_model_forward_shapes() -> None:
    model = ChurnMLP(input_dim=5, hidden_dims=(8, 4), dropout=(0.1, 0.1))
    model.eval()
    logits = model(torch.zeros(3, 5))
    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()

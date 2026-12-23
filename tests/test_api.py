"""API contract, model behavior and batch endpoint tests."""

from __future__ import annotations

import csv
import io

import pytest
from fastapi.testclient import TestClient

from churnlens.api import MAX_BATCH_ROWS, app
from churnlens.config import SAMPLE_BATCH_PATH

from conftest import FIBER_CUSTOMER, HIGH_RISK_CUSTOMER, LOYAL_CUSTOMER


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _post_predict(client: TestClient, payload: dict) -> dict:
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 200, response.text
    return response.json()


def test_health_reports_loaded_model(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True, "model_version": "1.0.0"}


def test_dashboard_and_static_assets_are_served(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "ChurnLens" in index.text
    assert client.get("/styles.css").status_code == 200
    assert client.get("/app.js").status_code == 200
    assert client.get("/assets/favicon.svg").status_code == 200


def test_model_info_exposes_metrics_baseline_and_explanations(client: TestClient) -> None:
    response = client.get("/api/model-info")
    assert response.status_code == 200
    card = response.json()
    assert card["framework"].startswith("PyTorch")
    assert card["dataset"]["rows_used"] == 7043
    assert card["dataset"]["features_used"] == 17
    assert "gender" in " ".join(card["dataset"]["excluded_columns"])
    assert card["metrics"]["mlp"]["roc_auc"] >= 0.84
    assert "baseline_logistic_regression" in card["metrics"]
    assert "Integrated Gradients" in card["explanations"]["method"]
    assert len(card["global_drivers"]) == 17
    assert len(card["explanations"]["reference_profile"]) == 17


def test_high_risk_customer_is_flagged_with_drivers_and_actions(client: TestClient) -> None:
    result = _post_predict(client, HIGH_RISK_CUSTOMER)
    assert result["risk_tier"] == "high"
    assert result["risk_label"] == "High risk"
    assert result["predicted_churn"] is True
    assert 70 <= result["percent"] <= 95
    assert "High churn risk" in result["summary"]
    assert len(result["drivers"]) == 20
    assert len(result["actions"]) == 3
    # Drivers are sorted by absolute contribution and use the user-facing labels.
    impacts = [abs(driver["impact_pp"]) for driver in result["drivers"]]
    assert impacts == sorted(impacts, reverse=True)
    assert {"feature", "label", "value", "impact_pp", "direction"} == set(result["drivers"][0])
    top_two = {driver["feature"] for driver in result["drivers"][:2]}
    assert top_two <= {"internet_service", "contract", "tenure"}
    titles = [action["title"] for action in result["actions"]]
    assert "Offer a term-plan incentive" in titles
    assert "Run a proactive service review" in titles


def test_loyal_customer_is_low_risk(client: TestClient) -> None:
    result = _post_predict(client, LOYAL_CUSTOMER)
    assert result["risk_tier"] == "low"
    assert result["predicted_churn"] is False
    assert result["percent"] < 5
    assert "Low churn risk" in result["summary"]
    assert result["actions"][0]["title"] == "Reinforce what is working"
    assert any(driver["impact_pp"] < 0 for driver in result["drivers"])


def test_watch_tier_customer(client: TestClient) -> None:
    result = _post_predict(client, FIBER_CUSTOMER)
    assert result["risk_tier"] == "watch"
    assert result["risk_label"] == "Watch"
    assert 35 <= result["percent"] < 60
    assert "Elevated churn risk" in result["summary"]


def test_integrated_gradients_reconstruct_the_score(client: TestClient) -> None:
    card = client.get("/api/model-info").json()
    baseline = card["explanations"]["reference_probability"]
    result = _post_predict(client, HIGH_RISK_CUSTOMER)
    reconstructed = baseline + sum(driver["impact_pp"] / 100 for driver in result["drivers"])
    # Each driver is rounded to 0.1 pp; completeness should hold within rounding error.
    assert abs(reconstructed - result["probability"]) < 0.02


def test_prediction_is_deterministic(client: TestClient) -> None:
    first = _post_predict(client, HIGH_RISK_CUSTOMER)
    second = _post_predict(client, HIGH_RISK_CUSTOMER)
    assert first == second


def test_requests_with_sensitive_or_unknown_fields_are_rejected(client: TestClient) -> None:
    response = client.post("/api/predict", json={**HIGH_RISK_CUSTOMER, "gender": "Female"})
    assert response.status_code == 422
    response = client.post("/api/predict", json={**HIGH_RISK_CUSTOMER, "SeniorCitizen": 1})
    assert response.status_code == 422


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("tenure", -1),
        ("tenure", 121),
        ("monthly_charges", -0.01),
        ("total_charges", 200001),
        ("contract", "Three year"),
        ("internet_service", "Satellite"),
        ("payment_method", "Cash"),
    ],
)
def test_invalid_feature_values_are_rejected(client: TestClient, field: str, value: object) -> None:
    response = client.post("/api/predict", json={**HIGH_RISK_CUSTOMER, field: value})
    assert response.status_code == 422


def test_boundary_values_are_accepted(client: TestClient) -> None:
    payload = {
        **FIBER_CUSTOMER,
        "tenure": 0,
        "monthly_charges": 0,
        "total_charges": 0,
        "internet_service": "No",
        "phone_service": False,
    }
    result = _post_predict(client, payload)
    assert 0 <= result["probability"] <= 1
    assert len(result["drivers"]) == 20


def _sample_csv_bytes() -> bytes:
    return SAMPLE_BATCH_PATH.read_bytes()


def test_batch_scoring_returns_every_row_and_summary(client: TestClient) -> None:
    response = client.post(
        "/api/predict/batch",
        files={"file": ("sample_batch.csv", _sample_csv_bytes(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["filename"] == "sample_batch.csv"
    summary = data["summary"]
    assert summary["total"] == 12
    assert summary["low"] + summary["watch"] + summary["high"] == 12
    assert summary["low"] > 0 and summary["watch"] > 0 and summary["high"] > 0
    assert 0 <= summary["average_probability"] <= 1
    assert len(data["rows"]) == 12
    assert [row["row"] for row in data["rows"]] == list(range(2, 14))
    for row in data["rows"]:
        assert row["risk_tier"] in {"low", "watch", "high"}
        assert 0 <= row["percent"] <= 100
        if row["top_driver"] is not None:
            assert row["top_driver"].endswith("pp)")


def test_batch_scoring_matches_single_prediction(client: TestClient) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(FIBER_CUSTOMER.keys()))
    writer.writeheader()
    writer.writerow(FIBER_CUSTOMER)
    response = client.post(
        "/api/predict/batch",
        files={"file": ("one.csv", buffer.getvalue().encode(), "text/csv")},
    )
    assert response.status_code == 200, response.text
    batch_row = response.json()["rows"][0]
    single = _post_predict(client, FIBER_CUSTOMER)
    assert batch_row["row"] == 2
    assert batch_row["risk_tier"] == single["risk_tier"]
    assert batch_row["probability"] == pytest.approx(single["probability"], abs=1e-4)


def _sample_headers_and_rows() -> tuple[list[str], list[list[str]]]:
    reader = csv.reader(io.StringIO(SAMPLE_BATCH_PATH.read_text(encoding="utf-8")))
    all_rows = list(reader)
    return all_rows[0], all_rows[1:]


def test_batch_rejects_missing_columns_with_row_number(client: TestClient) -> None:
    response = client.post(
        "/api/predict/batch",
        files={"file": ("bad.csv", b"foo,bar\n1,2\n", "text/csv")},
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert "Row 2" in detail
    assert "missing column" in detail


def test_batch_rejects_wrong_extension_and_empty_file(client: TestClient) -> None:
    wrong = client.post(
        "/api/predict/batch",
        files={"file": ("customers.txt", _sample_csv_bytes(), "text/plain")},
    )
    assert wrong.status_code == 415
    empty = client.post("/api/predict/batch", files={"file": ("empty.csv", b"", "text/csv")})
    assert empty.status_code == 422


def test_batch_rejects_too_many_rows(client: TestClient) -> None:
    header, rows = _sample_headers_and_rows()
    lines = [",".join(header)] + [",".join(rows[0])] * (MAX_BATCH_ROWS + 1)
    payload = "\n".join(lines).encode()
    response = client.post(
        "/api/predict/batch",
        files={"file": ("too-many.csv", payload, "text/csv")},
    )
    assert response.status_code == 422
    assert str(MAX_BATCH_ROWS) in response.json()["detail"]


def test_sample_batch_download(client: TestClient) -> None:
    response = client.get("/api/sample-batch")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.content.count(b"\n") >= 12

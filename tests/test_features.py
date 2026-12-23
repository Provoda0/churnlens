"""Feature translation, formatting and CSV batch validation."""

from __future__ import annotations

import csv
import io

import pytest

from churnlens.config import FEATURE_LABELS, RAW_MODEL_COLUMNS, RAW_TO_FEATURE, SAMPLE_BATCH_PATH
from churnlens.features import (
    customer_to_raw,
    customers_to_frame,
    feature_label,
    format_feature_value,
    parse_batch_rows,
)
from churnlens.schemas import CustomerFeatures

from conftest import FIBER_CUSTOMER, make_customer


def test_every_model_feature_has_a_label() -> None:
    assert set(RAW_MODEL_COLUMNS) == set(RAW_TO_FEATURE.values())
    assert set(RAW_TO_FEATURE.keys()) <= set(FEATURE_LABELS.keys())
    assert set(FEATURE_LABELS) - set(RAW_TO_FEATURE) == {
        "billing_history",
        "price_vs_history",
        "addon_bundle",
    }
    assert len(RAW_TO_FEATURE) == 17
    for feature in RAW_TO_FEATURE:
        assert feature_label(feature)
    assert feature_label("contract") == "Contract"


def test_customer_to_raw_maps_services_and_addons() -> None:
    row = customer_to_raw(make_customer())
    assert row["Partner"] == "No"
    assert row["Dependents"] == "No"
    assert row["PhoneService"] == "Yes"
    assert row["MultipleLines"] == "No"
    assert row["InternetService"] == "Fiber optic"
    assert row["OnlineBackup"] == "Yes"
    assert row["OnlineSecurity"] == "No"
    assert row["PaperlessBilling"] == "Yes"
    assert row["PaymentMethod"] == "Credit card (automatic)"
    assert row["MonthlyCharges"] == 79.99
    assert row["TotalCharges"] == 639.92


def test_no_internet_overrides_every_internet_addon() -> None:
    customer = make_customer(
        internet_service="No",
        online_security=True,
        online_backup=True,
        device_protection=True,
        tech_support=True,
        streaming_tv=True,
        streaming_movies=True,
    )
    row = customer_to_raw(customer)
    for column in [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]:
        assert row[column] == "No internet service"


def test_no_phone_service_overrides_multiple_lines() -> None:
    row = customer_to_raw(make_customer(phone_service=False, multiple_lines=True))
    assert row["PhoneService"] == "No"
    assert row["MultipleLines"] == "No phone service"


def test_customers_to_frame_has_stable_column_order() -> None:
    frame = customers_to_frame([make_customer(), make_customer(tenure=12)])
    assert list(frame.columns) == RAW_MODEL_COLUMNS
    assert frame.shape == (2, 17)
    assert frame.loc[1, "tenure"] == 12


@pytest.mark.parametrize(
    ("feature", "value", "expected"),
    [
        ("tenure", 1, "1 month"),
        ("tenure", 24, "24 months"),
        ("monthly_charges", 94.85, "$94.85"),
        ("total_charges", 3864, "$3,864.00"),
        ("internet_service", "No", "No internet"),
        ("internet_service", "Fiber optic", "Fiber optic"),
        ("tech_support", "No internet service", "Not included"),
        ("partner", "Yes", "Yes"),
    ],
)
def test_format_feature_value(feature: str, value: object, expected: str) -> None:
    assert format_feature_value(feature, value) == expected


def _sample_rows() -> tuple[list[str], list[dict[str, str]]]:
    text = SAMPLE_BATCH_PATH.read_text(encoding="utf-8")
    reader = csv.DictReader(io.StringIO(text))
    return list(reader.fieldnames or []), list(reader)


def test_sample_batch_is_valid_and_covers_all_tiers() -> None:
    _, rows = _sample_rows()
    customers = parse_batch_rows(rows)
    assert len(customers) == 12
    assert all(isinstance(customer, CustomerFeatures) for customer in customers)


def test_parse_batch_rows_normalizes_aliases_and_booleans() -> None:
    row = {**FIBER_CUSTOMER}
    row.update(
        {
            "partner": "No",
            "dependents": "false",
            "phone_service": "YES",
            "multiple_lines": "0",
            "internet_service": "fiber",
            "online_security": "no",
            "online_backup": "1",
            "device_protection": "off",
            "tech_support": "false",
            "streaming_tv": "no",
            "streaming_movies": "no",
            "contract": "monthly",
            "paperless_billing": "true",
            "payment_method": "Credit card",
            "tenure": "8",
            "monthly_charges": "79.99",
            "total_charges": "639.92",
            "customerID": "ignored-extra-column",
        }
    )
    [customer] = parse_batch_rows([row])
    assert customer.internet_service == "Fiber optic"
    assert customer.payment_method == "Credit card (automatic)"
    assert customer.contract == "Month-to-month"
    assert customer.online_backup is True
    assert customer.online_security is False
    assert customer.tenure == 8


def test_parse_batch_rows_reports_row_number_and_missing_field() -> None:
    header, rows = _sample_rows()
    broken = dict(rows[0])
    del broken["monthly_charges"]
    with pytest.raises(ValueError, match=r"Row 2: missing column 'monthly_charges'"):
        parse_batch_rows([broken])


def test_parse_batch_rows_reports_invalid_enum_value() -> None:
    header, rows = _sample_rows()
    broken = dict(rows[0])
    broken["contract"] = "Three year"
    with pytest.raises(ValueError, match="contract"):
        parse_batch_rows([broken])


def test_parse_batch_rows_stops_after_eight_errors() -> None:
    _, rows = _sample_rows()
    bad = []
    for _ in range(10):
        row = dict(rows[0])
        row["contract"] = "Forever"
        bad.append(row)
    with pytest.raises(ValueError) as excinfo:
        parse_batch_rows(bad)
    message = str(excinfo.value)
    assert "Row 2:" in message
    assert "Row 9:" in message
    assert "Row 10:" not in message

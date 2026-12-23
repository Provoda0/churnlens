"""Translation between API payloads, the dataset schema and batch CSV rows."""

from __future__ import annotations

from typing import Any

import pandas as pd
from pydantic import ValidationError

from .config import FEATURE_LABELS, RAW_MODEL_COLUMNS, RAW_TO_FEATURE
from .schemas import CustomerFeatures

BOOL_FIELDS = [
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "paperless_billing",
]
INT_FIELDS = ["tenure"]
FLOAT_FIELDS = ["monthly_charges", "total_charges"]
STRING_FIELDS = ["internet_service", "contract", "payment_method"]

BATCH_COLUMNS = [
    "partner",
    "dependents",
    "tenure",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
    "monthly_charges",
    "total_charges",
]

_INTERNET_MAP = {
    "dsl": "DSL",
    "fiber optic": "Fiber optic",
    "fiber": "Fiber optic",
    "fibre optic": "Fiber optic",
    "no": "No",
    "none": "No",
    "no internet": "No",
    "no internet service": "No",
}
_CONTRACT_MAP = {
    "month-to-month": "Month-to-month",
    "month to month": "Month-to-month",
    "monthly": "Month-to-month",
    "one year": "One year",
    "1 year": "One year",
    "annual": "One year",
    "two year": "Two year",
    "2 year": "Two year",
    "biennial": "Two year",
}
_PAYMENT_MAP = {
    "electronic check": "Electronic check",
    "mailed check": "Mailed check",
    "bank transfer (automatic)": "Bank transfer (automatic)",
    "bank transfer": "Bank transfer (automatic)",
    "credit card (automatic)": "Credit card (automatic)",
    "credit card": "Credit card (automatic)",
}


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _addon(value: bool, has_internet: bool) -> str:
    if not has_internet:
        return "No internet service"
    return _yes_no(value)


def customer_to_raw(customer: CustomerFeatures) -> dict[str, Any]:
    """Convert a validated API payload into one raw dataset-shaped row."""

    has_internet = customer.internet_service != "No"
    raw: dict[str, Any] = {
        "Partner": _yes_no(customer.partner),
        "Dependents": _yes_no(customer.dependents),
        "tenure": int(customer.tenure),
        "PhoneService": _yes_no(customer.phone_service),
        "MultipleLines": (
            _yes_no(customer.multiple_lines) if customer.phone_service else "No phone service"
        ),
        "InternetService": customer.internet_service,
        "OnlineSecurity": _addon(customer.online_security, has_internet),
        "OnlineBackup": _addon(customer.online_backup, has_internet),
        "DeviceProtection": _addon(customer.device_protection, has_internet),
        "TechSupport": _addon(customer.tech_support, has_internet),
        "StreamingTV": _addon(customer.streaming_tv, has_internet),
        "StreamingMovies": _addon(customer.streaming_movies, has_internet),
        "Contract": customer.contract,
        "PaperlessBilling": _yes_no(customer.paperless_billing),
        "PaymentMethod": customer.payment_method,
        "MonthlyCharges": float(customer.monthly_charges),
        "TotalCharges": float(customer.total_charges),
    }
    return raw


def customers_to_frame(customers: list[CustomerFeatures]) -> pd.DataFrame:
    """Build a raw, model-ready DataFrame in the training column order."""

    return pd.DataFrame(
        [customer_to_raw(customer) for customer in customers],
        columns=RAW_MODEL_COLUMNS,
    )


def format_feature_value(feature: str, value: Any) -> str:
    """Turn a raw dataset value into a concise, human-readable string."""

    if feature == "tenure":
        return f"{int(value)} month{'s' if int(value) != 1 else ''}"
    if feature in {"monthly_charges", "total_charges"}:
        return f"${float(value):,.2f}"
    if feature == "internet_service":
        return "No internet" if value == "No" else str(value)
    if feature == "multiple_lines" and value == "No phone service":
        return "No phone service"
    if value == "No internet service":
        return "Not included"
    if str(value) in {"Yes", "No"}:
        return str(value)
    return str(value)


def feature_from_raw_column(raw_column: str) -> str:
    for feature, column in RAW_TO_FEATURE.items():
        if column == raw_column:
            return feature
    raise KeyError(raw_column)


def feature_label(feature: str) -> str:
    return FEATURE_LABELS.get(feature, feature.replace("_", " ").title())


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y", "on"}:
        return True
    if text in {"false", "0", "no", "n", "off", ""}:
        return False
    raise ValueError(f"expected a boolean, got {value!r}")


def _normalize_row(raw_row: dict[str, Any]) -> dict[str, Any]:
    row = {
        str(key).strip().lower().replace(" ", "_"): value
        for key, value in raw_row.items()
        if str(key).strip()
    }
    normalized: dict[str, Any] = {}

    for field in BOOL_FIELDS:
        if field not in row:
            raise ValueError(f"missing column '{field}'")
        normalized[field] = _parse_bool(row[field])

    for field in INT_FIELDS:
        if field not in row:
            raise ValueError(f"missing column '{field}'")
        try:
            normalized[field] = int(float(str(row[field]).strip()))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column '{field}' must be an integer") from exc

    for field in FLOAT_FIELDS:
        if field not in row:
            raise ValueError(f"missing column '{field}'")
        try:
            normalized[field] = float(str(row[field]).strip())
        except (TypeError, ValueError) as exc:
            raise ValueError(f"column '{field}' must be a number") from exc

    internet = str(row.get("internet_service", "")).strip().lower()
    if internet not in _INTERNET_MAP:
        raise ValueError(
            "column 'internet_service' must be DSL, Fiber optic or No"
        )
    normalized["internet_service"] = _INTERNET_MAP[internet]

    contract = str(row.get("contract", "")).strip().lower()
    if contract not in _CONTRACT_MAP:
        raise ValueError(
            "column 'contract' must be Month-to-month, One year or Two year"
        )
    normalized["contract"] = _CONTRACT_MAP[contract]

    payment = " ".join(str(row.get("payment_method", "")).strip().lower().split())
    if payment not in _PAYMENT_MAP:
        raise ValueError(
            "column 'payment_method' must be Electronic check, Mailed check, "
            "Bank transfer (automatic) or Credit card (automatic)"
        )
    normalized["payment_method"] = _PAYMENT_MAP[payment]

    return normalized


def parse_batch_rows(raw_rows: list[dict[str, Any]]) -> list[CustomerFeatures]:
    """Validate raw CSV rows and return typed customer profiles.

    Raises ValueError with up to eight row-level problems so the API can return
    a helpful 422 response instead of silently dropping malformed records.
    """

    customers: list[CustomerFeatures] = []
    errors: list[str] = []

    for index, raw_row in enumerate(raw_rows, start=2):  # row 1 is the header
        try:
            normalized = _normalize_row(raw_row)
            customers.append(CustomerFeatures.model_validate(normalized))
        except (ValueError, ValidationError) as exc:
            if isinstance(exc, ValidationError):
                first = exc.errors()[0]
                field = ".".join(str(part) for part in first["loc"])
                message = f"{field}: {first['msg']}" if field else first["msg"]
            else:
                message = str(exc)
            errors.append(f"Row {index}: {message}")
            if len(errors) >= 8:
                break

    if errors:
        raise ValueError("; ".join(errors))
    return customers

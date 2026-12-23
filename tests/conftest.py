"""Shared test utilities."""

from __future__ import annotations

from typing import Any

from churnlens.schemas import CustomerFeatures

HIGH_RISK_CUSTOMER: dict[str, Any] = {
    "partner": False,
    "dependents": False,
    "tenure": 2,
    "phone_service": True,
    "multiple_lines": False,
    "internet_service": "Fiber optic",
    "online_security": False,
    "online_backup": False,
    "device_protection": False,
    "tech_support": False,
    "streaming_tv": True,
    "streaming_movies": True,
    "contract": "Month-to-month",
    "paperless_billing": True,
    "payment_method": "Electronic check",
    "monthly_charges": 94.85,
    "total_charges": 188.5,
}

LOYAL_CUSTOMER: dict[str, Any] = {
    "partner": True,
    "dependents": True,
    "tenure": 48,
    "phone_service": True,
    "multiple_lines": True,
    "internet_service": "DSL",
    "online_security": True,
    "online_backup": True,
    "device_protection": True,
    "tech_support": True,
    "streaming_tv": True,
    "streaming_movies": True,
    "contract": "Two year",
    "paperless_billing": False,
    "payment_method": "Bank transfer (automatic)",
    "monthly_charges": 80.5,
    "total_charges": 3864.0,
}

FIBER_CUSTOMER: dict[str, Any] = {
    "partner": False,
    "dependents": False,
    "tenure": 8,
    "phone_service": True,
    "multiple_lines": False,
    "internet_service": "Fiber optic",
    "online_security": False,
    "online_backup": True,
    "device_protection": False,
    "tech_support": False,
    "streaming_tv": False,
    "streaming_movies": False,
    "contract": "Month-to-month",
    "paperless_billing": True,
    "payment_method": "Credit card (automatic)",
    "monthly_charges": 79.99,
    "total_charges": 639.92,
}


def make_customer(**overrides: Any) -> CustomerFeatures:
    values = {**FIBER_CUSTOMER, **overrides}
    return CustomerFeatures.model_validate(values)

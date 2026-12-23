"""Pydantic request and response contracts for the ChurnLens API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """User-facing customer profile. Sensitive demographics are intentionally absent."""

    partner: bool = Field(False, description="Whether the customer has a partner")
    dependents: bool = Field(False, description="Whether the customer has dependents")
    tenure: int = Field(..., ge=0, le=120, description="Months as a customer")
    phone_service: bool = Field(True, description="Whether the customer has phone service")
    multiple_lines: bool = Field(False, description="Whether the customer has multiple phone lines")
    internet_service: Literal["DSL", "Fiber optic", "No"] = Field(..., description="Internet service type")
    online_security: bool = Field(False, description="Online security add-on")
    online_backup: bool = Field(False, description="Online backup add-on")
    device_protection: bool = Field(False, description="Device protection add-on")
    tech_support: bool = Field(False, description="Tech support add-on")
    streaming_tv: bool = Field(False, description="Streaming TV add-on")
    streaming_movies: bool = Field(False, description="Streaming movies add-on")
    contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., description="Contract term")
    paperless_billing: bool = Field(True, description="Paperless billing enrollment")
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Payment method")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Current monthly bill in USD")
    total_charges: float = Field(..., ge=0, le=200_000, description="Lifetime charges in USD")

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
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
        },
    )


class Driver(BaseModel):
    """One-at-a-time contribution versus the reference profile."""

    feature: str
    label: str
    value: str
    impact_pp: float = Field(..., description="Percentage-point change in churn probability")
    direction: Literal["increases", "reduces", "neutral"]


class Action(BaseModel):
    title: str
    detail: str
    based_on: str | None = None


class PredictionResponse(BaseModel):
    probability: float = Field(..., ge=0, le=1)
    percent: float = Field(..., ge=0, le=100)
    risk_tier: Literal["low", "watch", "high"]
    risk_label: str
    threshold: float
    predicted_churn: bool
    summary: str
    drivers: list[Driver]
    actions: list[Action]
    model_version: str


class BatchSummary(BaseModel):
    total: int
    low: int
    watch: int
    high: int
    average_probability: float
    high_risk_share: float


class BatchRow(BaseModel):
    row: int
    probability: float
    percent: float
    risk_tier: Literal["low", "watch", "high"]
    risk_label: str
    top_driver: str | None


class BatchResponse(BaseModel):
    filename: str
    summary: BatchSummary
    rows: list[BatchRow]
    model_version: str


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_loaded: bool
    model_version: str


class ErrorResponse(BaseModel):
    detail: str

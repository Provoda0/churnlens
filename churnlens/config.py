"""Shared paths and model constants."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = Path(os.environ.get("CHURNLENS_ARTIFACTS_DIR", PROJECT_ROOT / "artifacts"))
WEB_DIR = PROJECT_ROOT / "web"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
SAMPLE_BATCH_PATH = PROJECT_ROOT / "data" / "sample_batch.csv"

MODEL_VERSION = "1.0.0"
RANDOM_SEED = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15

# The model deliberately excludes customerID, gender, SeniorCitizen and Churn.
# Gender and senior-citizen status are sensitive attributes and are not used as predictors.
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
RAW_MODEL_COLUMNS = [
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

# A coherent, lower-risk profile used as the anchor for one-at-a-time explanations.
REFERENCE_PROFILE = {
    "Partner": "No",
    "Dependents": "No",
    "tenure": 24,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "One year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 55.0,
    "TotalCharges": 1320.0,
}

RISK_TIERS = {
    "low": {"label": "Low risk", "min": 0.0, "max": 0.35},
    "watch": {"label": "Watch", "min": 0.35, "max": 0.60},
    "high": {"label": "High risk", "min": 0.60, "max": 1.0},
}

FEATURE_LABELS = {
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "Tenure",
    "phone_service": "Phone service",
    "multiple_lines": "Multiple lines",
    "internet_service": "Internet service",
    "online_security": "Online security",
    "online_backup": "Online backup",
    "device_protection": "Device protection",
    "tech_support": "Tech support",
    "streaming_tv": "Streaming TV",
    "streaming_movies": "Streaming movies",
    "contract": "Contract",
    "paperless_billing": "Paperless billing",
    "payment_method": "Payment method",
    "monthly_charges": "Monthly charges",
    "total_charges": "Total charges",
    "billing_history": "Billing history",
    "price_vs_history": "Current bill vs. history",
    "addon_bundle": "Add-on bundle",
}

# Raw dataset column -> API feature key.
RAW_TO_FEATURE = {
    "partner": "Partner",
    "dependents": "Dependents",
    "tenure": "tenure",
    "phone_service": "PhoneService",
    "multiple_lines": "MultipleLines",
    "internet_service": "InternetService",
    "online_security": "OnlineSecurity",
    "online_backup": "OnlineBackup",
    "device_protection": "DeviceProtection",
    "tech_support": "TechSupport",
    "streaming_tv": "StreamingTV",
    "streaming_movies": "StreamingMovies",
    "contract": "Contract",
    "paperless_billing": "PaperlessBilling",
    "payment_method": "PaymentMethod",
    "monthly_charges": "MonthlyCharges",
    "total_charges": "TotalCharges",
}

"""Reproducible training, evaluation and artifact export for ChurnLens."""

from __future__ import annotations

import json
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    DATA_PATH,
    MODEL_VERSION,
    NUMERIC_FEATURES,
    RANDOM_SEED,
    RAW_MODEL_COLUMNS,
    REFERENCE_PROFILE,
    RISK_TIERS,
    TEST_SIZE,
    VALIDATION_SIZE,
)
from .features import feature_from_raw_column, feature_label, format_feature_value
from .model import ChurnMLP
from .preprocessing import (
    ENGINEERED_FEATURE_NOTES,
    ENGINEERED_NUMERIC_FEATURES,
    ChurnFeatureEngineer,
)

HIDDEN_DIMS = (128, 64)
DROPOUT = (0.25, 0.20)
BATCH_SIZE = 64
MAX_EPOCHS = 180
EARLY_STOPPING_PATIENCE = 25
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_preprocessor() -> Pipeline:
    """Feature engineering followed by dense preprocessing.

    Engineered numeric features are imputed and standardized; categorical columns
    are one-hot encoded. The output is dense because the MLP consumes dense tensors.
    """

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    columns = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, ENGINEERED_NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    return Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("columns", columns),
        ]
    )


def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load the IBM Telco dataset, clean it and select model features."""

    raw = pd.read_csv(path)
    raw["TotalCharges"] = pd.to_numeric(raw["TotalCharges"], errors="coerce")
    missing_total = int(raw["TotalCharges"].isna().sum())
    # Every missing TotalCharges row has tenure == 0: a new customer with no bill history yet.
    raw["TotalCharges"] = raw["TotalCharges"].fillna(0.0)

    target = (raw["Churn"].str.strip().str.lower() == "yes").astype(int).to_numpy()
    features = raw[RAW_MODEL_COLUMNS].copy()
    dataset_info = {
        "name": "IBM Telco Customer Churn",
        "source_url": (
            "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
            "master/data/Telco-Customer-Churn.csv"
        ),
        "raw_rows": int(len(raw)),
        "rows_used": int(len(features)),
        "churn_rate": round(float(target.mean()), 4),
        "features_used": len(RAW_MODEL_COLUMNS),
        "missing_total_charges_imputed_with_zero": missing_total,
        "excluded_columns": ["customerID", "gender", "SeniorCitizen", "Churn"],
        "exclusion_note": (
            "Customer ID is an identifier. Gender and senior-citizen status are sensitive "
            "attributes and are intentionally excluded from the predictor set."
        ),
    }
    return features, target, dataset_info


def _predict_probabilities(
    model: ChurnMLP,
    preprocessor: Pipeline,
    frame: pd.DataFrame,
    batch_size: int = 512,
) -> np.ndarray:
    matrix = np.asarray(preprocessor.transform(frame), dtype=np.float32)
    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(matrix), batch_size):
            batch = torch.from_numpy(matrix[start : start + batch_size])
            logits = model(batch)
            outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs).astype(np.float64)


def classification_metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probabilities)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probabilities)), 4),
        "accuracy": round(float(accuracy_score(y_true, predictions)), 4),
        "precision": round(float(precision_score(y_true, predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "threshold": round(float(threshold), 4),
    }


def tune_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Pick the probability cut-off that maximizes F1 on the validation split."""

    best_threshold, best_f1 = 0.5, -1.0
    for threshold in np.round(np.arange(0.05, 0.951, 0.01), 2):
        score = f1_score(y_true, (probabilities >= threshold).astype(int), zero_division=0)
        if score > best_f1:
            best_threshold, best_f1 = float(threshold), float(score)
    return best_threshold


def train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[ChurnMLP, dict[str, Any]]:
    """Train the PyTorch MLP with early stopping on validation ROC-AUC."""

    set_seed()
    model = ChurnMLP(
        input_dim=x_train.shape[1],
        hidden_dims=HIDDEN_DIMS,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()

    train_dataset = TensorDataset(
        torch.from_numpy(x_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    generator = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        # BatchNorm1d cannot train on a final batch that happens to contain one row.
        drop_last=len(train_dataset) % BATCH_SIZE == 1,
        generator=generator,
    )
    x_val_tensor = torch.from_numpy(x_val.astype(np.float32))

    best_auc, best_epoch, best_state = -1.0, 0, None
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(batch_x)

        train_loss = running_loss / len(train_dataset)
        model.eval()
        with torch.inference_mode():
            val_logits = model(x_val_tensor)
            val_loss = float(criterion(val_logits, torch.from_numpy(y_val.astype(np.float32))).item())
            val_prob = torch.sigmoid(val_logits).numpy()
        val_auc = float(roc_auc_score(y_val, val_prob))
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5), "val_roc_auc": round(val_auc, 5)})

        if val_auc > best_auc + 1e-5:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= EARLY_STOPPING_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model state")
    model.load_state_dict(best_state)
    model.eval()
    training_info = {
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "best_validation_roc_auc": round(best_auc, 4),
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "early_stopping_patience": EARLY_STOPPING_PATIENCE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "seed": RANDOM_SEED,
    }
    return model, training_info


def permutation_importance(
    predict_probability: Callable[[pd.DataFrame], np.ndarray],
    x_test: pd.DataFrame,
    y_test: np.ndarray,
    repeats: int = 5,
) -> list[dict[str, Any]]:
    """Model-agnostic global importance: mean ROC-AUC drop after shuffling a column."""

    rng = np.random.default_rng(RANDOM_SEED)
    base_auc = float(roc_auc_score(y_test, predict_probability(x_test)))
    importances: list[dict[str, Any]] = []

    for column in RAW_MODEL_COLUMNS:
        drops: list[float] = []
        for _ in range(repeats):
            shuffled = x_test.copy()
            shuffled[column] = rng.permutation(shuffled[column].to_numpy())
            drops.append(base_auc - float(roc_auc_score(y_test, predict_probability(shuffled))))
        feature = feature_from_raw_column(column)
        importances.append(
            {
                "feature": feature,
                "label": feature_label(feature),
                "importance": round(float(np.mean(drops)), 4),
                "std": round(float(np.std(drops, ddof=0)), 4),
            }
        )

    importances.sort(key=lambda item: item["importance"], reverse=True)
    return importances


def train_and_export(
    data_path: Path = DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Run the complete training workflow and write deployment artifacts."""

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    set_seed()

    features, target, dataset_info = load_dataset(data_path)
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        stratify=target,
        random_state=RANDOM_SEED,
    )
    validation_fraction = VALIDATION_SIZE / (1.0 - TEST_SIZE)
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=validation_fraction,
        stratify=y_train_val,
        random_state=RANDOM_SEED,
    )

    preprocessor = build_preprocessor()
    x_train_matrix = np.asarray(preprocessor.fit_transform(x_train), dtype=np.float32)
    x_val_matrix = np.asarray(preprocessor.transform(x_val), dtype=np.float32)
    x_test_matrix = np.asarray(preprocessor.transform(x_test), dtype=np.float32)

    model, training_info = train_mlp(x_train_matrix, y_train, x_val_matrix, y_val)
    val_prob = _predict_probabilities(model, preprocessor, x_val)
    threshold = tune_threshold(y_val, val_prob)
    test_prob = _predict_probabilities(model, preprocessor, x_test)

    mlp_metrics = classification_metrics(y_test, test_prob, threshold)
    mlp_metrics_at_half = classification_metrics(y_test, test_prob, 0.5)

    # Transparent linear baseline trained on the exact same split and preprocessing.
    baseline_preprocessor = build_preprocessor()
    x_train_base = baseline_preprocessor.fit_transform(x_train)
    x_test_base = baseline_preprocessor.transform(x_test)
    baseline = LogisticRegression(
        max_iter=2000,
        random_state=RANDOM_SEED,
        class_weight="balanced",
    )
    baseline.fit(x_train_base, y_train)
    baseline_prob = baseline.predict_proba(x_test_base)[:, 1]
    baseline_metrics = classification_metrics(y_test, baseline_prob, 0.5)

    global_drivers = permutation_importance(
        lambda frame: _predict_probabilities(model, preprocessor, frame),
        x_test,
        y_test,
        repeats=5,
    )

    reference_rows = []
    reference_display = {}
    for column in RAW_MODEL_COLUMNS:
        feature = feature_from_raw_column(column)
        value = REFERENCE_PROFILE[column]
        reference_rows.append(
            {
                "feature": feature,
                "raw_column": column,
                "label": feature_label(feature),
                "value": value,
                "display": format_feature_value(feature, value),
            }
        )
        reference_display[feature] = format_feature_value(feature, value)
    reference_frame = pd.DataFrame([{row["raw_column"]: row["value"] for row in reference_rows}], columns=RAW_MODEL_COLUMNS)
    reference_probability = float(_predict_probabilities(model, preprocessor, reference_frame)[0])

    split_info = {
        "train": int(len(x_train)),
        "validation": int(len(x_val)),
        "test": int(len(x_test)),
        "strategy": "Stratified 70 / 15 / 15 random split",
        "random_seed": RANDOM_SEED,
    }

    model_card: dict[str, Any] = {
        "name": "ChurnLens MLP",
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "framework": f"PyTorch {torch.__version__}",
        "environment": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "dataset": dataset_info,
        "split": split_info,
        "features": {
            "count": len(RAW_MODEL_COLUMNS),
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
            "engineered_numeric": ENGINEERED_NUMERIC_FEATURES,
            "engineered_notes": ENGINEERED_FEATURE_NOTES,
            "transformed_dim": int(x_train_matrix.shape[1]),
        },
        "architecture": {
            "type": "Multilayer perceptron (MLP)",
            "input_dim": int(x_train_matrix.shape[1]),
            "hidden_dims": list(HIDDEN_DIMS),
            "dropout": list(DROPOUT),
            "activation": "ReLU",
            "normalization": "BatchNorm1d",
            "parameters": int(model.parameter_count()),
        },
        "training": training_info,
        "threshold": threshold,
        "threshold_strategy": "Maximize F1 on the validation split",
        "metrics": {
            "mlp": mlp_metrics,
            "mlp_at_0_5": mlp_metrics_at_half,
            "baseline_logistic_regression": {
                **baseline_metrics,
                "note": "Logistic baseline uses class_weight='balanced' and a 0.5 threshold.",
            },
        },
        "risk_tiers": RISK_TIERS,
        "global_drivers": global_drivers,
        "explanations": {
            "method": (
                "Integrated Gradients on the transformed feature space, with the reference "
                "profile as the baseline. Attributions are summed inside each raw feature "
                "group and reported in percentage points of churn probability."
            ),
            "reference_profile": reference_rows,
            "reference_probability": round(reference_probability, 4),
            "method_parameters": {"steps": 64, "baseline": "reference_profile"},
            "caveat": "Associational explanations, not causal effects.",
        },
    }

    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    torch.save(model.state_dict(), artifacts_dir / "churn_mlp.pt")
    (artifacts_dir / "model_card.json").write_text(
        json.dumps(model_card, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return model_card


if __name__ == "__main__":  # pragma: no cover
    card = train_and_export()
    print(json.dumps(card["metrics"], indent=2))

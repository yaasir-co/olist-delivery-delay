import json
from pathlib import Path
import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

matplotlib.use("Agg")

DATA_PATH = Path("data/processed/orders_features.parquet")
MODEL_PATH = Path("models/delay_predictor.joblib")
ARTIFACTS_DIR = Path("artifacts")

NUMERIC_FEATURES = [
    "promised_delivery_days",
    "approval_lag_hours",
    "shipping_limit_days",
    "total_items",
    "unique_products",
    "unique_sellers",
    "total_price",
    "total_freight",
    "freight_to_price_ratio",
    "total_weight_g",
    "max_item_weight_g",
    "total_volume_cm3",
    "avg_product_photos",
    "is_interstate",
    "haversine_km",
    "payment_count",
    "max_installments",
    "total_payment_value",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "is_black_friday_week",
]

CATEGORICAL_FEATURES = [
    "primary_category_en",
    "customer_state",
    "primary_seller_state",
    "primary_payment_type",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COL = "is_delayed"


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = (2 * precisions[:-1] * recalls[:-1]) / np.maximum(
        precisions[:-1] + recalls[:-1], 1e-8
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def main() -> None:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)
    df["purchase_ts"] = pd.to_datetime(df["purchase_ts"])

    # Strict chronological split to prevent temporal leakage
    train_df = df[df["purchase_ts"] < "2018-05-01"].copy()
    val_df = df[
        (df["purchase_ts"] >= "2018-05-01") & (df["purchase_ts"] < "2018-06-15")
    ].copy()
    test_df = df[df["purchase_ts"] >= "2018-06-15"].copy()

    X_train, y_train = train_df[ALL_FEATURES], train_df[TARGET_COL].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df[TARGET_COL].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df[TARGET_COL].to_numpy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )

    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    model = XGBClassifier(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        scale_pos_weight=pos_weight,
        tree_method="hist",
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train_t,
        y_train,
        eval_set=[(X_val_t, y_val)],
        verbose=50,
    )

    val_probs = model.predict_proba(X_val_t)[:, 1]
    best_threshold = find_best_f1_threshold(y_val, val_probs)

    test_probs = model.predict_proba(X_test_t)[:, 1]
    test_preds = (test_probs >= best_threshold).astype(int)

    metrics = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "test_delay_rate": round(float(y_test.mean()), 4),
        "optimal_threshold": round(best_threshold, 4),
        "test_roc_auc": round(float(roc_auc_score(y_test, test_probs)), 4),
        "test_pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
        "test_precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
        "test_recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
        "test_f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
        "test_brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
    }

    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("\nTest Metrics:")
    print(json.dumps(metrics, indent=2))

    # Save bundle for inference
    bundle = {
        "preprocessor": preprocessor,
        "model": model,
        "threshold": best_threshold,
        "feature_cols": ALL_FEATURES,
        "feature_names": feature_names,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Saved model bundle to {MODEL_PATH}")

    # Compute SHAP values on a 2,000-row sample of test orders (RAM-safe)
    rng = np.random.default_rng(42)
    sample_size = min(2000, len(X_test_t))
    sample_idx = rng.choice(len(X_test_t), size=sample_size, replace=False)
    X_shap = pd.DataFrame(X_test_t[sample_idx], columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_shap)

    # 1. Global Beeswarm Summary Plot
    plt.figure(figsize=(10, 6))
    shap.plots.beeswarm(shap_values, max_display=15, show=False)
    plt.title("Global Feature Impact on Delivery Delay Risk (SHAP)")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Local Waterfall Plot for highest-risk order in sample
    highest_risk_pos = int(np.argmax(test_probs[sample_idx]))
    plt.figure(figsize=(10, 6))
    shap.plots.waterfall(shap_values[highest_risk_pos], max_display=12, show=False)
    plt.title("Local SHAP Explanation: Highest-Risk Test Order")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_waterfall_example.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP charts to {ARTIFACTS_DIR}/")


if __name__ == "__main__":
    main()
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

DATA_PATH = Path("data/processed/orders_features.parquet")
MODEL_PATH = Path("models/delay_predictor.joblib")


def explain_orders(orders_df: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    threshold = bundle["threshold"]
    feature_cols = bundle["feature_cols"]
    feature_names = bundle["feature_names"]

    X_transformed = preprocessor.transform(orders_df[feature_cols])
    probs = model.predict_proba(X_transformed)[:, 1]
    preds = (probs >= threshold).astype(int)

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_transformed)

    top_reasons = []
    for row_idx in range(len(orders_df)):
        row_shap = shap_vals[row_idx]
        sorted_idx = np.argsort(np.abs(row_shap))[::-1][:top_k]
        reasons = [
            f"{feature_names[i]} ({row_shap[i]:+.2f})" for i in sorted_idx
        ]
        top_reasons.append(" | ".join(reasons))

    return pd.DataFrame(
        {
            "order_id": orders_df["order_id"].values,
            "customer_state": orders_df["customer_state"].values,
            "haversine_km": orders_df["haversine_km"].round(1).values,
            "promised_days": orders_df["promised_delivery_days"].round(1).values,
            "delay_prob": np.round(probs, 4),
            "predicted_delay": preds,
            "actual_delay": orders_df["is_delayed"].values,
            "top_3_shap_drivers": top_reasons,
        }
    )


def main() -> None:
    df = pd.read_parquet(DATA_PATH)
    recent_orders = df.tail(10).copy()
    results = explain_orders(recent_orders, top_k=3)
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 140)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
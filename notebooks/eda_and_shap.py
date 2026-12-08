# %% [markdown]
# # Olist Delivery Delay Predictor — EDA & SHAP Diagnostics

# %%
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap

ROOT_DIR = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if not (ROOT_DIR / "data").exists() and (ROOT_DIR.parent / "data").exists():
    ROOT_DIR = ROOT_DIR.parent

sns.set_theme(style="whitegrid")
df = pd.read_parquet(ROOT_DIR / "data/processed/orders_features.parquet")
print(f"Loaded {len(df):,} delivered orders | Overall delay rate: {df['is_delayed'].mean():.2%}")

# %% [markdown]
# ## 1. Business Impact: How Delivery Delays Tank Customer Review Scores

# %%
review_impact = (
    df.groupby("is_delayed", as_index=False)
    .agg(
        orders=("order_id", "count"),
        avg_review_score=("eda_avg_review_score", "mean"),
        median_distance_km=("haversine_km", "median"),
    )
)
print(review_impact)

# %% [markdown]
# ## 2. Delay Rate by Destination State (Top 15 by Order Volume)

# %%
top_states = df["customer_state"].value_counts().head(15).index
state_summary = (
    df[df["customer_state"].isin(top_states)]
    .groupby("customer_state", as_index=False)["is_delayed"]
    .mean()
    .sort_values("is_delayed", ascending=False)
)

plt.figure(figsize=(10, 4))
sns.barplot(data=state_summary, x="customer_state", y="is_delayed", color="#2b5c8f")
plt.ylabel("Delay Rate")
plt.xlabel("Customer State")
plt.title("Delivery Delay Rate Across Top 15 Brazilian States")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Interactive SHAP Dependence Plot (Distance vs. Delay Risk)

# %%
bundle = joblib.load(ROOT_DIR / "models/delay_predictor.joblib")
test_sample = df[df["purchase_ts"] >= "2018-06-15"].sample(1500, random_state=42)
X_t = pd.DataFrame(
    bundle["preprocessor"].transform(test_sample[bundle["feature_cols"]]),
    columns=bundle["feature_names"],
)

explainer = shap.TreeExplainer(bundle["model"])
shap_values = explainer(X_t)

shap.plots.scatter(shap_values[:, "haversine_km"], color=shap_values[:, "promised_delivery_days"])
# %%

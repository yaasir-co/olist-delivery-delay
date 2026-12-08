# Multi-Table Delivery Delay Predictor (Olist E-Commerce)

End-to-end machine learning pipeline predicting late e-commerce deliveries across 9 relational Olist tables (~96,478 delivered orders) using DuckDB, XGBoost, and SHAP.

## Architecture
- sql/build_features.sql & src/build_dataset.py: Pre-aggregates 1-to-many order items, payments, reviews, and geolocation prefixes in DuckDB to prevent cartesian duplication, computing Haversine distance, freight-to-price ratios, basket weight/volume, and promised delivery windows.
- src/train.py: Trains a histogram-based XGBClassifier on a strict chronological split (train < May 2018, val May to mid-June 2018, test >= mid-June 2018), tunes the F1 decision threshold on validation data, and exports global/local SHAP plots.
- src/predict.py: Scores holdout orders and outputs each order's delay probability alongside its top 3 SHAP risk drivers.
- notebooks/eda_and_shap.py: Interactive VS Code Jupyter analysis linking delivery delays to customer review score drops and regional bottlenecks.

## Quickstart
1. python -m venv .venv
2. .venv\Scripts\Activate.ps1
3. pip install -r requirements.txt
4. python src/build_dataset.py
5. python src/train.py
6. python src/predict.py

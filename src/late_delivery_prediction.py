"""
late_delivery_prediction.py
------------------------------
The reference project's task type is purely descriptive/exploratory.
This script goes a step further: trains a classifier to predict
Late_delivery_risk *before* the order ships, using only information
that is genuinely known at order time (no post-delivery leakage --
Delivery Status and actual shipping days are excluded).

This turns the analysis from "what happened" into "what's likely to
happen next", which is what makes it useful operationally -- flagging
high-risk orders for expediting before they're late.

Run (after data_preprocessing.py has built the clean CSV):
    python src/late_delivery_prediction.py
"""

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_preprocessing import load_clean_data

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

# Features known at order time (before shipping actually happens).
# Deliberately excludes shipping_delay_days, Order Status, and any
# other post-delivery-outcome column to avoid leakage.
FEATURE_COLS = [
    "Type", "Days for shipment (scheduled)", "Benefit per order",
    "Sales per customer", "Category Id", "Customer Segment",
    "Department Id", "Latitude", "Longitude", "Market",
    "Order Item Discount", "Order Item Discount Rate",
    "Order Item Product Price", "Order Item Profit Ratio",
    "Order Item Quantity", "Sales", "Order Item Total",
    "Order Region", "Shipping Mode", "order_weekday",
]
CATEGORICAL_COLS = ["Type", "Customer Segment", "Market", "Order Region", "Shipping Mode", "order_weekday"]
TARGET_COL = "Late_delivery_risk"


def build_features(df: pd.DataFrame):
    df = df[FEATURE_COLS + [TARGET_COL]].dropna().copy()

    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    y = df[TARGET_COL].values
    X = df.drop(columns=[TARGET_COL])
    feature_names = X.columns.tolist()

    return X.values.astype(float), y, feature_names, encoders


def main():
    df = load_clean_data()
    X, y, feature_names, encoders = build_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = XGBClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="logloss", random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, target_names=["On Time", "Late"])
    cm = confusion_matrix(y_test, y_pred)

    print("=== Late Delivery Risk Prediction (XGBoost) ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1-score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")
    print(report)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "late_delivery_prediction_report.txt"), "w") as f:
        f.write(f"Accuracy: {acc:.4f}\nF1-score: {f1:.4f}\nROC-AUC: {auc:.4f}\n\n{report}")

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["On Time", "Late"]); ax.set_yticklabels(["On Time", "Late"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title("Late Delivery Risk - Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "late_delivery_confusion_matrix.png"), dpi=150)
    plt.close(fig)

    # Feature importance plot
    importances = np.array(model.feature_importances_)
    order = importances.argsort()[::-1][:15]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([feature_names[i] for i in order][::-1], importances[order][::-1], color="#4C72B0")
    ax.set_title("Top 15 Features Driving Late Delivery Risk")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "late_delivery_feature_importance.png"), dpi=150)
    plt.close(fig)

    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "late_delivery_model.pkl"), "wb") as f:
        pickle.dump({"model": model, "scaler": scaler, "encoders": encoders,
                     "feature_names": feature_names}, f)
    print(f"\nModel saved to {MODEL_DIR}/late_delivery_model.pkl")


if __name__ == "__main__":
    main()

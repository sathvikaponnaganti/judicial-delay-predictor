"""
Trains two models on the real cleaned case data:
1. Regression (XGBoost) - predicts exact duration_months (decided cases only)
2. Binary Classification (Random Forest) - predicts is_delayed (>=3yr)
   Uses ALL cases (including pending) to avoid survivorship/censoring bias -
   a pending case open 3+ years IS already delayed, even if not yet closed.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, r2_score,
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)
import xgboost as xgb
import joblib

FEATURE_COLS = [
    "state_code", "dist_code", "court_no", "judge_position",
    "female_defendant", "female_adv_def", "female_adv_pet",
    "type_name", "purpose_name",
    "filing_month", "filing_is_monsoon",
]

CATEGORICAL_COLS = ["state_code", "dist_code", "court_no", "judge_position"]


def prepare_features(df):
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    binary_numeric_cols = ["female_defendant", "female_adv_def", "female_adv_pet"]
    for col in binary_numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(-9999)

    return df, encoders


def main():
    print("Loading cleaned data...")
    df = pd.read_csv("../data/cleaned_cases.csv")

    # CLASSIFICATION: use ALL cases (pending cases open 3+ yrs count as delayed)
    df_all, encoders = prepare_features(df.copy())
    X_clf = df_all[FEATURE_COLS]
    y_clf = df_all["is_delayed"]

    # REGRESSION: only decided cases (pending cases have no final duration)
    decided = df[df["is_pending"] == 0].copy()
    decided_encoded, _ = prepare_features(decided)
    X_reg = decided_encoded[FEATURE_COLS]
    y_reg = decided_encoded["duration_months"]


    print(f"Classification: using {len(df_all)} total cases")
    print(f"Regression: using {len(decided_encoded)} decided cases")
    print("\nis_delayed value counts (all cases):")
    print(y_clf.value_counts())

    X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )
    X_train_clf, X_test_clf, y_clf_train, y_clf_test = train_test_split(
        X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )

    print("\n=== Training Regression Model ===")
    reg_model = xgb.XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42)
    reg_model.fit(X_train_reg, y_reg_train)
    y_reg_pred = reg_model.predict(X_test_reg)
    print(f"MAE: {mean_absolute_error(y_reg_test, y_reg_pred):.2f} months")
    print(f"R2 score: {r2_score(y_reg_test, y_reg_pred):.3f}")

    print("\n=== Training Classifier (benchmark vs paper's 80-84%) ===")
    clf_model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    clf_model.fit(X_train_clf, y_clf_train)
    y_clf_pred = clf_model.predict(X_test_clf)

    acc = accuracy_score(y_clf_test, y_clf_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_clf_test, y_clf_pred, average="weighted")
    print(f"Accuracy: {acc:.3f}  (paper's benchmark: 0.80-0.84)")
    print(f"Precision: {prec:.3f}, Recall: {rec:.3f}, F1: {f1:.3f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_clf_test, y_clf_pred))

    print("\n=== Feature Importance ===")
    importances = pd.Series(clf_model.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
    print(importances)

    joblib.dump(reg_model, "reg_model.joblib")
    joblib.dump(clf_model, "clf_model.joblib")
    joblib.dump(encoders, "encoders.joblib")
    X_test_clf.to_csv("../data/X_test.csv", index=False)

    print("\nModels saved successfully.")


if __name__ == "__main__":
    main()
    
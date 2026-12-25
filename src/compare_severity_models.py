
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    mean_absolute_error,
    r2_score,
)
import xgboost as xgb


DATA_PATH = "data/cleaned_cases_with_acts.csv"

BASE_FEATURES = [
    "state_code",
    "dist_code",
    "court_no",
    "judge_position",
    "female_defendant",
    "female_adv_def",
    "female_adv_pet",
    "type_name",
    "purpose_name",
    "filing_month",
    "filing_is_monsoon",
]

LEGAL_FEATURES = [
    "is_criminal",
    "number_sections_ipc",
    "acts_features_missing",
]

CAT_COLS = [
    "state_code",
    "dist_code",
    "court_no",
    "judge_position",
]


def prepare_data(df):
    df = df.copy()

    for col in CAT_COLS:
        df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    for col in [
        "female_defendant",
        "female_adv_def",
        "female_adv_pet",
    ]:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        ).fillna(-9999)

    df["acts_features_missing"] = (
        df["is_criminal"].isna()
        | df["number_sections_ipc"].isna()
    ).astype(int)

    df["is_criminal"] = pd.to_numeric(
        df["is_criminal"], errors="coerce"
    ).fillna(0)

    df["number_sections_ipc"] = pd.to_numeric(
        df["number_sections_ipc"], errors="coerce"
    ).fillna(0)

    return df


def evaluate_classifier(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, average="weighted", zero_division=0
    )

    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def evaluate_regressor(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    return {
        "MAE (months)": mean_absolute_error(y_test, pred),
        "R2": r2_score(y_test, pred),
    }


def main():
    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH)
    df = prepare_data(df)

    results = []

    # Classification uses all cases.
    y_clf = df["is_delayed"]

    for label, cols in [
        ("Without legal features", BASE_FEATURES),
        ("With legal features", BASE_FEATURES + LEGAL_FEATURES),
    ]:
        print(f"\nEvaluating classifier: {label}")
        metrics = evaluate_classifier(df[cols], y_clf)
        results.append({
            "Model": "Random Forest",
            "Feature Set": label,
            **metrics,
        })

    # Regression uses decided cases only.
    decided = df[df["is_pending"] == 0].copy()
    y_reg = decided["duration_months"]

    for label, cols in [
        ("Without legal features", BASE_FEATURES),
        ("With legal features", BASE_FEATURES + LEGAL_FEATURES),
    ]:
        print(f"\nEvaluating regressor: {label}")
        metrics = evaluate_regressor(decided[cols], y_reg)
        results.append({
            "Model": "XGBoost",
            "Feature Set": label,
            **metrics,
        })

    results_df = pd.DataFrame(results)
    print("\n=== BEFORE-AND-AFTER COMPARISON ===")
    print(results_df.round(4).to_string(index=False))

    results_df.to_csv(
        "data/severity_model_comparison.csv",
        index=False,
    )
    print("\nSaved: data/severity_model_comparison.csv")


if __name__ == "__main__":
    main()

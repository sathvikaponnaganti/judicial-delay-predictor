"""
Flask backend for the Judicial Case Delay Predictor.
Wired to REAL trained models.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
import os
import sys

sys.path.append(os.path.dirname(__file__))
from explain import load_explainer, explain_prediction

from train_model_with_acts import FEATURE_COLS, CATEGORICAL_COLS


app = Flask(__name__)
CORS(app)

MODEL_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(os.path.dirname(MODEL_DIR), "data")

print("Loading models...")
reg_model = joblib.load(os.path.join(MODEL_DIR, "reg_model_with_acts.joblib"))
clf_model, clf_explainer = load_explainer(
    os.path.join(MODEL_DIR, "clf_model_with_acts.joblib")
)
encoders = joblib.load(
    os.path.join(MODEL_DIR, "encoders_with_acts.joblib")
)

print("Loading cleaned data for dropdowns/backlog stats (this may take a moment)...")
df_all = pd.read_csv(os.path.join(DATA_DIR, "cleaned_cases_with_acts.csv"))

type_key = pd.read_csv(os.path.join(DATA_DIR, "type_name_key.csv"))
type_key_2018 = type_key[type_key["year"] == 2018][["type_name", "type_name_s"]].drop_duplicates()
TYPE_CODE_TO_LABEL = dict(zip(type_key_2018["type_name"], type_key_2018["type_name_s"]))
TYPE_LABEL_TO_CODE = {v: k for k, v in TYPE_CODE_TO_LABEL.items()}

district_key = pd.read_csv(os.path.join(DATA_DIR, "cases_district_key.csv"))

district_key = district_key[
    ["state_code", "dist_code", "district_name"]
].dropna(subset=["district_name"])

DISTRICT_CODE_TO_LABEL = {
    (row["state_code"], row["dist_code"]): row["district_name"]
    for _, row in district_key.drop_duplicates(
        subset=["state_code", "dist_code"]
    ).iterrows()
}

STATE_CODE_TO_LABEL = {2: "Andhra Pradesh", 3: "Karnataka", 29: "Telangana"}

print("Backend ready.")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "cases_loaded": len(df_all)})


@app.route("/api/districts", methods=["GET"])
def get_dropdown_options():

    state_code = request.args.get("state_code", type=int)

    if state_code is not None:
        state_districts = district_key[
            district_key["state_code"] == state_code
        ].drop_duplicates(subset=["dist_code"])

        districts = [
            {
                "code": int(row["dist_code"]),
                "label": row["district_name"]
            }
            for _, row in state_districts.iterrows()
        ]

    else:
        districts = []

    return jsonify({
        "states": [
            {"code": k, "label": v}
            for k, v in STATE_CODE_TO_LABEL.items()
        ],

        "districts": districts,

        "case_types": sorted(TYPE_LABEL_TO_CODE.keys()),

        "judge_positions": sorted(
            df_all["judge_position"]
            .dropna()
            .unique()
            .tolist()
        ),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json()
    
    type_label = payload.get("type_name_label", "")
    type_code = TYPE_LABEL_TO_CODE.get(type_label, -1)
    filing_month = int(payload.get("filing_month", 1))

    row = {
        "state_code": payload.get("state_code", 2),
        "dist_code": payload.get("dist_code", "Not Available"),
        "court_no": payload.get("court_no", "Not Available"),
        "judge_position": payload.get("judge_position", "Not Available"),
        "female_defendant": payload.get("female_defendant", 0),
        "female_adv_def": payload.get("female_adv_def", 0),
        "female_adv_pet": payload.get("female_adv_pet", 0),
        "type_name": type_code,
        "purpose_name": payload.get("purpose_name", -1),
        "filing_month": filing_month,
        "filing_is_monsoon": 1 if filing_month in [6, 7, 8, 9] else 0,

        # Legal/case-structure features
        # No acts/sections are entered in the current prediction form,
        # so mark them as unavailable rather than pretending they are known.
        "is_criminal": 0,
        "number_sections_ipc": 0,
        "acts_features_missing": 1,
    }
    X = pd.DataFrame([row])

    for col in CATEGORICAL_COLS:
        le = encoders[col]
        val = str(X.loc[0, col])
        if val in le.classes_:
            X[col] = le.transform([val])
        else:
            X[col] = le.transform(["Not Available"]) if "Not Available" in le.classes_ else 0

    
    
# Ensure the input matches the trained model's features
    for col in FEATURE_COLS:
       if col not in X.columns:
          X[col] = 0

    X = X[FEATURE_COLS]


    predicted_months = float(reg_model.predict(X)[0])
    pred_class, proba, explanation, shap_dict = explain_prediction(clf_explainer, clf_model, X, FEATURE_COLS)

    # Enrich explanation with real comparative numbers
    state_code_val = row["state_code"]
    dist_code_val = row["dist_code"]

    state_avg = df_all[df_all["state_code"] == state_code_val]["duration_months"].mean()
    overall_avg = df_all["duration_months"].mean()

    dist_data = df_all[(df_all["state_code"] == state_code_val) & (df_all["dist_code"] == dist_code_val)]
    dist_avg = dist_data["duration_months"].mean() if len(dist_data) > 0 else None

    comparative_lines = []
    state_name = STATE_CODE_TO_LABEL.get(state_code_val, "this state")
    comparative_lines.append(
        f"Cases in {state_name} average {state_avg:.0f} months, compared to the overall average of {overall_avg:.0f} months across all three states."
    )
    if dist_avg is not None:
        dist_label = DISTRICT_CODE_TO_LABEL.get((state_code_val, dist_code_val), f"District {dist_code_val}")
        comparative_lines.append(
            f"Specifically in {dist_label}, cases average {dist_avg:.0f} months."
        )

    explanation_enriched = explanation + "\n\nComparative context:\n- " + "\n- ".join(comparative_lines)

    return jsonify({
        "predicted_duration_months": round(predicted_months, 1),
        "predicted_duration_years": round(predicted_months / 12, 2),
        "is_likely_delayed": bool(pred_class),
        "delay_probability": round(float(proba), 3),
        "explanation": explanation_enriched,
    })


@app.route("/api/backlog", methods=["GET"])
def backlog():
    state_filter = request.args.get("state_code")
    data = df_all if not state_filter else df_all[df_all["state_code"] == int(state_filter)]

    by_state = (
        data.groupby("state_code")
        .agg(avg_duration_months=("duration_months", "mean"),
             case_count=("ddl_case_id", "count"),
             pending_count=("is_pending", "sum"))
        .reset_index()
    )
    by_state["state_label"] = by_state["state_code"].map(STATE_CODE_TO_LABEL)
    by_state["avg_duration_months"] = by_state["avg_duration_months"].round(1)

    by_district = (
        data.groupby(["state_code", "dist_code"])
        .agg(avg_duration_months=("duration_months", "mean"),
             case_count=("ddl_case_id", "count"))
        .reset_index()
    )
    by_district["avg_duration_months"] = by_district["avg_duration_months"].round(1)
    by_district["district_label"] = by_district.apply(
        lambda row: DISTRICT_CODE_TO_LABEL.get((row["state_code"], row["dist_code"]), f"District {row['dist_code']}"),
        axis=1
    )

    return jsonify({
        "by_state": by_state.to_dict(orient="records"),
        "by_district": by_district.to_dict(orient="records"),
    })



if __name__ == "__main__":
    app.run(debug=False, port=5000)
    
import os, sys, json
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, roc_auc_score,
                             mean_absolute_error, mean_squared_error, r2_score)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
YEARS = [2014, 2015, 2016, 2017]
TEST_YEAR = 2017
CAP = int(sys.argv[1]) if len(sys.argv) > 1 else 700_000   # rows kept per year for modelling

CAT = ["state_code", "district_label", "court_label", "judge_position", "type_label"]
GENDER = ["female_defendant", "female_adv_def", "female_adv_pet"]
TIMEF = ["filing_month", "filing_is_monsoon"]
SEV = ["is_criminal", "number_sections_ipc", "non_bailable", "acts_missing"]

# ---------- key files ----------
tk = pd.read_csv(f"{DATA}/type_name_key.csv")
tk["type_name"] = pd.to_numeric(tk["type_name"], errors="coerce")
tk = tk.dropna(subset=["type_name"]).copy()
tk["type_name"] = tk["type_name"].astype(int)
tk["type_label"] = tk["type_name_s"].astype(str).str.strip().str.lower()
tk = tk.drop_duplicates(["year", "type_name"])[["year", "type_name", "type_label"]]

dk = pd.read_csv(f"{DATA}/cases_district_key.csv")[["year", "state_code", "dist_code", "district_name"]]
dk = dk.dropna(subset=["district_name"]).drop_duplicates(["year", "state_code", "dist_code"]).copy()
dk["dname"] = dk["district_name"].astype(str).str.strip().str.lower()
dk = dk[["year", "state_code", "dist_code", "dname"]]
dk_any = (dk.groupby(["state_code", "dist_code"])["dname"]
            .agg(lambda x: x.value_counts().index[0]).reset_index()
            .rename(columns={"dname": "dname_any"}))

acts = pd.read_csv(f"{DATA}/acts_case_features_multi.csv").set_index("ddl_case_id")

# ---------- load and prepare each year ----------
frames, state_year, dist_parts = [], [], []
for y in YEARS:
    p = f"{DATA}/clean_{y}.csv"
    if not os.path.exists(p):
        print("MISSING", p); continue
    d = pd.read_csv(p, low_memory=False)
    for c in ["year", "state_code", "dist_code"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-1).astype(int)
    d["type_name"] = pd.to_numeric(d["type_name"], errors="coerce").fillna(-1).astype(int)
    d = d.merge(tk, on=["year", "type_name"], how="left").merge(dk, on=["year", "state_code", "dist_code"], how="left")
    d["type_label"] = d["type_label"].fillna("unknown")
    d = d.merge(dk_any, on=["state_code", "dist_code"], how="left")
    d["dname"] = d["dname"].fillna(d["dname_any"])
    d["dname"] = d["dname"].fillna("code" + d["dist_code"].astype(str))
    d["district_label"] = d["state_code"].astype(str) + "_" + d["dname"]
    d["court_label"] = d["district_label"] + "|" + d["court_no"].astype(str)
    d["judge_position"] = d["judge_position"].fillna("na").astype(str).str.lower()
    for c in GENDER:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-9999).astype(int)
    d = d.join(acts, on="ddl_case_id")
    d["acts_missing"] = d["is_criminal"].isna().astype(int)
    for c in ["is_criminal", "number_sections_ipc", "non_bailable"]:
        d[c] = d[c].fillna(0).astype(int)

    g = d.groupby("state_code").agg(cases=("ddl_case_id", "size"), pending=("is_pending", "sum"),
                                    delayed=("delayed_24m", "sum")).reset_index()
    g["year"] = y; state_year.append(g)
    gd = d.groupby(["state_code", "district_label"]).agg(cases=("ddl_case_id", "size"),
                                                         pending=("is_pending", "sum"),
                                                         delayed=("delayed_24m", "sum")).reset_index()
    rd = d[d.is_pending == 0].groupby(["state_code", "district_label"]).agg(
        res_n=("duration_months", "size"), res_sum=("duration_months", "sum")).reset_index()
    dist_parts.append(gd.merge(rd, on=["state_code", "district_label"], how="left"))

    keep = ["year", "ddl_case_id", "is_pending", "duration_months", "delayed_24m"] + CAT + GENDER + TIMEF + SEV
    if len(d) > CAP:
        d = d.sample(CAP, random_state=42)
    frames.append(d[keep])
    print(f"{y}: {len(d):,} rows kept for modelling")

# ---------- backlog tables for the dashboard ----------
sy = pd.concat(state_year)
sy["pending_share"] = (sy["pending"] / sy["cases"]).round(4)
sy["delayed_share"] = (sy["delayed"] / sy["cases"]).round(4)
sy.to_csv(f"{DATA}/backlog_state_year.csv", index=False)
dist = pd.concat(dist_parts).groupby(["state_code", "district_label"], as_index=False).sum(numeric_only=True)
dist["pending_share"] = (dist["pending"] / dist["cases"]).round(4)
dist["delayed_share"] = (dist["delayed"] / dist["cases"]).round(4)
dist["mean_resolved_months"] = (dist["res_sum"] / dist["res_n"]).round(2)
dist["district_name"] = dist["district_label"].str.split("_", n=1).str[1]
dist.drop(columns=["res_sum"]).to_csv(f"{DATA}/backlog_district.csv", index=False)

data = pd.concat(frames, ignore_index=True)
train = data[data.year < TEST_YEAR]
test = data[data.year == TEST_YEAR]
if train.empty or test.empty:
    raise SystemExit("Need clean_2014..clean_2016 for training and clean_2017 for testing.")
print(f"\ntrain {len(train):,} | test {len(test):,} | delayed share test {test.delayed_24m.mean():.3f}")

def make_maps(df):
    return {c: pd.Index(df[c].astype(str).unique()) for c in CAT}

def encode(df, maps, feats):
    out = {}
    for c in feats:
        if c in CAT:
            out[c] = pd.Categorical(df[c].astype(str), categories=maps[c]).codes.astype("int32")
        else:
            out[c] = df[c].to_numpy()
    return pd.DataFrame(out, index=df.index)

def new_rf():
    return RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                                  class_weight="balanced", n_jobs=-1, random_state=42)

BASE = CAT + GENDER + TIMEF
V1 = BASE
V2 = BASE + SEV
V3 = [c for c in V2 if c not in GENDER]
V4 = [c for c in V3 if c not in ("court_label", "judge_position")]
maps = make_maps(train)
majority = max(test.delayed_24m.mean(), 1 - test.delayed_24m.mean())

rows = []
for name, feats in [("1 base (with gender)", V1), ("2 + severity (with gender)", V2),
                    ("3 + severity, no gender", V3),
                    ("4 form-matched (no court, judge, gender) [deployed]", V4)]:
    rf = new_rf().fit(encode(train, maps, feats), train["delayed_24m"])
    Xte = encode(test, maps, feats)
    pred = rf.predict(Xte); proba = rf.predict_proba(Xte)[:, 1]
    p, r, f, _ = precision_recall_fscore_support(test["delayed_24m"], pred, average="weighted")
    pp, pr, pf, _ = precision_recall_fscore_support(test["delayed_24m"], pred, average="binary")
    rows.append({"variant": name, "accuracy": round(accuracy_score(test["delayed_24m"], pred), 4),
                 "f1_weighted": round(f, 4), "auc": round(roc_auc_score(test["delayed_24m"], proba), 4),
                 "delayed_precision": round(pp, 4), "delayed_recall": round(pr, 4),
                 "delayed_f1": round(pf, 4), "majority_baseline": round(majority, 4)})
    print(rows[-1])
clf_table = pd.DataFrame(rows)

# ---------- duration regression: on-time cases (resolved within 24 months) ----------
# Longer durations are right-censored differently in each filing year, so one regressor over
# all resolved cases is not comparable across years. Following the base study (Model-2a),
# the duration model covers cases resolved within 24 months.
rtr = train[(train.is_pending == 0) & (train.duration_months < 24)]
rte = test[(test.is_pending == 0) & (test.duration_months < 24)]
def new_xgb():
    return xgb.XGBRegressor(n_estimators=300, max_depth=8, learning_rate=0.1, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=42)
Xr_tr, Xr_te = encode(rtr, maps, V4), encode(rte, maps, V4)
y_tr, y_te = rtr["duration_months"].to_numpy(), rte["duration_months"].to_numpy()
raw_model = new_xgb().fit(Xr_tr, y_tr)
log_model = new_xgb().fit(Xr_tr, np.log1p(y_tr))
p_raw = np.clip(raw_model.predict(Xr_te), 0, 24)
p_log = np.clip(np.expm1(log_model.predict(Xr_te)), 0, 24)
def m(pred):
    return {"mae": round(float(mean_absolute_error(y_te, pred)), 3),
            "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 3),
            "r2": round(float(r2_score(y_te, pred)), 3)}
base = np.full(len(y_te), np.median(y_tr))
reg_metrics = {"raw_target": m(p_raw), "log_target": m(p_log),
               "median_baseline_mae": round(float(mean_absolute_error(y_te, base)), 3),
               "n_test": int(len(y_te))}
USE_LOG = reg_metrics["log_target"]["mae"] < reg_metrics["raw_target"]["mae"]
reg_metrics["deployed_target"] = "log1p" if USE_LOG else "raw"
print("\nregression (on-time cases):", reg_metrics)

# ---------- refit the deployed models on all years ----------
full = data.sample(min(len(data), 2_000_000), random_state=42)
maps_all = make_maps(full)
rf_final = new_rf().fit(encode(full, maps_all, V4), full["delayed_24m"])
fres = full[(full.is_pending == 0) & (full.duration_months < 24)]
y_full = fres["duration_months"].to_numpy()
reg_final = new_xgb().fit(encode(fres, maps_all, V4), np.log1p(y_full) if USE_LOG else y_full)
imp = pd.Series(rf_final.feature_importances_, index=V4).sort_values(ascending=False)
imp.to_csv(f"{DATA}/final_importance.csv", header=["importance"])

joblib.dump(rf_final, os.path.join(HERE, "clf_final.joblib"))
joblib.dump(reg_final, os.path.join(HERE, "reg_final.joblib"))
joblib.dump({"maps": maps_all, "features": V4, "cat": CAT, "log_target": bool(USE_LOG)}, os.path.join(HERE, "enc_final.joblib"))
clf_table.to_csv(f"{DATA}/final_classifier_results.csv", index=False)
json.dump(reg_metrics, open(f"{DATA}/final_regression_results.json", "w"), indent=2)

print("\n", clf_table.to_string(index=False))
print("\nFeature importance (deployed model):\n", imp.round(4).to_string())
print("\nSaved models to src/ and result tables to data/.")

import json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, recall_score, precision_score

DATA = "data"
YEARS = [2014, 2015, 2016, 2017]
CAP = 700000
COLS = ["ddl_case_id", "state_code", "dist_code", "type_name", "delayed_24m", "filing_month", "filing_is_monsoon"]

enc = joblib.load("src/enc_final.joblib")
MAPS, FEATURES, CAT = enc["maps"], enc["features"], set(enc["cat"])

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
dk_any = (dk.groupby(["state_code", "dist_code"])["dname"].agg(lambda x: x.value_counts().index[0])
            .reset_index().rename(columns={"dname": "dname_any"}))
acts = pd.read_csv(f"{DATA}/acts_case_features_multi.csv").set_index("ddl_case_id")

frames = {}
for y in YEARS:
    d = pd.read_csv(f"{DATA}/clean_{y}.csv", usecols=COLS, low_memory=False)
    d["year"] = y
    for c in ["state_code", "dist_code"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-1).astype(int)
    d["type_name"] = pd.to_numeric(d["type_name"], errors="coerce").fillna(-1).astype(int)
    d = d.merge(tk, on=["year", "type_name"], how="left").merge(dk, on=["year", "state_code", "dist_code"], how="left")
    d = d.merge(dk_any, on=["state_code", "dist_code"], how="left")
    d["type_label"] = d["type_label"].fillna("unknown")
    d["dname"] = d["dname"].fillna(d["dname_any"]).fillna("code" + d["dist_code"].astype(str))
    d["district_label"] = d["state_code"].astype(str) + "_" + d["dname"]
    d = d.join(acts, on="ddl_case_id")
    d["acts_missing"] = d["is_criminal"].isna().astype(int)
    for c in ["is_criminal", "number_sections_ipc", "non_bailable"]:
        d[c] = d[c].fillna(0).astype(int)
    frames[y] = d.sample(min(CAP, len(d)), random_state=42)
    print(y, "loaded", len(frames[y]))

def encode(df):
    out = {}
    for f in FEATURES:
        out[f] = pd.Categorical(df[f].astype(str), categories=MAPS[f]).codes if f in CAT else df[f].to_numpy()
    return pd.DataFrame(out)

train = pd.concat([frames[2014], frames[2015], frames[2016]])
y17 = frames[2017].sample(frac=1, random_state=7)
half = len(y17) // 2
calib, test = y17.iloc[:half], y17.iloc[half:]

rf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                            class_weight="balanced", n_jobs=-1, random_state=42).fit(encode(train), train["delayed_24m"])
s_cal = rf.predict_proba(encode(calib))[:, 1]
s_test = rf.predict_proba(encode(test))[:, 1]
y_cal, y_test = calib["delayed_24m"].to_numpy(), test["delayed_24m"].to_numpy()
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_cal, y_cal)
p_test = iso.predict(s_test)
base = float(y_test.mean())

res = {"train_cases": int(len(train)), "calibration_cases": int(len(calib)), "test_cases": int(len(test)),
       "test_delayed_share": round(base, 4), "auc": round(float(roc_auc_score(y_test, s_test)), 4),
       "brier_calibrated": round(float(brier_score_loss(y_test, p_test)), 4),
       "brier_base_rate": round(float(brier_score_loss(y_test, np.full(len(y_test), base))), 4)}
pred = (p_test >= 0.5).astype(int)
res.update({"accuracy_at_0_5": round(float(accuracy_score(y_test, pred)), 4),
            "recall_at_0_5": round(float(recall_score(y_test, pred)), 4),
            "precision_at_0_5": round(float(precision_score(y_test, pred, zero_division=0)), 4)})
print(json.dumps(res, indent=2))

df = pd.DataFrame({"score": s_test, "prob": p_test, "y": y_test})
df["decile"] = pd.qcut(df["score"].rank(method="first"), 10, labels=False) + 1
g = df.groupby("decile").agg(cases=("y", "size"), delayed_rate=("y", "mean"), mean_calibrated=("prob", "mean"))
g["lift"] = g["delayed_rate"] / base
print("\nDecile 10 = highest-risk 10%")
print(g.sort_index(ascending=False).round(3))
print("\nBands on the test half (calibrated probability):")
for name, lo, hi in [("Lower   (< 25%)", 0, .25), ("Moderate (25-50%)", .25, .5), ("Higher  (>= 50%)", .5, 1.01)]:
    m = (p_test >= lo) & (p_test < hi)
    print(f"{name}: {int(m.sum()):>7,} cases, {y_test[m].mean() if m.sum() else float('nan'):.3f} actually delayed")

joblib.dump(rf, "src/clf_cal.joblib", compress=3)
joblib.dump(iso, "src/iso_cal.joblib")
json.dump(res, open(f"{DATA}/calibration_results.json", "w"), indent=2)
g.to_csv(f"{DATA}/lift_table.csv")
print("\nSaved src/clf_cal.joblib, src/iso_cal.joblib, data/calibration_results.json, data/lift_table.csv")

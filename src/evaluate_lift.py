import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, brier_score_loss, accuracy_score, recall_score,
                             precision_score, balanced_accuracy_score)

DATA = "data"
YEARS = [2014, 2015, 2016, 2017]
CAP = 400000
COLS = ["ddl_case_id", "state_code", "dist_code", "type_name", "delayed_24m", "filing_month", "filing_is_monsoon"]
CATF = ["state_code", "district_label", "type_label"]
NUM = ["filing_month", "filing_is_monsoon", "is_criminal", "number_sections_ipc", "non_bailable", "acts_missing"]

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
    print(y, "loaded")

train = pd.concat([frames[2014], frames[2015]])
cal, test = frames[2016], frames[2017]
maps = {c: pd.Index(train[c].astype(str).unique()) for c in CATF}
def enc(df):
    out = {c: pd.Categorical(df[c].astype(str), categories=maps[c]).codes for c in CATF}
    for c in NUM: out[c] = df[c].to_numpy()
    return pd.DataFrame(out)

rf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                            class_weight="balanced", n_jobs=-1, random_state=42).fit(enc(train), train["delayed_24m"])
s_cal = rf.predict_proba(enc(cal))[:, 1]
s_test = rf.predict_proba(enc(test))[:, 1]
y_cal, y_test = cal["delayed_24m"].to_numpy(), test["delayed_24m"].to_numpy()
base = y_test.mean()

iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s_cal, y_cal)
p_test = iso.predict(s_test)

print(f"\nTest year 2017: delayed share {base:.3f}")
print(f"AUC {roc_auc_score(y_test, s_test):.4f}")
print(f"Brier score: raw {brier_score_loss(y_test, s_test):.4f} | calibrated {brier_score_loss(y_test, p_test):.4f} | always-base-rate {brier_score_loss(y_test, np.full(len(y_test), base)):.4f}")

def best_threshold(scores, y, metric):
    ts = np.linspace(0.05, 0.95, 91)
    vals = [metric(y, (scores >= t).astype(int)) for t in ts]
    return ts[int(np.argmax(vals))]
for name, metric in [("accuracy", accuracy_score), ("balanced accuracy", balanced_accuracy_score)]:
    t = best_threshold(s_cal, y_cal, metric)
    pred = (s_test >= t).astype(int)
    print(f"\nThreshold picked on 2016 for {name}: {t:.2f} -> on 2017: accuracy {accuracy_score(y_test, pred):.3f}, "
          f"balanced accuracy {balanced_accuracy_score(y_test, pred):.3f}, recall {recall_score(y_test, pred):.3f}, "
          f"precision {precision_score(y_test, pred, zero_division=0):.3f}")

df = pd.DataFrame({"score": s_test, "prob": p_test, "y": y_test})
df["decile"] = pd.qcut(df["score"].rank(method="first"), 10, labels=False) + 1
g = df.groupby("decile").agg(cases=("y", "size"), delayed_rate=("y", "mean"), mean_calibrated=("prob", "mean")).sort_index(ascending=False)
g["lift"] = g["delayed_rate"] / base
print("\nDecile 10 = highest-risk 10% of cases")
print(g.round(3))
top = df[df["decile"] >= 9]
print(f"\nTop 20% highest-risk cases: {top['y'].mean():.3f} delayed ({top['y'].mean()/base:.2f}x the base rate)")
bot = df[df["decile"] <= 2]
print(f"Bottom 20% lowest-risk cases: {bot['y'].mean():.3f} delayed")
g.to_csv(f"{DATA}/lift_table.csv")

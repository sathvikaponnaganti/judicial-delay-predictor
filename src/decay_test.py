import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

DATA = "data"
YEARS = [2014, 2015, 2016, 2017]
CAP = 300000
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

frames, shares = {}, {}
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
    shares[y] = d.groupby("district_label").agg(n=("delayed_24m", "size"), s=("delayed_24m", "mean"))
    d = d.join(acts, on="ddl_case_id")
    d["acts_missing"] = d["is_criminal"].isna().astype(int)
    for c in ["is_criminal", "number_sections_ipc", "non_bailable"]:
        d[c] = d[c].fillna(0).astype(int)
    frames[y] = d.sample(min(CAP, len(d)), random_state=42)
    print(y, "loaded", len(d))

def enc(df, maps):
    out = {}
    for c in CATF:
        out[c] = pd.Categorical(df[c].astype(str), categories=maps[c]).codes
    for c in NUM:
        out[c] = df[c].to_numpy()
    return pd.DataFrame(out)

rows = []
for ty in [2014, 2015, 2016]:
    tr = frames[ty]
    maps = {c: pd.Index(tr[c].astype(str).unique()) for c in CATF}
    rf = RandomForestClassifier(n_estimators=100, max_depth=12, min_samples_leaf=20,
                                class_weight="balanced", n_jobs=-1, random_state=42).fit(enc(tr, maps), tr["delayed_24m"])
    for sy in YEARS:
        if sy > ty:
            te = frames[sy]
            auc = roc_auc_score(te["delayed_24m"], rf.predict_proba(enc(te, maps))[:, 1])
            rows.append({"train_year": ty, "test_year": sy, "gap_years": sy - ty, "auc": round(auc, 4)})
res = pd.DataFrame(rows)
res.to_csv(f"{DATA}/decay_results.csv", index=False)
print("\nAUC by training year (rows) and test year (columns):")
print(res.pivot(index="train_year", columns="test_year", values="auc"))
print("\nMean AUC by gap between training and test year:")
print(res.groupby("gap_years")["auc"].mean().round(4))

common = sorted(set.intersection(*[set(shares[y].index[shares[y]["n"] >= 1000]) for y in YEARS]))
print("\ndistricts with 1,000+ cases in every year:", len(common))
for a, b in [(2014, 2015), (2014, 2016), (2014, 2017), (2016, 2017)]:
    rho = spearmanr(shares[a].loc[common, "s"], shares[b].loc[common, "s"])[0]
    print(f"district delayed-share rank correlation {a} vs {b}: {rho:.3f}")

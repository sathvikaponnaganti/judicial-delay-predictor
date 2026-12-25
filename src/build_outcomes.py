import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
YEARS = [2014, 2015, 2016, 2017]
COLS = ["ddl_case_id", "state_code", "dist_code", "type_name", "is_pending", "duration_months", "delayed_24m"]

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
            .agg(lambda x: x.value_counts().index[0]).reset_index().rename(columns={"dname": "dname_any"}))

parts = []
for y in YEARS:
    p = f"{DATA}/clean_{y}.csv"
    if not os.path.exists(p):
        print("MISSING", p)
        continue
    d = pd.read_csv(p, usecols=COLS, low_memory=False)
    d["year"] = y
    for c in ["state_code", "dist_code"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-1).astype(int)
    d["type_name"] = pd.to_numeric(d["type_name"], errors="coerce").fillna(-1).astype(int)
    d = d.merge(tk, on=["year", "type_name"], how="left").merge(dk, on=["year", "state_code", "dist_code"], how="left")
    d["type_label"] = d["type_label"].fillna("unknown")
    d = d.merge(dk_any, on=["state_code", "dist_code"], how="left")
    d["dname"] = d["dname"].fillna(d["dname_any"]).fillna("code" + d["dist_code"].astype(str))
    d["district_label"] = d["state_code"].astype(str) + "_" + d["dname"]
    res = d["is_pending"] == 0
    d["r6"] = (res & (d["duration_months"] <= 6)).astype(int)
    d["r12"] = (res & (d["duration_months"] <= 12)).astype(int)
    d["r24"] = (res & (d["duration_months"] < 24)).astype(int)
    d["delayed"] = d["delayed_24m"].astype(int)
    d["n"] = 1
    g = d.groupby(["state_code", "district_label", "type_label"], as_index=False)[["n", "r6", "r12", "r24", "delayed"]].sum()
    parts.append(g)
    print(y, "done")

allp = pd.concat(parts, ignore_index=True)

def level(keys, name):
    t = allp.groupby(keys, as_index=False)[["n", "r6", "r12", "r24", "delayed"]].sum()
    t.to_csv(f"{DATA}/outcomes_{name}.csv", index=False)
    print(name, len(t), "rows")

level(["state_code", "district_label", "type_label"], "district_type")
level(["state_code", "type_label"], "state_type")
level(["state_code", "district_label"], "district")
tot = allp[["n", "r24", "delayed"]].sum()
print("check: n =", int(tot["n"]), "| resolved<24 + delayed =", int(tot["r24"] + tot["delayed"]))

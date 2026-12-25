import numpy as np
import pandas as pd
from scipy import stats

DATA = "data"
YEARS = [2014, 2015, 2016, 2017]
COLS = ["state_code", "dist_code", "type_name", "female_adv_pet", "is_pending", "delayed_24m"]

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

yr_rows, st_parts, type_parts, dist_parts = [], [], [], []
for y in YEARS:
    d = pd.read_csv(f"{DATA}/clean_{y}.csv", usecols=COLS, low_memory=False)
    d["year"] = y
    for c in ["state_code", "dist_code"]:
        d[c] = pd.to_numeric(d[c], errors="coerce").fillna(-1).astype(int)
    d["type_name"] = pd.to_numeric(d["type_name"], errors="coerce").fillna(-1).astype(int)
    d["female_adv_pet"] = pd.to_numeric(d["female_adv_pet"], errors="coerce")
    d = d.merge(tk, on=["year", "type_name"], how="left").merge(dk, on=["year", "state_code", "dist_code"], how="left")
    d = d.merge(dk_any, on=["state_code", "dist_code"], how="left")
    d["type_label"] = d["type_label"].fillna("unknown")
    d["dname"] = d["dname"].fillna(d["dname_any"]).fillna("code" + d["dist_code"].astype(str))
    d["district_label"] = d["state_code"].astype(str) + "_" + d["dname"]
    yr_rows.append({"year": y, "cases": len(d), "delayed": d["delayed_24m"].mean(), "pending": d["is_pending"].mean()})
    st_parts.append(d.groupby("state_code").agg(cases=("year", "size"), delayed=("delayed_24m", "sum"),
                                                pending=("is_pending", "sum")).reset_index().assign(year=y))
    k = d[d["female_adv_pet"].isin([0, 1])]
    type_parts.append(k.groupby(["type_label", "female_adv_pet"]).agg(
        n=("delayed_24m", "size"), dsum=("delayed_24m", "sum")).reset_index())
    dist_parts.append(k.groupby(["district_label", "female_adv_pet"]).size().rename("n").reset_index())
    print(y, "processed", len(d))

yr = pd.DataFrame(yr_rows)
print("\nPER FILING YEAR")
print(yr.round(4).to_string(index=False))
print("total cases:", int(yr["cases"].sum()))

st = pd.concat(st_parts)
st["delayed_share"] = st["delayed"] / st["cases"]
st["pending_share"] = st["pending"] / st["cases"]
print("\nDELAYED SHARE BY YEAR AND STATE")
print(st.pivot(index="year", columns="state_code", values="delayed_share").round(4))
tot = st.groupby("state_code")[["cases", "delayed", "pending"]].sum()
tot["delayed_share"] = tot["delayed"] / tot["cases"]
tot["pending_share"] = tot["pending"] / tot["cases"]
print("\nBY STATE (all years)")
print(tot.round(4))

tt = pd.concat(type_parts).groupby(["type_label", "female_adv_pet"], as_index=False)[["n", "dsum"]].sum()
known = int(tt["n"].sum())
fem = float(tt[tt.female_adv_pet == 1]["n"].sum()) / known
print(f"\nGENDER AUDIT: advocate gender recorded for {known:,} cases; female share {fem:.4f}")

def chi_from(parts, col):
    t = pd.concat(parts).groupby([col, "female_adv_pet"], as_index=False)["n"].sum()
    ct = t.pivot(index="female_adv_pet", columns=col, values="n").fillna(0)
    ct = ct.loc[:, ct.sum() >= 200]
    c2, p, dof, _ = stats.chi2_contingency(ct.values)
    return round(float(c2), 1), f"{p:.3g}", int(dof), int(ct.shape[1])

print("chi-square x case type (chi2, p, dof, categories):", chi_from(type_parts, "type_label"))
print("chi-square x district  (chi2, p, dof, categories):", chi_from(dist_parts, "district_label"))

a = tt.pivot(index="type_label", columns="female_adv_pet", values=["n", "dsum"])
g = pd.DataFrame({"n_m": a[("n", 0.0)], "n_f": a[("n", 1.0)], "ds_m": a[("dsum", 0.0)], "ds_f": a[("dsum", 1.0)]}).dropna()
g = g[(g.n_m >= 500) & (g.n_f >= 500)].copy()
g["d_m"] = g.ds_m / g.n_m
g["d_f"] = g.ds_f / g.n_f
g["diff_pp"] = (g.d_f - g.d_m) * 100
g["n"] = g.n_m + g.n_f
w = g["n"] / g["n"].sum()
raw = tt.groupby("female_adv_pet")[["n", "dsum"]].sum()
raw_gap = (raw.loc[1.0, "dsum"] / raw.loc[1.0, "n"] - raw.loc[0.0, "dsum"] / raw.loc[0.0, "n"]) * 100
print(f"case types compared: {len(g)} covering {int(g.n.sum()):,} cases")
print("raw gap, female minus male advocate (percentage points):", round(float(raw_gap), 2))
print("case-mix adjusted gap (pp):", round(float((w * g.diff_pp).sum()), 2))
print("average absolute gap within case types (pp):", round(float(g.diff_pp.abs().mean()), 2))
print("types where female-advocate cases are more delayed:", int((g.diff_pp > 0).sum()), "of", len(g))
top = g.reindex(g.diff_pp.abs().sort_values(ascending=False).index).head(10)
print(top[["n_m", "n_f", "diff_pp"]].round(2))
g.reset_index().to_csv(f"{DATA}/audit_final.csv", index=False)

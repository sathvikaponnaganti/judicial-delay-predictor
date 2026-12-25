import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score

DATA = "../data/cleaned_cases_with_acts.csv"
SAMPLE = 400000   # quick first run; set to None for the full data

df = pd.read_csv(DATA, low_memory=False)
if SAMPLE:
    df = df.sample(SAMPLE, random_state=42)
print("Columns:", df.columns.tolist())
if "acts_features_missing" not in df.columns:
    df["acts_features_missing"] = (
        df["is_criminal"].isna() | df["number_sections_ipc"].isna()
    ).astype(int)
    df["is_criminal"] = df["is_criminal"].fillna(0)
    df["number_sections_ipc"] = df["number_sections_ipc"].fillna(0)
print("Share of cases without legal-provision data:", round(df["acts_features_missing"].mean(), 3))

CAT = ["state_code", "dist_code", "court_no", "judge_position"]
BASE = ["state_code", "dist_code", "court_no", "judge_position",
        "female_defendant", "female_adv_def", "female_adv_pet",
        "type_name", "filing_month", "filing_is_monsoon"]
PURPOSE = ["purpose_name"]
SEVERITY = ["is_criminal", "number_sections_ipc", "acts_features_missing"]

needed = BASE + PURPOSE + SEVERITY + ["is_delayed", "is_pending", "date_of_filing", "date_of_decision"]
missing = [c for c in needed if c not in df.columns]
if missing:
    raise SystemExit(f"Missing columns: {missing}")

print("\nCurrent label vs pending status:")
print(pd.crosstab(df["is_delayed"], df["is_pending"]))
print("\n--- DELAY LABEL DIAGNOSTICS ---")

print("\nDuration months by pending status:")
print(
    df.groupby("is_pending")["duration_months"]
      .describe()
      .round(2)
)

print("\nPending status vs delay label (%):")
print(
    pd.crosstab(
        df["is_pending"],
        df["is_delayed"],
        normalize="index"
    ).round(3) * 100
)

print("\nCheck 36-month rule on available durations:")
valid = df["duration_months"].notna()

expected = (df.loc[valid, "duration_months"] >= 36).astype(int)
actual = df.loc[valid, "is_delayed"].astype(int)

print("Rows with valid duration:", int(valid.sum()))
print("Rows inconsistent with 36-month rule:", int((expected != actual).sum()))

print("\nPending cases with duration below 36 months:")
print(
    int(
        (
            (df["is_pending"] == 1)
            & (df["duration_months"] < 36)
        ).sum()
    )
)

def prep(d, cols):
    X = d[cols].copy()
    for c in cols:
        if c in CAT:
            X[c] = LabelEncoder().fit_transform(X[c].astype(str))
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").fillna(-9999)
    return X

results = []

def run(name, d, cols, label):
    X = prep(d, cols)
    y = d[label].astype(int)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced",
                                n_jobs=-1, random_state=42)
    rf.fit(Xtr, ytr)
    pred = rf.predict(Xte)
    proba = rf.predict_proba(Xte)[:, 1]
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="weighted")
    row = {"variant": name, "n": len(d), "delayed_share": round(float(y.mean()), 3),
           "accuracy": round(accuracy_score(yte, pred), 3), "precision": round(p, 3),
           "recall": round(r, 3), "f1": round(f, 3), "auc": round(roc_auc_score(yte, proba), 3)}
    top = pd.Series(rf.feature_importances_, index=cols).sort_values(ascending=False).head(4)
    print(row)
    print("  top features:", {k: round(v, 3) for k, v in top.items()})
    results.append(row)

# A-C: current 36-month label
run("A current (with purpose_name)", df, BASE + PURPOSE, "is_delayed")
run("B without purpose_name", df, BASE, "is_delayed")
run("C B + severity", df, BASE + SEVERITY, "is_delayed")

# D-E: protocol of the base paper (filed by 25 Mar 2018, 24-month threshold)
fil = pd.to_datetime(df["date_of_filing"], errors="coerce")
dec = pd.to_datetime(df["date_of_decision"], errors="coerce")
months = (dec - fil).dt.days / 30.44
cohort = df[fil <= "2018-03-25"].copy()
cohort["delay_24m"] = (dec[cohort.index].isna() | (months[cohort.index] >= 24)).astype(int)
run("D paper-style cohort, 24 months, no severity", cohort, BASE, "delay_24m")
run("E paper-style cohort, 24 months, with severity", cohort, BASE + SEVERITY, "delay_24m")

out = pd.DataFrame(results)
out.to_csv("../data/ablation_results.csv", index=False)
print("\n", out.to_string(index=False))
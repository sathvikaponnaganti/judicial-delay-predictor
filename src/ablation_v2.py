
import pandas as pd
import numpy as np

DATA = "../data/cleaned_cases_with_acts.csv"
INVALID_DATE_CUTOFF = pd.Timestamp("2026-10-21")

df = pd.read_csv(
    DATA,
    usecols=[
        "date_of_filing",
        "date_of_decision",
        "is_pending",
        "duration_months",
        "is_delayed",
        "purpose_name",
        "state_code",
        "dist_code",
        "court_no",
        "judge_position",
        "female_defendant",
        "female_adv_def",
        "female_adv_pet",
        "type_name",
        "filing_month",
        "filing_is_monsoon",
        "is_criminal",
        "number_sections_ipc",
    ],
    low_memory=False,
)

for col in ["date_of_filing", "date_of_decision"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

print("\n--- ABLATION V2: DATA VALIDATION ---")
print("Rows loaded:", len(df))

invalid_decision = (
    df["date_of_decision"].notna()
    & (df["date_of_decision"] > INVALID_DATE_CUTOFF)
)
print("Decision dates after cutoff:", int(invalid_decision.sum()))

print("\nCurrent status versus delay label:")
print(pd.crosstab(df["is_pending"], df["is_delayed"]))

print("\nIMPORTANT:")
print(
    "This dataset does not establish historical pending status at "
    "25 March 2020. Do not treat current missing decision dates as "
    "proof that cases were pending on that historical date."
)

# Prepare an exploratory, decided-case-only comparison.
# This does NOT yet validate a future-delay prediction task.
decided = df.loc[
    df["date_of_decision"].notna() & ~invalid_decision
].copy()

decided["observed_months"] = (
    decided["date_of_decision"] - decided["date_of_filing"]
).dt.days / 30.44

decided = decided.loc[decided["observed_months"] >= 0].copy()
decided["delay_36m"] = (
    decided["observed_months"] >= 36
).astype(int)

print("\n--- DECIDED-CASE EXPLORATORY COHORT ---")
print("Eligible decided cases:", len(decided))
print("Cases with duration >= 36 months:", int(decided["delay_36m"].sum()))
print("Delayed proportion:", round(decided["delay_36m"].mean(), 4)
      if len(decided) else "N/A")

print(
    "\nThis comparison is exploratory only: it excludes pending cases "
    "and must not be presented as an unbiased future-delay model."
)

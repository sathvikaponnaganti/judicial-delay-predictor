
import pandas as pd

DATA = "../data/cleaned_cases_with_acts.csv"
AS_OF = pd.Timestamp("2026-10-21")

df = pd.read_csv(
    DATA,
    usecols=[
        "date_of_filing",
        "date_of_decision",
        "is_pending",
        "duration_months",
        "is_delayed",
    ],
    low_memory=False,
)

df["date_of_filing"] = pd.to_datetime(
    df["date_of_filing"], errors="coerce"
)
df["date_of_decision"] = pd.to_datetime(
    df["date_of_decision"], errors="coerce"
)

decided = df["date_of_decision"].notna()
future = decided & (df["date_of_decision"] > AS_OF)
before_filing = (
    decided
    & (df["date_of_decision"] < df["date_of_filing"])
)

print("\n--- DATA QUALITY REPORT ---")
print("Total rows:", len(df))
print("Missing filing dates:", df["date_of_filing"].isna().sum())
print("Missing decision dates:", df["date_of_decision"].isna().sum())
print("Decision dates after 21 Oct 2026:", int(future.sum()))
print("Decision dates before filing:", int(before_filing.sum()))

print("\nFuture decision-date examples:")
print(
    df.loc[
        future,
        ["date_of_filing", "date_of_decision", "duration_months"]
    ].head(10).to_string(index=False)
)

print("\nDuration statistics for decided cases:")
print(
    df.loc[decided, "duration_months"]
      .describe(percentiles=[0.5, 0.9, 0.95, 0.99])
      .round(2)
)

print("\nDecision year counts (latest 15 years):")
print(
    df.loc[decided, "date_of_decision"]
      .dt.year.value_counts()
      .sort_index()
      .tail(15)
      .to_string()
)
print("\nFiling year vs decision year:")
print(
    pd.crosstab(
        df["date_of_filing"].dt.year,
        df["date_of_decision"].dt.year
    ).to_string()
)

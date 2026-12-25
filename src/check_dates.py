
import pandas as pd

DATA = "../data/cleaned_cases_with_acts.csv"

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

for col in ["date_of_filing", "date_of_decision"]:
    df[col] = pd.to_datetime(df[col], errors="coerce")

print("\n--- DATASET DATE CHECK ---")
print("Total cases:", len(df))

print("\nFiling date range:")
print("Earliest:", df["date_of_filing"].min())
print("Latest:", df["date_of_filing"].max())

print("\nDecision date range:")
print("Earliest:", df["date_of_decision"].min())
print("Latest:", df["date_of_decision"].max())

print("\nCases by pending status:")
print(df["is_pending"].value_counts(dropna=False))

print("\nPending cases by filing year:")
print(
    df.loc[df["is_pending"] == 1, "date_of_filing"]
      .dt.year.value_counts()
      .sort_index()
      .to_string()
)

print("\nDelayed cases by filing year:")
print(
    df.loc[df["is_delayed"] == 1, "date_of_filing"]
      .dt.year.value_counts()
      .sort_index()
      .to_string()
)

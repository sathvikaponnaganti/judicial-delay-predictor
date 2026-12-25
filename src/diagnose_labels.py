import pandas as pd

df = pd.read_csv(
    "../data/cleaned_cases_with_acts.csv",
    usecols=[
        "is_pending",
        "is_delayed",
        "duration_months"
    ]
)
print("Dataset loaded:", df.shape)

print("\nDuration statistics by pending status:")
print(df.groupby("is_pending")["duration_months"].describe().round(2))

print("\nPending status vs delay label (%):")
print(
    pd.crosstab(
        df["is_pending"],
        df["is_delayed"],
        normalize="index"
    ).round(3) * 100
)

valid = df["duration_months"].notna()
expected = (df.loc[valid, "duration_months"] >= 36).astype(int)
actual = df.loc[valid, "is_delayed"].astype(int)

print("\nRows with valid duration:", int(valid.sum()))
print("Rows inconsistent with the 36-month rule:", int((expected != actual).sum()))

print(
    "Pending cases below 36 months:",
    int(
        (
            (df["is_pending"] == 1)
            & (df["duration_months"] < 36)
        ).sum()
    )
)
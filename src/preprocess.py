"""
Data cleaning & feature engineering pipeline for the Judicial Case
Delay Predictor.

Based on the REAL DDL Judicial Data schema (devdatalab.org):
  ddl_case_id, year, state_code, dist_code, court_no, cino,
  judge_position, female_defendant, female_adv_def, female_adv_pet,
  type_name, purpose_name, disp_name,
  date_of_filing, date_of_decision, date_first_list, date_last_list, date_next_list
"""

import pandas as pd
import numpy as np

# Columns that are IDs/codes needing lookup tables to become readable text
# (we'll wire these up once we have the key files)
CODED_COLS = ["type_name", "purpose_name", "disp_name"]

CATEGORICAL_COLS = ["state_code", "dist_code", "court_no", "judge_position"]

BINARY_COLS = ["female_defendant", "female_adv_def", "female_adv_pet"]


def load_and_clean(path: str, target_states=None) -> pd.DataFrame:
    """
    Reads the file in chunks to avoid loading all 2.7GB into memory at once.
    If target_states is given, filters down to just those states while reading
    (e.g., ["Andhra Pradesh", "Telangana", "Karnataka"]).
    """
    chunks = []
    chunk_size = 200_000  # rows per chunk

    reader = pd.read_csv(path, chunksize=chunk_size, low_memory=False)

    total_rows_seen = 0
    for i, chunk in enumerate(reader):
        total_rows_seen += len(chunk)

        if target_states is not None and "state_code" in chunk.columns:
            chunk = chunk[chunk["state_code"].isin(target_states)]

        chunks.append(chunk)
        print(f"Processed chunk {i+1}, total rows seen so far: {total_rows_seen}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"\nFinal loaded rows (after state filter): {len(df)}")

    # Parse dates
    for date_col in ["date_of_filing", "date_of_decision", "date_first_list"]:
        if date_col in df.columns:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    before = len(df)

    decided = df["date_of_decision"].notna()
    bad_dates = decided & (df["date_of_filing"] > df["date_of_decision"])
    df = df[~bad_dates].copy()

    df = df[df["date_of_filing"].notna()].copy()

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Not Available")
    for col in BINARY_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(-9999)

    print(f"Cleaning: {before} -> {len(df)} rows ({before - len(df)} dropped)")
    return df


def engineer_features(df: pd.DataFrame, reference_date: str = None) -> pd.DataFrame:
    df = df.copy()
    ref_date = pd.Timestamp(reference_date) if reference_date else pd.Timestamp.today()

    df["is_pending"] = df["date_of_decision"].isna().astype(int)

    df["duration_days"] = np.where(
        df["is_pending"] == 0,
        (df["date_of_decision"] - df["date_of_filing"]).dt.days,
        (ref_date - df["date_of_filing"]).dt.days,
    )
    df["duration_months"] = (df["duration_days"] / 30.44).round(1)

    def band(months):
        if months < 12:
            return "< 1 year"
        elif months < 36:
            return "1 to 3 years"
        elif months < 60:
            return "3 to 5 years"
        elif months < 120:
            return "5 to 10 years"
        else:
            return "> 10 years"

    df["duration_band"] = df["duration_months"].apply(band)
    df["is_delayed"] = (df["duration_months"] >= 36).astype(int)

    df["filing_month"] = df["date_of_filing"].dt.month
    df["filing_year"] = df["date_of_filing"].dt.year
    df["filing_is_monsoon"] = df["filing_month"].isin([6, 7, 8, 9]).astype(int)

    return df



if __name__ == "__main__":
    DATA_PATH = "../data/cases_2018.csv"

    # Confirmed real state codes from cases_state_key.csv
    TARGET_STATE_CODES = [2, 3, 29]  # Andhra Pradesh, Karnataka, Telangana

    df = load_and_clean(DATA_PATH, target_states=TARGET_STATE_CODES)
    df = engineer_features(df)

    print("\nDuration band distribution:")
    print(df["duration_band"].value_counts())

    print("\nAvg duration (months) by state code:")
    print(df.groupby("state_code")["duration_months"].mean().sort_values(ascending=False))

    df.to_csv("../data/cleaned_cases.csv", index=False)
    print("\nSaved cleaned_cases.csv")


    
import os, sys
import pandas as pd

YEARS = [int(y) for y in sys.argv[1:]] or [2017]
STATES = [2, 3, 29]
CUTOFF = pd.Timestamp("2020-03-25")
MIN_FILING = pd.Timestamp("2010-01-01")
LABEL_LAST_FILING = pd.Timestamp("2018-03-25")   # needs 24 months of observation
KEEP = ["ddl_case_id", "year", "state_code", "dist_code", "court_no", "judge_position",
        "female_defendant", "female_adv_def", "female_adv_pet", "type_name",
        "date_of_filing", "date_of_decision"]

for year in YEARS:
    path = f"../data/cases_{year}.csv"
    if not os.path.exists(path):
        print("Missing", path); continue
    parts, seen = [], 0
    for chunk in pd.read_csv(path, chunksize=500_000, low_memory=False,
                             usecols=lambda c: c in KEEP):
        seen += len(chunk)
        chunk = chunk[chunk["state_code"].isin(STATES)].copy()
        fil = pd.to_datetime(chunk["date_of_filing"], errors="coerce")
        dec = pd.to_datetime(chunk["date_of_decision"], errors="coerce")
        ok = fil.notna() & (fil >= MIN_FILING)
        ok &= ~(dec.notna() & ((dec < fil) | (dec > CUTOFF)))
        ok &= fil <= LABEL_LAST_FILING
        chunk, fil, dec = chunk[ok], fil[ok], dec[ok]
        chunk["is_pending"] = dec.isna().astype(int)
        chunk["duration_months"] = ((dec - fil).dt.days / 30.44).round(2)
        chunk["delayed_24m"] = ((chunk["is_pending"] == 1) | (chunk["duration_months"] >= 24)).astype(int)
        chunk["filing_month"] = fil.dt.month
        chunk["filing_is_monsoon"] = fil.dt.month.isin([6, 7, 8, 9]).astype(int)
        parts.append(chunk.drop(columns=["date_of_filing", "date_of_decision"]))
        print(f"{year}: scanned {seen:,}", end="\r")
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(f"../data/clean_{year}.csv", index=False)
    res = df[df.is_pending == 0]["duration_months"]
    print(f"\n{year}: kept {len(df):,} cases | pending {df.is_pending.mean():.1%} | delayed {df.delayed_24m.mean():.1%}")
    print("resolved duration (months):", res.quantile([.5, .75, .9, .99]).round(1).to_dict(), "max", round(res.max(), 1))
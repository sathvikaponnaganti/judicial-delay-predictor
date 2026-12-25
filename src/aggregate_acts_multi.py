import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
INPUT_FILE = os.path.join(DATA, "acts_sections.csv")
OUTPUT_FILE = os.path.join(DATA, "acts_case_features_multi.csv")

STATE_PREFIX = {"02", "03", "29"}              # Andhra Pradesh, Karnataka, Telangana
YEARS = {"2014", "2015", "2016", "2017", "2018"}
CHUNK_SIZE = 500_000

reader = pd.read_csv(
    INPUT_FILE,
    usecols=["ddl_case_id", "bailable_ipc", "number_sections_ipc", "criminal"],
    dtype="string",
    chunksize=CHUNK_SIZE,
)

parts, total, matched = [], 0, 0
raw_bail = pd.Series(dtype="int64")

for n, chunk in enumerate(reader, start=1):
    total += len(chunk)
    ids = chunk["ddl_case_id"]
    keep = ids.str[:2].isin(STATE_PREFIX) & ids.str[-4:].isin(YEARS)
    chunk = chunk[keep].copy()
    if chunk.empty:
        continue
    matched += len(chunk)

    if len(raw_bail) < 50:
        raw_bail = raw_bail.add(chunk["bailable_ipc"].value_counts(dropna=False), fill_value=0)

    text = chunk["bailable_ipc"].fillna("").str.lower()
    non_bail = text.str.contains("non")
    chunk["non_bailable"] = non_bail.astype(int)
    chunk["is_criminal"] = pd.to_numeric(chunk["criminal"], errors="coerce").fillna(0)
    chunk["sections"] = pd.to_numeric(chunk["number_sections_ipc"], errors="coerce").fillna(0)

    parts.append(
        chunk.groupby("ddl_case_id")
        .agg(is_criminal=("is_criminal", "max"),
             number_sections_ipc=("sections", "max"),
             non_bailable=("non_bailable", "max"))
        .reset_index()
    )
    if n % 20 == 0:
        print(f"rows read {total:,} | matched {matched:,}")

final = (pd.concat(parts, ignore_index=True)
         .groupby("ddl_case_id")
         .agg(is_criminal=("is_criminal", "max"),
              number_sections_ipc=("number_sections_ipc", "max"),
              non_bailable=("non_bailable", "max"))
         .reset_index())
final.to_csv(OUTPUT_FILE, index=False)

print("\nRaw bailable_ipc values seen (first chunks):")
print(raw_bail.sort_values(ascending=False).head(10))
print("\nCases:", f"{len(final):,}")
print(final[["is_criminal", "number_sections_ipc", "non_bailable"]].describe().round(3))
print("non_bailable counts:", final["non_bailable"].value_counts().to_dict())
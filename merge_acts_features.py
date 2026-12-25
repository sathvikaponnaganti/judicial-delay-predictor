import pandas as pd

cases_file = "data/cleaned_cases.csv"
acts_file = "data/acts_case_features.csv"
output_file = "data/cleaned_cases_with_acts.csv"

print("Loading cleaned cases...")
cases = pd.read_csv(cases_file)

print("Loading acts features...")
acts = pd.read_csv(
    acts_file,
    usecols=[
        "ddl_case_id",
        "is_criminal",
        "number_sections_ipc"
    ]
)

print("\nBefore merge:")
print("Cleaned cases:", cases.shape)
print("Acts features:", acts.shape)

merged = cases.merge(
    acts,
    on="ddl_case_id",
    how="left",
    validate="one_to_one"
)

print("\nAfter merge:")
print("Merged dataset:", merged.shape)

print("\nNew feature summary:")
print(
    merged[
        ["is_criminal", "number_sections_ipc"]
    ].describe()
)

print("\nMissing values in new features:")
print(
    merged[
        ["is_criminal", "number_sections_ipc"]
    ].isna().sum()
)

merged.to_csv(output_file, index=False)

print("\nSUCCESS!")
print("Saved to:", output_file)

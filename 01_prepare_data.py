from pathlib import Path
import pandas as pd

DATA_FILE = Path("Concrete_Data.xls")
OUTPUT_FILE = Path("Concrete_Cleaned.csv")

# UCI Concrete Compressive Strength dataset column names.
EXPECTED_COLUMNS = [
    "Cement (component 1)(kg in a m^3 mixture)",
    "Blast Furnace Slag (component 2)(kg in a m^3 mixture)",
    "Fly Ash (component 3)(kg in a m^3 mixture)",
    "Water (component 4)(kg in a m^3 mixture)",
    "Superplasticizer (component 5)(kg in a m^3 mixture)",
    "Coarse Aggregate (component 6)(kg in a m^3 mixture)",
    "Fine Aggregate (component 7)(kg in a m^3 mixture)",
    "Age (day)",
    "Concrete compressive strength (MPa)",
]

if not DATA_FILE.exists():
    raise FileNotFoundError(
        "Place Concrete_Data.xls in this project folder. "
        "Download it from https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength"
    )

df = pd.read_excel(DATA_FILE)
if df.shape[1] != 9:
    raise ValueError(f"Expected 9 columns, but found {df.shape[1]}.")

# Preserve the source data, while assigning stable, shorter column names.
df.columns = [
    "Cement", "Blast_Furnace_Slag", "Fly_Ash", "Water",
    "Superplasticizer", "Coarse_Aggregate", "Fine_Aggregate",
    "Age", "Concrete_Strength"
]

print("Original shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("Exact duplicate rows:", int(df.duplicated().sum()))

# Drop exact duplicates as a documented modelling decision.
# Identical rows may represent repeated measurements, so mention this choice in the report.
cleaned = df.drop_duplicates().reset_index(drop=True)
cleaned.to_csv(OUTPUT_FILE, index=False)

print("Cleaned shape:", cleaned.shape)
print("Saved:", OUTPUT_FILE)

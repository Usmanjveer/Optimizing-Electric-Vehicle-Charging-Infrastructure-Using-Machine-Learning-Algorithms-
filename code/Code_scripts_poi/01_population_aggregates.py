import pandas as pd
from pathlib import Path

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

# full residents CSV path
RESIDENTS_CSV = Path("data/data_set.csv")  

CHUNK_SIZE = 300_000

def age_group(birth_year: float, ref_year: int = 2025):
    if pd.isna(birth_year):
        return None
    try:
        age = ref_year - int(birth_year)
    except Exception:
        return None
    if age < 25:
        return "Under 25"
    elif age < 65:
        return "25–64"
    else:
        return "65+"

def main():
    if not RESIDENTS_CSV.exists():
        raise FileNotFoundError(
            f"Missing residents CSV: {RESIDENTS_CSV}\n"
            f"Set RESIDENTS_CSV to your downloaded dataset file."
        )

    total_rows = 0
    age_counts = {"Under 25": 0, "25–64": 0, "65+": 0}
    sex_counts = {}

    usecols = ["birth_year", "sex"]
    for chunk in pd.read_csv(RESIDENTS_CSV, usecols=usecols, chunksize=CHUNK_SIZE):
        total_rows += len(chunk)

        # Age groups
        chunk["age_group"] = chunk["birth_year"].apply(age_group)
        vc_age = chunk["age_group"].value_counts(dropna=True).to_dict()
        for k, v in vc_age.items():
            if k in age_counts:
                age_counts[k] += int(v)

        # Sex
        vc_sex = chunk["sex"].value_counts(dropna=True).to_dict()
        for k, v in vc_sex.items():
            sex_counts[k] = sex_counts.get(k, 0) + int(v)

        print(f"Processed rows: {total_rows:,}")

    df_age = pd.DataFrame([{"age_group": k, "population": v} for k, v in age_counts.items()])
    df_sex = pd.DataFrame([{"sex": k, "population": v} for k, v in sex_counts.items()])

    df_age.to_csv(OUT_DIR / "population_by_age_group.csv", index=False)
    df_sex.to_csv(OUT_DIR / "population_by_sex.csv", index=False)

    print("\nSaved:")
    print("-", OUT_DIR / "population_by_age_group.csv")
    print("-", OUT_DIR / "population_by_sex.csv")
    print("\nAge distribution:\n", df_age)
    print("\nSex distribution:\n", df_sex)

if __name__ == "__main__":
    main()

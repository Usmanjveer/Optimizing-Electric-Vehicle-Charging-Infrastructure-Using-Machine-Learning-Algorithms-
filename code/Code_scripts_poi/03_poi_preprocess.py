import pandas as pd
from pathlib import Path

IN_PATH = Path("results/vilnius_pois_raw.csv")
OUT_PATH = Path("results/vilnius_pois_clean.csv")

def build_poi_type(row):
    # Selected Poi's amenity/shop/office/building/tourism/historic/landuse
    for key in ["amenity", "shop", "office", "building", "tourism", "historic", "landuse"]:
        val = row.get(key)
        if pd.notna(val):
            return f"{key}:{str(val).strip().lower()}"
    return "other:unknown"

def main():
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing {IN_PATH}. Run 02_poi_fetch.py first.")

    df = pd.read_csv(IN_PATH)
    print("Loaded raw POIs:", len(df))

    # drop invalid coords
    df = df.dropna(subset=["lat", "lon"])

    # dedupe by osm_type + osm_id
    if "osm_type" in df.columns and "osm_id" in df.columns:
        before = len(df)
        df = df.drop_duplicates(subset=["osm_type", "osm_id"])
        print(f"Deduped: {before - len(df)} removed")

    # normalize strings
    for c in ["name", "addr_street"]:
        if c in df.columns:
            df[c] = df[c].astype(str).where(df[c].notna(), None)

    df["poi_type"] = df.apply(build_poi_type, axis=1)

    keep = [
        "osm_type", "osm_id", "lat", "lon",
        "poi_type", "name",
        "addr_street", "addr_housenumber", "postcode"
    ]
    for c in keep:
        if c not in df.columns:
            df[c] = None
    df = df[keep]

    df.to_csv(OUT_PATH, index=False)
    print("Saved:", OUT_PATH)
    print(df.head())

if __name__ == "__main__":
    main()

import requests
import pandas as pd
from pathlib import Path
import time

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)

OVERPASS_URL = "https://overpass-api.de/api/interpreter"

QUERY = """
[out:json][timeout:180];

area["name"="Vilnius"]["admin_level"="8"]->.searchArea;

(
  nwr["amenity"="school"](area.searchArea);
  nwr["amenity"="university"](area.searchArea);
  nwr["amenity"="college"](area.searchArea);
  nwr["amenity"="kindergarten"](area.searchArea);

  nwr["amenity"="place_of_worship"](area.searchArea);
  nwr["building"="church"](area.searchArea);

  nwr["office"](area.searchArea);
  nwr["building"="office"](area.searchArea);

  nwr["landuse"="industrial"](area.searchArea);
  nwr["building"="warehouse"](area.searchArea);

  nwr["amenity"="parking"](area.searchArea);
  nwr["amenity"="charging_station"](area.searchArea);
  nwr["amenity"="fuel"](area.searchArea);

  nwr["amenity"~"restaurant|cafe|fast_food|bar|pub"](area.searchArea);
  nwr["shop"](area.searchArea);

  nwr["tourism"="museum"](area.searchArea);
  nwr["amenity"="theatre"](area.searchArea);
  nwr["historic"](area.searchArea);
);

out center tags;
"""

# PARSER

def element_to_row(el):
    tags = el.get("tags", {})
    lat, lon = None, None

    if "lat" in el and "lon" in el:
        lat, lon = el["lat"], el["lon"]
    elif "center" in el:
        lat = el["center"].get("lat")
        lon = el["center"].get("lon")

    return {
        "osm_type": el.get("type"),
        "osm_id": el.get("id"),
        "lat": lat,
        "lon": lon,
        "name": tags.get("name"),
        "amenity": tags.get("amenity"),
        "shop": tags.get("shop"),
        "office": tags.get("office"),
        "building": tags.get("building"),
        "landuse": tags.get("landuse"),
        "tourism": tags.get("tourism"),
        "historic": tags.get("historic"),
        "addr_street": tags.get("addr:street"),
        "addr_housenumber": tags.get("addr:housenumber"),
        "postcode": tags.get("addr:postcode"),
    }


# MAIN

def main():
    start_time = time.time()

    print("\n Starting Overpass POI fetch")
    print("This may take 1–3 minutes")
    print("=" * 55)

    response = requests.post(
        OVERPASS_URL,
        data={"data": QUERY},
        timeout=240
    )

    if response.status_code != 200:
        print("Overpass error:")
        print(response.text[:500])
        return

    print("Response OK")

    data = response.json()
    elements = data.get("elements", [])
    print(f"Elements received: {len(elements):,}")

    rows = []
    for i, el in enumerate(elements, 1):
        rows.append(element_to_row(el))
        if i % 5000 == 0:
            print(f"Parsed {i:,} elements")

    df = pd.DataFrame(rows)

    df = df.dropna(subset=["lat", "lon"])

    out_path = OUT_DIR / "vilnius_pois_raw.csv"
    df.to_csv(out_path, index=False)

    print("=" * 55)
    print(f"Valid POIs: {len(df):,}")
    print(f" Saved: {out_path}")
    print(f" Runtime: {time.time() - start_time:.1f}s")
    print(df.head())

if __name__ == "__main__":
    main()
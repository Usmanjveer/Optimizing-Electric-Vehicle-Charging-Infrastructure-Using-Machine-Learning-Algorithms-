import pandas as pd
import numpy as np
import json
from pathlib import Path

POIS_PATH = Path("results/vilnius_pois_clustered.csv")
POP_AGE_PATH = Path("results/population_by_age_group.csv")
EXISTING_EVCS_GEOJSON = Path("data/osm_existing_evcs_vilnius.geojson")

OUT_FEATURES = Path("results/evcs_cluster_features.csv")

def map_functional_group(poi_type: str) -> str:
    if pd.isna(poi_type):
        return "other"
    t = str(poi_type).lower()

    if any(k in t for k in ["amenity:school", "amenity:university", "amenity:college", "amenity:kindergarten"]):
        return "education"
    if any(k in t for k in ["office:", "building:office", "landuse:industrial", "building:warehouse"]):
        return "work"
    if any(k in t for k in ["amenity:restaurant", "amenity:cafe", "amenity:bar", "amenity:pub", "amenity:fast_food", "amenity:theatre", "tourism:museum"]):
        return "leisure"
    if "shop:" in t:
        return "retail"
    if any(k in t for k in ["amenity:place_of_worship", "building:church"]):
        return "religion"
    if any(k in t for k in ["amenity:parking", "amenity:fuel"]):
        return "transport"
    return "other"

def load_existing_evcs_points():
    if not EXISTING_EVCS_GEOJSON.exists():
        print("No existing EVCS geojson found, skipping distance-to-existing features.")
        return np.empty((0, 2), dtype=float)

    g = json.loads(EXISTING_EVCS_GEOJSON.read_text())
    pts = []
    for f in g.get("features", []):
        geom = f.get("geometry", {})
        if geom.get("type") != "Point":
            continue
        lon, lat = geom.get("coordinates", [None, None])
        if lat is None or lon is None:
            continue
        pts.append([float(lat), float(lon)])
    return np.array(pts, dtype=float)

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R*c

def nearest_distance_to_existing(cluster_lat, cluster_lon, evcs_pts):
    if len(evcs_pts) == 0:
        return np.nan
    d = haversine_m(cluster_lat, cluster_lon, evcs_pts[:, 0], evcs_pts[:, 1])
    return float(np.min(d))

def main():
    pois = pd.read_csv(POIS_PATH)
    pop = pd.read_csv(POP_AGE_PATH)

    print("POIs loaded:", len(pois))
    print("Clusters:", pois["cluster"].nunique())

    # Drop noise cluster -1 
    pois = pois[pois["cluster"] != -1].copy()

    pois["functional_group"] = pois["poi_type"].apply(map_functional_group)

    # counts per cluster per group
    comp = (
        pois.groupby(["cluster", "functional_group"])
        .size().unstack(fill_value=0)
        .reset_index()
    )

    # cluster centroid + poi_count
    centroids = pois.groupby("cluster")[["lat", "lon"]].mean().reset_index()
    counts = pois.groupby("cluster").size().reset_index(name="poi_count")
    base = comp.merge(centroids, on="cluster").merge(counts, on="cluster")

    # Population shares
    total_pop = pop["population"].sum()
    age_shares = {
        "under_25": float(pop.loc[pop["age_group"] == "Under 25", "population"].values[0] / total_pop),
        "working":  float(pop.loc[pop["age_group"] == "25–64", "population"].values[0] / total_pop),
        "elderly":  float(pop.loc[pop["age_group"] == "65+", "population"].values[0] / total_pop),
    }
    print("Age shares:", age_shares)

    # Age-activity weights (proxy behavior model)
    weights = {
        "education": {"under_25": 0.70, "working": 0.25, "elderly": 0.05},
        "work":      {"under_25": 0.10, "working": 0.75, "elderly": 0.15},
        "leisure":   {"under_25": 0.40, "working": 0.40, "elderly": 0.20},
        "retail":    {"under_25": 0.20, "working": 0.45, "elderly": 0.35},
        "religion":  {"under_25": 0.10, "working": 0.25, "elderly": 0.65},
        "transport": {"under_25": 0.25, "working": 0.55, "elderly": 0.20},
        "other":     {"under_25": 0.25, "working": 0.50, "elderly": 0.25},
    }

    def demand_from_mix(row):
        score = 0.0
        for g in weights.keys():
            if g not in row:
                continue
            w = weights[g]
            pop_factor = (
                w["under_25"] * age_shares["under_25"] +
                w["working"]  * age_shares["working"] +
                w["elderly"]  * age_shares["elderly"]
            )
            score += float(row[g]) * pop_factor
        return score

    base["raw_demand_proxy"] = base.apply(demand_from_mix, axis=1)

    # Normalize 0..1
    mn, mx = base["raw_demand_proxy"].min(), base["raw_demand_proxy"].max()
    base["demand_proxy"] = (base["raw_demand_proxy"] - mn) / (mx - mn + 1e-9)

    # distance to existing EVCS
    evcs_pts = load_existing_evcs_points()
    base["dist_to_existing_m"] = base.apply(
        lambda r: nearest_distance_to_existing(r["lat"], r["lon"], evcs_pts),
        axis=1
    )

    # simple redundancy penalty signal (closer to existing = lower)
    # 0..1 where 1 means far, 0 means very close
    if base["dist_to_existing_m"].notna().any():
        dmn, dmx = base["dist_to_existing_m"].min(), base["dist_to_existing_m"].max()
        base["existing_gap_score"] = (base["dist_to_existing_m"] - dmn) / (dmx - dmn + 1e-9)
    else:
        base["existing_gap_score"] = np.nan

    base = base.sort_values(["demand_proxy", "poi_count"], ascending=False)
    base.to_csv(OUT_FEATURES, index=False)

    print("\nSaved:", OUT_FEATURES)
    print("\nTop 10 clusters by demand proxy:")
    print(base[["cluster", "poi_count", "demand_proxy", "dist_to_existing_m"]].head(10))

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.cluster import DBSCAN
from pathlib import Path

IN_PATH = Path("results/vilnius_pois_clean.csv")
OUT_CLUSTERED = Path("results/vilnius_pois_clustered.csv")
OUT_ZONES = Path("results/evcs_candidate_zones.csv")

# ---- Tuning
EPS_METERS = 650     # typical city walk/driving influence radius
MIN_SAMPLES = 8      # try 6–12 for stability

EARTH_RADIUS_M = 6371000

def main():
    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing {IN_PATH}. Run 03_poi_preprocess.py first.")

    poi = pd.read_csv(IN_PATH)
    print("Total POIs loaded:", len(poi))

    poi = poi.dropna(subset=["lat", "lon"])
    coords_deg = poi[["lat", "lon"]].values
    coords_rad = np.radians(coords_deg)

    eps_rad = EPS_METERS / EARTH_RADIUS_M

    db = DBSCAN(
        eps=eps_rad,
        min_samples=MIN_SAMPLES,
        metric="haversine",
        algorithm="ball_tree",
    )
    poi["cluster"] = db.fit_predict(coords_rad)

    n_clusters = len(set(poi["cluster"])) - (1 if -1 in poi["cluster"].values else 0)
    n_noise = int((poi["cluster"] == -1).sum())

    print("\n--- CLUSTERING RESULTS ---")
    print("Clusters found:", n_clusters)
    print("Noise points:", n_noise)
    print("\nPOIs per cluster:\n", poi["cluster"].value_counts().head(15))

    # Candidate zones = centroids of non-noise clusters
    clusters_only = poi[poi["cluster"] != -1].copy()

    centroids = clusters_only.groupby("cluster")[["lat", "lon"]].mean().reset_index()
    sizes = clusters_only.groupby("cluster").size().reset_index(name="poi_count")
    zones = centroids.merge(sizes, on="cluster").sort_values("poi_count", ascending=False)

    poi.to_csv(OUT_CLUSTERED, index=False)
    zones.to_csv(OUT_ZONES, index=False)

    print("\nSaved:")
    print("-", OUT_CLUSTERED)
    print("-", OUT_ZONES)
    print(zones.head(10))

if __name__ == "__main__":
    main()

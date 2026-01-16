"""
Final Spatial Visualization

This script visualizes:
- Existing EV charging stations
- Urban activity (POIs)
- Cluster centroids
- Final GA-selected EVCS locations (AUTHORITATIVE RESULT)
- Optional DRL illustrative priorities (ANNOTATION ONLY)

IMPORTANT:
- GA-selected locations represent the final optimized solution.
- DRL markers are illustrative and do NOT affect results.
"""

import pandas as pd
import folium
import json
from pathlib import Path

# PATHS

IN_PATH = Path("results/evcs_zones_drl_policy.csv")
POIS_PATH = Path("results/vilnius_pois_clustered.csv")
EXISTING_EVCS_GEOJSON = Path("osm_existing_evcs_vilnius.geojson")
OUT_MAP = Path("results/evcs_final_map.html")

TOP_POIS = 3000  # limit for performance


# LOAD EXISTING EVCS

def load_existing_points():
    if not EXISTING_EVCS_GEOJSON.exists():
        return []

    g = json.loads(EXISTING_EVCS_GEOJSON.read_text())
    pts = []

    for f in g.get("features", []):
        geom = f.get("geometry", {})
        if geom.get("type") != "Point":
            continue

        lon, lat = geom.get("coordinates", [None, None])
        if lat is None or lon is None:
            continue

        name = f.get("properties", {}).get("name", "")
        pts.append((float(lat), float(lon), name))

    return pts


# MAIN

def main():
    zones = pd.read_csv(IN_PATH)
    pois = pd.read_csv(POIS_PATH)


    # BASE MAP (Vilnius)
  
    m = folium.Map(
        location=[54.6872, 25.2797],
        zoom_start=12,
        tiles="OpenStreetMap"
    )


    # EXISTING EVCS (BLACK)

    for lat, lon, name in load_existing_points():
        folium.CircleMarker(
            location=[lat, lon],
            radius=4,
            color="black",
            fill=True,
            fill_opacity=0.9,
            popup=f"<b>Existing EVCS</b><br>{name}",
        ).add_to(m)

  
    # POIs (LIGHT GRAY BACKGROUND)
 
    pois = pois[pois["cluster"] != -1].copy()
    pois = pois.sample(min(TOP_POIS, len(pois)), random_state=42)

    for _, r in pois.iterrows():
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=1,
            color="#999999",
            fill=True,
            fill_opacity=0.3,
        ).add_to(m)


    # CLUSTERS & RESULTS
 
    for _, r in zones.iterrows():
        popup = (
            f"<b>Cluster {int(r['cluster'])}</b><br>"
            f"POIs: {int(r['poi_count'])}<br>"
            f"ANN demand score: {r['demand_ann']:.3f}<br>"
            f"Distance to existing EVCS: {r['dist_to_existing_m']:.1f} m"
        )

        # GA SELECTED (FINAL RESULT)
        if int(r.get("selected_by_ga", 0)) == 1:
            folium.Marker(
                location=[r["lat"], r["lon"]],
                popup="<b>GA-selected EVCS location</b><br>" + popup,
                icon=folium.Icon(
                    color="red",
                    icon="flash",
                    prefix="fa"
                ),
            ).add_to(m)

        # DRL ILLUSTRATIVE PRIORITY 
        if r.get("drl_demo_rank", -1) > 0:
            folium.CircleMarker(
                location=[r["lat"], r["lon"]],
                radius=8,
                color="blue",
                fill=False,
                popup=(
                    f"<b>DRL illustrative priority</b><br>"
                    f"Rank: {int(r['drl_demo_rank'])}<br>" + popup
                ),
            ).add_to(m)

        # ALL CLUSTER CENTERS (BACKGROUND)
        folium.CircleMarker(
            location=[r["lat"], r["lon"]],
            radius=4,
            color="green",
            fill=False,
            opacity=0.4,
        ).add_to(m)

    # -------------------------------------------------
    # SAVE
    # -------------------------------------------------
    m.save(str(OUT_MAP))
    print("Final map saved:", OUT_MAP)

if __name__ == "__main__":
    main()

"""
Phased Deployment Heatmap
-------------------------
This script visualizes ANN-estimated EV charging demand and
assigns deployment phases based on GA optimization results.

Phase definitions:
- Phase 1: GA-selected EVCS locations (FINAL DECISION)
- Phase 2: High-demand clusters not selected by GA
- Phase 3: Remaining clusters (low priority)
"""

import pandas as pd
import folium
import branca.colormap as cm

# =====================================================
# INPUT / OUTPUT
# =====================================================
IN_PATH = "results/evcs_zones_ga_selected.csv"
OUT_PATH = "results/evcs_heatmap_phased.html"

# =====================================================
# LOAD
# =====================================================
df = pd.read_csv(IN_PATH)

# =====================================================
# CLEAN & VALIDATE
# =====================================================
df = df[df["cluster"] != -1].copy()

required_cols = ["lat", "lon", "demand_ann", "poi_count", "selected_by_ga"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    raise RuntimeError(f"Missing required columns: {missing}")

# =====================================================
# PHASE ASSIGNMENT (THESIS-ALIGNED)
# =====================================================
df["deployment_phase"] = "Phase 3"

# Phase 1: GA-selected (final optimized locations)
df.loc[df["selected_by_ga"] == 1, "deployment_phase"] = "Phase 1"

# Phase 2: High-demand but not selected by GA
non_ga = df[df["selected_by_ga"] == 0].copy()
if not non_ga.empty:
    thr = non_ga["demand_ann"].quantile(0.75)
    df.loc[
        (df["selected_by_ga"] == 0) & (df["demand_ann"] >= thr),
        "deployment_phase"
    ] = "Phase 2"

PHASE_COLORS = {
    "Phase 1": "#8B0000",   # dark red
    "Phase 2": "#555555",   # dark gray
    "Phase 3": "#DDDDDD"    # light gray
}

# =====================================================
# MAP INITIALIZATION
# =====================================================
m = folium.Map(
    location=[54.6872, 25.2797],
    zoom_start=12,
    tiles="cartodbpositron"
)

# =====================================================
# DEMAND COLOR SCALE (ANN OUTPUT)
# =====================================================
colormap = cm.LinearColormap(
    colors=["#DDDDDD", "#888888", "#8B0000"],
    vmin=df["demand_ann"].min(),
    vmax=df["demand_ann"].max(),
)
colormap.caption = "ANN-estimated EV Charging Demand"
colormap.add_to(m)

# =====================================================
# DRAW CLUSTERS
# =====================================================
for _, r in df.iterrows():
    folium.CircleMarker(
        location=[r["lat"], r["lon"]],
        radius=7 if r["deployment_phase"] == "Phase 1" else 5,
        color="black",
        fill=True,
        fill_color=PHASE_COLORS[r["deployment_phase"]],
        fill_opacity=0.85,
        popup=(
            f"<b>Cluster {int(r['cluster'])}</b><br>"
            f"ANN demand score: {r['demand_ann']:.3f}<br>"
            f"POIs: {int(r['poi_count'])}<br>"
            f"Deployment phase: {r['deployment_phase']}"
        )
    ).add_to(m)

# =====================================================
# SAVE
# =====================================================
m.save(OUT_PATH)

print("✅ Heatmap saved:", OUT_PATH)
print("✔ Phase 1:", (df["deployment_phase"] == "Phase 1").sum())
print("✔ Phase 2:", (df["deployment_phase"] == "Phase 2").sum())
print("✔ Phase 3:", (df["deployment_phase"] == "Phase 3").sum())

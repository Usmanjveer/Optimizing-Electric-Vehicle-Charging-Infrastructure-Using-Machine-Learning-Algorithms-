import pandas as pd
import numpy as np
from pathlib import Path


# REPRODUCIBILITY

np.random.seed(42)


# data used PATHS

IN_PATH = Path("results/evcs_zones_with_svm.csv")

OUT_FULL_PATH = Path("results/evcs_zones_ga_selected.csv")          # full dataset with selected_by_ga flag
OUT_SELECTED_PATH = Path("results/ga_selected_sites.csv")           # selected-only table (reviewer-friendly)
METRICS_PATH = Path("results/ga_metrics.txt")


# GA PARAMETERS

K_NEW_STATIONS = 20
GENERATIONS = 120
POP_SIZE = 120
MUTATION_RATE = 0.08

ALPHA_REDUNDANCY = 0.35
BETA_EXISTING = 0.25
GAMMA_SVM = 0.15          # small soft feasibility prior
MIN_NEW_NEW_M = 500       # in meters


# GEO UTILS

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def pairwise_min_dist_m(lats, lons):
    if len(lats) < 2:
        return 1e9
    md = 1e9
    for i in range(len(lats)):
        for j in range(i + 1, len(lats)):
            md = min(md, haversine_m(lats[i], lons[i], lats[j], lons[j]))
    return md


# FITNESS FUNCTION

def fitness(df, idxs):
    sub = df.iloc[idxs]

    demand_term = sub["demand_ann"].sum()
    svm_term = sub["svm_score"].mean()

    lats = sub["lat"].values
    lons = sub["lon"].values

    redundancy_penalty = 0.0
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            redundancy_penalty += 1.0 / (haversine_m(lats[i], lons[i], lats[j], lons[j]) + 1)

    existing_penalty = np.sum(
        1.0 / (sub["dist_to_existing_m"].fillna(2000).values + 1)
    )

    if pairwise_min_dist_m(lats, lons) < MIN_NEW_NEW_M:
        return -1e9

    return (
        demand_term
        + GAMMA_SVM * svm_term
        - ALPHA_REDUNDANCY * redundancy_penalty
        - BETA_EXISTING * existing_penalty
    )


# GA OPERATORS

def tournament_select(pop, scores, t=3):
    idxs = np.random.choice(len(pop), t, replace=False)
    return pop[idxs[np.argmax([scores[i] for i in idxs])]]

def mutate(ind, n_items):
    if np.random.rand() < MUTATION_RATE:
        ind[np.random.randint(len(ind))] = np.random.randint(n_items)
    return np.unique(ind)

def enforce_length(ind, K, n_items):
    """Ensure chromosome has exactly K unique indices."""
    ind = np.unique(ind)
    if len(ind) < K:
        extra = np.setdiff1d(np.arange(n_items), ind)
        add = np.random.choice(extra, K - len(ind), replace=False)
        ind = np.concatenate([ind, add])
    elif len(ind) > K:
        ind = np.random.choice(ind, K, replace=False)
    return np.unique(ind)


# MAIN

def main():
    df = pd.read_csv(IN_PATH)


    # FEASIBILITY FILTER (SOFT)
 
    cutoff = df["svm_score"].quantile(0.30)
    candidates = df[df["svm_score"] >= cutoff].copy().reset_index(drop=True)

    if len(candidates) < 2:
        raise RuntimeError(" Too few candidates for GA")

    K = min(K_NEW_STATIONS, len(candidates))
    n_items = len(candidates)

    print(f"\nGA candidates: {n_items} | Selecting K={K}")

 
    # INITIAL POPULATION
  
    pop = []
    while len(pop) < POP_SIZE:
        ind = np.random.choice(n_items, K, replace=False)
        pop.append(ind)

    best_score = -1e18
    best_ind = None

 
    # EVOLUTION

    for g in range(1, GENERATIONS + 1):
        scores = [fitness(candidates, ind) for ind in pop]

        idx = int(np.argmax(scores))
        if scores[idx] > best_score:
            best_score = scores[idx]
            best_ind = pop[idx].copy()

        new_pop = []
        for _ in range(POP_SIZE):
            p1 = tournament_select(pop, scores)
            p2 = tournament_select(pop, scores)

            child = np.unique(np.concatenate([p1, p2]))

            child = mutate(child, n_items)
            child = enforce_length(child, K, n_items)

            new_pop.append(child)

        pop = new_pop

        if g % 20 == 0:
            print(f"Gen {g:3d} | Best fitness = {best_score:.4f}")


    # FINAL RESULTS

    selected = candidates.iloc[best_ind].copy()
    selected["selected_by_ga"] = 1

    df["selected_by_ga"] = 0
    df.loc[df["cluster"].isin(selected["cluster"]), "selected_by_ga"] = 1

    # Save full dataset with flag
    df.to_csv(OUT_FULL_PATH, index=False)

    # Save selected-only table
    selected_out = selected[["cluster", "lat", "lon", "demand_ann", "dist_to_existing_m"]].copy()
    selected_out = selected_out.sort_values("demand_ann", ascending=False)
    selected_out.to_csv(OUT_SELECTED_PATH, index=False)

  
    # METRICS (FOR REVIEWER)
   
    demand_sum = selected["demand_ann"].sum()
    min_dist = pairwise_min_dist_m(selected["lat"].values, selected["lon"].values)

    with open(METRICS_PATH, "w") as f:
        f.write(f"K selected: {K}\n")
        f.write(f"Best GA fitness: {best_score:.4f}\n")
        f.write(f"Sum demand_ann (selected): {demand_sum:.4f}\n")
        f.write(f"Mean demand_ann: {selected['demand_ann'].mean():.4f}\n")
        f.write(f"Mean distance to existing EVCS: {selected['dist_to_existing_m'].mean():.2f} m\n")
        f.write(f"Minimum inter-station distance: {min_dist:.2f} m\n")

    print("\nGA Optimization Completed")
    print(selected_out.head(10))
    print("\nSaved full output:", OUT_FULL_PATH)
    print("Saved selected-only table:", OUT_SELECTED_PATH)
    print("Saved metrics:", METRICS_PATH)

if __name__ == "__main__":
    main()

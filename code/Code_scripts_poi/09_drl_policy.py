"""
Conceptual DRL module

This module demonstrates how a reinforcement learning policy
could be applied for adaptive EVCS planning.

IMPORTANT:
- This module is illustrative only.
- It does NOT affect final site selection.
- Genetic Algorithm results remain authoritative.
"""

import pandas as pd
import numpy as np
from pathlib import Path


# REPRODUCIBILITY

np.random.seed(42)


# PATHS

IN_PATH = Path("results/evcs_zones_ga_selected.csv")
OUT_PATH = Path("results/evcs_zones_drl_policy.csv")


# DRL PARAMETERS (ILLUSTRATIVE ONLY)

K = 10                 # number of stations to illustrate
EPISODES = 800
ALPHA = 0.15           # learning rate
GAMMA = 0.85           # discount factor
EPSILON = 0.15         # exploration rate

def main():
    df = pd.read_csv(IN_PATH).copy()

    # Candidate zones (based on GA output)
 
    candidates = df.sort_values(
        ["selected_by_ga", "demand_ann"],
        ascending=False
    ).reset_index(drop=True)

    # Limit state space for demonstration
    candidates = candidates.head(3 * K)

    N = len(candidates)
    if N < K:
        raise ValueError("Not enough candidate zones for DRL illustration.")

   
    # Q-table definition
    # State: number of stations placed (0..K)
    # Action: index of candidate zone

    Q = np.zeros((K + 1, N), dtype=float)


    # TRAINING LOOP (ILLUSTRATIVE)
    
    for ep in range(EPISODES):
        selected = set()
        s = 0

        while s < K:
            # ε-greedy action selection
            if np.random.rand() < EPSILON:
                a = np.random.randint(0, N)
            else:
                a = int(np.argmax(Q[s]))

            if a in selected:
                # Penalize repeated selection
                r = -0.2
            else:
                # Reward = demand benefit – proximity penalty
                d = float(candidates.loc[a, "demand_ann"])
                ex = candidates.loc[a, "dist_to_existing_m"]
                ex_pen = 0.0 if pd.isna(ex) else 1.0 / (ex + 1.0)

                r = d - 0.10 * ex_pen
                selected.add(a)
                s += 1

            best_next = 0.0 if s >= K else float(np.max(Q[s]))
            Q[s - 1 if s > 0 else 0, a] = (
                (1 - ALPHA) * Q[s - 1 if s > 0 else 0, a]
                + ALPHA * (r + GAMMA * best_next)
            )

    # GREEDY POLICY (ILLUSTRATIVE OUTPUT)
  
    chosen = []
    selected = set()
    s = 0

    while s < K:
        a = int(np.argmax(Q[s]))
        if a not in selected:
            chosen.append(a)
            selected.add(a)
            s += 1
        else:
            # Fallback selection
            for j in range(N):
                if j not in selected:
                    chosen.append(j)
                    selected.add(j)
                    s += 1
                    break

    # OUTPUT (ANNOTATION ONLY)

    df["drl_demo_rank"] = -1
    for rank, idx in enumerate(chosen):
        cl = candidates.loc[idx, "cluster"]
        df.loc[df["cluster"] == cl, "drl_demo_rank"] = rank + 1

    df.to_csv(OUT_PATH, index=False)

    print("\n DRL MODULE (CONCEPTUAL ONLY)")
    print("Top illustrative DRL-ranked clusters:")
    print(candidates.iloc[chosen][["cluster", "demand_ann"]])
    print("\nSaved:", OUT_PATH)

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error


# Data used PATHS

IN_PATH = Path("results/evcs_cluster_features.csv")
OUT_PATH = Path("results/evcs_zones_with_ann.csv")

def main():
    df = pd.read_csv(IN_PATH).copy()

    # TARGET (PROXY, NORMALIZED)
 
    y = df["demand_proxy"].astype(float).values
    y = (y - y.min()) / (y.max() - y.min() + 1e-9)

   
    # FEATURES 
 
    feature_cols = [
        "education","work","leisure","retail",
        "religion","transport","other",
        "dist_to_existing_m"
    ]

    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0

    X = df[feature_cols].fillna(0).values

  
    # TRAIN / TEST (STABILITY ONLY)
   
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

   
    # ANN MODEL
  
    ann = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        max_iter=1500,
        random_state=42,
        early_stopping=True
    )

    ann.fit(X_train_s, y_train)

  
    # EVALUATION (MAE ONLY)
  
    y_pred_test = ann.predict(X_test_s)
    mae = mean_absolute_error(y_test, y_pred_test)

    print("\nANN Demand Representation Model")
    print("MAE (normalized proxy):", round(mae, 4))

 
    # APPLY TO ALL CLUSTERS
   
    df["demand_ann"] = ann.predict(scaler.transform(X))

    # Normalize output for consistency
    mn, mx = df["demand_ann"].min(), df["demand_ann"].max()
    df["demand_ann"] = (df["demand_ann"] - mn) / (mx - mn + 1e-9)

    df = df.sort_values("demand_ann", ascending=False)
    df.to_csv(OUT_PATH, index=False)

    print("\nTop demand clusters (ANN):")
    print(df[["cluster","demand_proxy","demand_ann","dist_to_existing_m"]].head(10))
    print("\nSaved:", OUT_PATH)

if __name__ == "__main__":
    main()

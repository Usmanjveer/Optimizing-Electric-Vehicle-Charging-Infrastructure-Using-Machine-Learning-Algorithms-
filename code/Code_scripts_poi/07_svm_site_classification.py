import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# DAta used PATHs

IN_PATH = Path("results/evcs_zones_with_ann.csv")
OUT_PATH = Path("results/evcs_zones_with_svm.csv")
METRICS_PATH = Path("results/svm_metrics.txt")


# PARAMETERS Were used

TOP_DEMAND_Q = 0.60          # top 40% demand considered suitable
MIN_DIST_EXISTING_M = 250    # minimum distance to existing EVCS


# MAIN

def main():
    df = pd.read_csv(IN_PATH).copy()

 
    # 1. RULE-BASED SUITABILITY LABELS (PROXY)
 
    demand_thr = df["demand_ann"].quantile(TOP_DEMAND_Q)

    df["label_suitable"] = (
        (df["demand_ann"] >= demand_thr) &
        (
            df["dist_to_existing_m"].isna() |
            (df["dist_to_existing_m"] >= MIN_DIST_EXISTING_M)
        )
    ).astype(int)

 
    # 2. SVM INPUT FEATURES 

    feature_cols = [
        "education",
        "work",
        "leisure",
        "retail",
        "religion",
        "transport",
        "other",
        "dist_to_existing_m"
    ]

    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0

    X = df[feature_cols].fillna(0.0).values
    y = df["label_suitable"].values

 
    # 3. TRAIN / TEST SPLIT (TRANSPARENCY)
   
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

  
    # 4. SVM MODEL

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=2.0,
            gamma="scale",
            probability=True,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    # 5. PROXY EVALUATION (NOT CLAIMED AS GROUND TRUTH)

    y_test_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_test_pred)

    with open(METRICS_PATH, "w") as f:
        f.write(f"SVM proxy accuracy: {acc:.4f}\n")
        f.write("Labels are rule-based suitability proxies, not ground truth.\n")

    print("\nSVM proxy accuracy:", round(acc, 4))
    print("Saved metrics to:", METRICS_PATH)

    # 6. APPLY MODEL TO ALL ZONES (FOR GA)
  
    df["svm_score"] = model.decision_function(X)
    df["svm_probability"] = model.predict_proba(X)[:, 1]
    df["svm_prediction"] = model.predict(X)

    # 7. SORT & SAVE
   
    df = df.sort_values(
        ["svm_score", "demand_ann"],
        ascending=False
    )

    df.to_csv(OUT_PATH, index=False)

    print("\nTop 15 candidate zones:")
    print(
        df[
            [
                "cluster",
                "demand_ann",
                "svm_prediction",
                "svm_probability",
                "dist_to_existing_m"
            ]
        ].head(15)
    )

    print("\n Saved:", OUT_PATH)


if __name__ == "__main__":
    main()


import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, r2_score
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def get_zone(osmolarity):
    """
    Returns the MX3 Zone label based on absolute osmolarity.
    Zone 1 (Hydrated): < 65
    Zone 2 (Mild): 65 - 100
    Zone 3 (Moderate): 100 - 150
    Zone 4 (Severe): > 150
    """
    if osmolarity < 65:
        return "1_Hydrated"
    elif osmolarity < 100:
        return "2_Mild"
    elif osmolarity < 150:
        return "3_Moderate"
    else:
        return "4_Severe"

def run_zone_prediction_experiment():
    print("=========================================================")
    print("   Absolute Zone Prediction (Strategy A - Calibration)")
    print("=========================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected - Copy.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    
    # 2. Filter Outliers
    outliers = ["p9_s7", "p9_s8"]
    df = df[~df["SessionID"].isin(outliers)].reset_index(drop=True)
    
    # 3. Features (Selected)
    features = ["Delta_OD_940nm", "Delta_OD_610nm", "Delta_OD_705nm", "NIR_Contrast_940_810"]
    X = df[features].values
    y_delta = df["Delta_Osmolarity"].values
    
    # Get Absolute Baselines (T0) and Finals (T1)
    # Note: The CSV has Osm_T0 and Osm_T1 columns
    t0_osm = df["Osm_T0"].values
    t1_osm_actual = df["Osm_T1"].values
    
    # 4. Train Delta Predictor (Regression)
    # We use Ridge because it was decently stable/simple
    # or Random Forest (v13 style)
    # Let's test Ridge first for simplicity on small data
    model = Ridge(alpha=1.0)
    scaler = StandardScaler()
    
    loo = LeaveOneOut()
    
    y_delta_pred = []
    
    for train_idx, test_idx in loo.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y_delta[train_idx], y_delta[test_idx]
        
        # Scale
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # Fit
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        y_delta_pred.append(pred[0])
        
    y_delta_pred = np.array(y_delta_pred)
    
    # 5. Calculate Absolute Predictions
    # Formula: Pred_T1 = Actual_T0 + Predicted_Delta
    t1_osm_pred = t0_osm + y_delta_pred
    
    # 6. Map to Zones
    actual_zones = [get_zone(x) for x in t1_osm_actual]
    pred_zones = [get_zone(x) for x in t1_osm_pred]
    
    # 7. Evaluate
    acc = accuracy_score(actual_zones, pred_zones)
    r2_delta = r2_score(y_delta, y_delta_pred)
    
    print(f"\nModel: Ridge Regression (Delta Prediction)")
    print(f"Regression R2 (Delta): {r2_delta:.3f}")
    print(f"Zone Accuracy: {acc:.2%} ({sum(1 for a, p in zip(actual_zones, pred_zones) if a == p)}/{len(actual_zones)})")
    
    print("\nConfusion Matrix:")
    labels = sorted(list(set(actual_zones + pred_zones)))
    cm = confusion_matrix(actual_zones, pred_zones, labels=labels)
    
    # Print nicely
    print(f"{'':<15} {'Predicted':<30}")
    print(f"{'Actual':<15} " + " ".join([f"{l:<10}" for l in labels]))
    for i, label in enumerate(labels):
        row_str = " ".join([f"{val:<10}" for val in cm[i]])
        print(f"{label:<15} {row_str}")

    # Analyze Mistakes
    print("\nDetailed Mistakes:")
    print(f"{'SessionID':<10} {'T0':<6} {'T1_Act':<8} {'T1_Pred':<8} {'Zone_Act':<12} {'Zone_Pred':<12} {'Status'}")
    for i in range(len(df)):
        sid = df.loc[i, "SessionID"]
        correct = actual_zones[i] == pred_zones[i]
        status = "OK" if correct else "MISS"
        print(f"{sid:<10} {t0_osm[i]:<6.0f} {t1_osm_actual[i]:<8.0f} {t1_osm_pred[i]:<8.1f} {actual_zones[i]:<12} {pred_zones[i]:<12} {status}")

    # Save
    res_df = pd.DataFrame({
        "SessionID": df["SessionID"],
        "Osm_T0": t0_osm,
        "Osm_T1_Actual": t1_osm_actual,
        "Delta_Actual": y_delta,
        "Delta_Pred": y_delta_pred,
        "Osm_T1_Pred": t1_osm_pred,
        "Zone_Actual": actual_zones,
        "Zone_Pred": pred_zones
    })
    output_path = os.path.join(config.OUTPUT_DIR, "zone_prediction_results.csv")
    res_df.to_csv(output_path, index=False)
    print("\nResults saved to:", output_path)

if __name__ == "__main__":
    run_zone_prediction_experiment()

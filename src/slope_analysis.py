
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def calculate_slopes(df):
    """
    Calculates slope features based on adjacent wavelengths.
    Slope = (OD_w2 - OD_w1) / (w2 - w1) -> Or just Difference if uniform spacing?
    Since spacing varies (25nm, 30nm, 50nm), we should normalize by wavelength difference 
    if we want true derivative. However, raw difference is often robust enough.
    Let's calculate raw difference to keep units effectively in "OD".
    """
    
    # 1. Slope around 610nm (Hemoglobin)
    # 585 -> 610
    df["Slope_610_Lead"] = df["Delta_OD_610nm"] - df["Delta_OD_585nm"]
    # 610 -> 645
    df["Slope_610_Lag"]  = df["Delta_OD_645nm"] - df["Delta_OD_610nm"]
    
    # 2. Slope around 705nm (Hemoglobin)
    # 680 -> 705
    df["Slope_705_Lead"] = df["Delta_OD_705nm"] - df["Delta_OD_680nm"]
    # 705 -> 730
    df["Slope_705_Lag"]  = df["Delta_OD_730nm"] - df["Delta_OD_705nm"]
    
    # 3. Slopes in NIR Water Band (800nm - 940nm +)
    # 810 -> 860
    df["Slope_860_810"] = df["Delta_OD_860nm"] - df["Delta_OD_810nm"]
    # 860 -> 900
    df["Slope_900_860"] = df["Delta_OD_900nm"] - df["Delta_OD_860nm"]
    # 900 -> 940
    df["Slope_940_900"] = df["Delta_OD_940nm"] - df["Delta_OD_900nm"]
    
    # Combined Sets
    feature_sets = {}
    
    feature_sets["Slope_610_Only"] = ["Slope_610_Lead", "Slope_610_Lag"]
    feature_sets["Slope_705_Only"] = ["Slope_705_Lead", "Slope_705_Lag"]
    feature_sets["Slope_NIR_Only"] = ["Slope_860_810", "Slope_900_860", "Slope_940_900"]
    
    feature_sets["All_Slopes"] = (
        feature_sets["Slope_610_Only"] + 
        feature_sets["Slope_705_Only"] + 
        feature_sets["Slope_NIR_Only"]
    )
    
    # Baseline Features (for comparison/hybrid)
    selected_features = [
        "Delta_OD_940nm", "Delta_OD_610nm", "Delta_OD_705nm", "NIR_Contrast_940_810"
    ]
    
    feature_sets["Selected_Only"] = selected_features
    feature_sets["Hybrid (Selected + Slopes)"] = selected_features + feature_sets["All_Slopes"]
    
    return df, feature_sets

def run_experiment():
    print("=========================================================")
    print("   Slope Feature Analysis (Filtered: No p9_s7/p9_s8)")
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
    print(f"Dataset Size: {len(df)} (Filtered)")
    
    # 3. Feature Engineering
    df, feature_sets = calculate_slopes(df)
    
    # 4. Define Models
    models = {
        "Ridge": Ridge(alpha=1.0),
        "SVR": SVR(kernel='rbf', C=10, epsilon=0.1),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=3)
    }
    
    # 5. Run Comparison
    results = []
    
    # Leave-One-Out CV
    loo = LeaveOneOut()
    
    for fs_name, features in feature_sets.items():
        print(f"\nProcessing Feature Set: {fs_name} ({len(features)} features)...")
        
        X = df[features].values
        y = df["Delta_Osmolarity"].values
        
        scaler = StandardScaler()
        
        for model_name, model in models.items():
            y_true_all, y_pred_all = [], []
            
            for train_idx, test_idx in loo.split(X):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                # Scale
                X_train = scaler.fit_transform(X_train)
                X_test = scaler.transform(X_test)
                
                # Train/Predict
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                
                y_true_all.append(y_test[0])
                y_pred_all.append(pred[0])
            
            r2 = r2_score(y_true_all, y_pred_all)
            rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
            
            print(f"  > {model_name}: R2={r2:.3f}, RMSE={rmse:.3f}")
            results.append({
                "Feature Set": fs_name,
                "Model": model_name,
                "R2": r2,
                "RMSE": rmse
            })
            
    # 6. Save Results
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values(by="R2", ascending=False)
    
    output_path = os.path.join(config.OUTPUT_DIR, "slope_analysis_results.csv")
    res_df.to_csv(output_path, index=False)
    print("\n--- Final Ranking ---")
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    run_experiment()

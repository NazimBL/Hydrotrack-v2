
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def analyze_window_v14():
    print("---------------------------------------------------")
    print("   Window Analysis v14 (AC/DC Features)")
    print("   Models: Random Forest, SVM (SVR)")
    print("   Validation: Leave-One-Group-Out (Strict GroupKFold)")
    print("---------------------------------------------------")
    
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_windowed_v14.csv")
    if not os.path.exists(input_file):
        print("Dataset v14 not found!")
        return

    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} windows from {df['SessionID'].nunique()} sessions.")

    # ---------------------------------------------------------
    # 1. Feature Importance / Selection Analysis
    # ---------------------------------------------------------
    print("\n--- Feature Analysis (Correlation & Consistency) ---")
    
    # Identify feature types
    all_cols = [c for c in df.columns if "Delta_" in c and c != "Delta_Osmolarity"]
    
    # Calculate metrics
    results = []
    for col in all_cols:
        r, p = pearsonr(df[col], df['Delta_Osmolarity'])
        
        # Direction Consistency (Per Session Average)
        # We aggregate by session first to be fair
        session_means = df.groupby("SessionID")[col].mean()
        # Assume Positive direction if r>0
        target_sign = 1 if r > 0 else -1
        consistent = np.sum(np.sign(session_means) == target_sign)
        consistency = (consistent / len(session_means)) * 100
        
        results.append({
            "Feature": col,
            "Type": col.split('_')[1], # Mean, Std, P2P, Power
            "Wavelength": col.split('_')[-1],
            "Correlation": r,
            "Consistency": consistency
        })
        
    res_df = pd.DataFrame(results).sort_values("Correlation", ascending=False)
    
    # Save Feature Report
    res_df.to_csv(os.path.join(config.OUTPUT_DIR, "v14_feature_metrics.csv"), index=False)
    print("Top 10 Features:")
    print(res_df.head(10).to_string(index=False))
    
    # ---------------------------------------------------------
    # 2. Model Comparison (DC vs AC vs Combined)
    # ---------------------------------------------------------
    print("\n--- Model Comparison (LOGO CV) ---")
    
    # Define Feature Sets
    dc_cols = [c for c in all_cols if "Mean" in c or "Contrast" in c or "Cgreen" in c]
    ac_cols = [c for c in all_cols if "Std" in c or "P2P" in c or "ACDC" in c or "Power" in c]
    combined_cols = dc_cols + ac_cols
    
    experiments = {
        "A: DC Only": dc_cols,
        "B: AC Only": ac_cols,
        "C: Combined": combined_cols,
        # Selected Features from v13 logic
        "D: Top Selected (DC)": ["Delta_Mean_940nm", "Delta_Mean_610nm", "Delta_Mean_705nm", "NIR_Contrast_940_810"]
    }
    
    # Define Models
    models = {
        "RandomForest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVR(kernel='rbf', C=10, epsilon=0.1))
    }

    # Validation Strategy
    logo = LeaveOneGroupOut()
    groups = df['SessionID']
    y = df['Delta_Osmolarity'].values
    
    model_results = []
    
    for model_name, model_inst in models.items():
        print(f"\nrunning {model_name}...")
        for exp_name, feats in experiments.items():
            # Check missing
            valid_feats = [f for f in feats if f in df.columns]
            if not valid_feats:
                continue
                
            X = df[valid_feats].values
            
            y_true_all, y_pred_all = [], []
            
            # Cross Validation
            for train_idx, test_idx in logo.split(X, y, groups):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                model_inst.fit(X_train, y_train)
                preds = model_inst.predict(X_test)
                
                y_true_all.extend(y_test)
                y_pred_all.extend(preds)
                
            r2 = r2_score(y_true_all, y_pred_all)
            rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
            
            model_results.append({
                "Model": model_name,
                "Experiment": exp_name,
                "R2": r2,
                "RMSE": rmse,
                "NumFeatures": len(valid_feats)
            })
        
    res_model_df = pd.DataFrame(model_results)
    print("\nSummary Results:")
    print(res_model_df.to_string(index=False))

    # Plot Best Model (Scatter)
    best_idx = res_model_df['RMSE'].idxmin()
    best_row = res_model_df.loc[best_idx]
    print(f"\nBest Overall: {best_row['Model']} - {best_row['Experiment']} (RMSE={best_row['RMSE']:.2f})")

if __name__ == "__main__":
    analyze_window_v14()


import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def p9_analysis_v12():
    print("---------------------------------------------------")
    print("   Analysis of v12 (Corrected + Features)")
    print("---------------------------------------------------")
    
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected.csv")
    if not os.path.exists(input_file):
        print("Dataset v12 not found!")
        return

    df_full = pd.read_csv(input_file)
    
    # FILTER FOR p9
    df = df_full[df_full['SessionID'].str.startswith('p9')].reset_index(drop=True)
    print(f"Loaded p9 sessions: {len(df)}")
    
    # 1. Sign Consistency (940nm)
    # With correction, we expect 100% Positive
    d940 = df["Delta_OD_940nm"]
    neg_count = len(d940[d940 < 0]) 
    priv_count = len(d940[d940 > 0])
    
    print("\n--- p9 Consistency Check (Delta OD 940nm) ---")
    print(f"Negative (<0): {neg_count} ({neg_count/len(df)*100:.1f}%)")
    print(f"Positive (>0): {priv_count} ({priv_count/len(df)*100:.1f}%)")
    
    # Check p9_s9 value specifically
    s9 = df[df['SessionID'] == 'p9_s9']
    if not s9.empty:
        val = s9['Delta_OD_940nm'].values[0]
        print(f"p9_s9 Delta OD 940nm: {val:.4f} ({'Correct' if val > 0 else 'Incorrect'})")

    # 2. Correlation Analysis
    print("\n--- Correlation Analysis ---")
    feature_cols = [c for c in df.columns if "Delta_OD_" in c]
    wavelengths = [int(c.split('_')[-1].replace('nm','')) for c in feature_cols]
    
    corrs = []
    for col in feature_cols:
        r, p = pearsonr(df[col], df['Delta_Osmolarity'])
        corrs.append(r)
        
    d940_idx = np.where(np.array(wavelengths) == 940)[0][0]
    print(f"Correlation at 940nm: {corrs[d940_idx]:.3f}")
    
    # Check Cgreen and Cred
    print(f"\n--- Hemodynamic Features ---")
    if "Cgreen" in df.columns and "Cred" in df.columns:
        r_green, p_green = pearsonr(df["Cgreen"], df['Delta_Osmolarity'])
        r_red, p_red = pearsonr(df["Cred"], df['Delta_Osmolarity'])
        print(f"Cgreen Correlation: {r_green:.3f} (p={p_green:.3f})")
        print(f"Cred Correlation:   {r_red:.3f} (p={p_red:.3f})")
    
    # 3. Ridge Regression (LOO-CV)
    print("\n--- Ridge Regression (LOOCV) - Standard Features ---")
    # Using Standard features first
    X = df[feature_cols].values
    y = df['Delta_Osmolarity'].values
    
    # Scale
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_std[X_std==0] = 1
    X_scaled = (X - X_mean) / X_std
    
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    model = Ridge(alpha=1.0)
    
    for train_index, test_index in loo.split(X_scaled):
        model.fit(X_scaled[train_index], y[train_index])
        y_pred.append(model.predict(X_scaled[test_index])[0])
        y_true.append(y[test_index][0])
        
    r2_std = r2_score(y_true, y_pred)
    rmse_std = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"Standard Features R²: {r2_std:.3f}")
    
    # 4. Ridge Regression with Hemodynamic Features
    print("\n--- Ridge Regression (LOOCV) - WITH Hemodynamic Features ---")
    # Add Cgreen and Cred to features
    hemo_cols = ["Cgreen", "Cred"]
    X_hemo = df[feature_cols + hemo_cols].values
    
    X_mean_h = np.mean(X_hemo, axis=0)
    X_std_h = np.std(X_hemo, axis=0)
    X_std_h[X_std_h==0] = 1
    X_scaled_h = (X_hemo - X_mean_h) / X_std_h
    
    y_true_h, y_pred_h = [], []
    model_h = Ridge(alpha=1.0)
    
    for train_index, test_index in loo.split(X_scaled_h):
        model_h.fit(X_scaled_h[train_index], y[train_index])
        y_pred_h.append(model_h.predict(X_scaled_h[test_index])[0])
        y_true_h.append(y[test_index][0])
        
    r2_hemo = r2_score(y_true_h, y_pred_h)
    rmse_hemo = np.sqrt(mean_squared_error(y_true_h, y_pred_h))
    
    print(f"With Hemo Features R²: {r2_hemo:.3f}")
    print(f"RMSE Improvement: {rmse_std:.2f} -> {rmse_hemo:.2f}")

if __name__ == "__main__":
    p9_analysis_v12()

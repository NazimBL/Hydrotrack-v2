
import pandas as pd
import numpy as np
import os
import sys
from sklearn.linear_model import Ridge
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import pearsonr

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def detailed_analysis():
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v9.csv")
    if not os.path.exists(input_file):
        print("Dataset v6 not found!")
        return

    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} sessions.")

    # 1. Prepare Features
    # -------------------
    # Band features
    feature_cols = [c for c in df.columns if "Delta_OD_" in c]
    # Parse wavelengths
    wavelengths = [int(c.split('_')[-1].replace('nm','')) for c in feature_cols]
    
    # Sort
    idx = np.argsort(wavelengths)
    wavelengths = np.array(wavelengths)[idx]
    feature_cols = np.array(feature_cols)[idx]
    
    X_raw = df[feature_cols].values
    y = df['Delta_Osmolarity'].values
    session_ids = df['SessionID'].values

    # 2. Outlier Removal (Spectral Z-score)
    # -------------------
    # Calculate Z-score for each feature across sessions
    # (X - mean) / std
    X_z = (X_raw - np.mean(X_raw, axis=0)) / np.std(X_raw, axis=0)
    
    # Mean Absolute Z-score per session
    mean_abs_z = np.mean(np.abs(X_z), axis=1)
    
    # Threshold = 2.0 (Extreme outliers)
    threshold = 2.0
    mask = mean_abs_z < threshold
    
    outliers = session_ids[~mask]
    if len(outliers) > 0:
        print(f"\n--- Removing Outliers (> {threshold} sigma) ---")
        for oid, z_val in zip(outliers, mean_abs_z[~mask]):
            print(f"  {oid}: Mean Z={z_val:.2f}")
    else:
        print("\n--- No outliers detected ---")
        
    X = X_raw[mask]
    y = y[mask]
    sessions_kept = session_ids[mask]
    df_clean = df[mask].reset_index(drop=True)
    
    print(f"Sessions remaining: {len(X)}")

    # 3. Correlation Spectrum
    # -------------------
    print("\n--- Correlation Analysis (Pearson) ---")
    print(f"{'Feature':<20} | {'Corr':<6} | {'P-Value':<8}")
    print("-" * 40)
    
    corrs = []
    for col in feature_cols:
        r, p = pearsonr(df_clean[col], df_clean['Delta_Osmolarity'])
        corrs.append(r)
        # print(f"{col:<20} | {r:.3f}  | {p:.3f}")

    # Specific check for NIR Contrast D940-860
    # Note: NIR_Contrast_940_860 is already in v6 csv, but let's recompute to be safe/consistent
    # or just use column
    if "NIR_Contrast_940_860" in df_clean.columns:
        r_nir, p_nir = pearsonr(df_clean["NIR_Contrast_940_860"], df_clean['Delta_Osmolarity'])
        print(f"{'NIR_940_860':<20} | {r_nir:.3f}  | {p_nir:.3f}")
    else:
        print("NIR_Contrast_940_860 column missing.")

    # 4. Ridge Regression (LOO-CV)
    # -------------------
    print("\n--- Ridge Regression (LOOCV) ---")
    
    # Normalize features? Ridge benefits from scaling.
    # However, these are Delta ODs on same scale. 
    # Let's simple standard scale for regression stability.
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_std[X_std==0] = 1 # avoid div by zero
    X_scaled = (X - X_mean) / X_std
    
    loo = LeaveOneOut()
    y_true = []
    y_pred = []
    coefficients = []
    
    # Alpha param? Default 1.0
    model = Ridge(alpha=1.0)
    
    for train_index, test_index in loo.split(X_scaled):
        X_train, X_test = X_scaled[train_index], X_scaled[test_index]
        y_train, y_test = y[train_index], y[test_index]
        
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        
        y_true.append(y_test[0])
        y_pred.append(pred)
        coefficients.append(model.coef_)
        
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    print(f"R² Score (LOOCV): {r2:.3f}")
    print(f"RMSE (LOOCV): {rmse:.2f} mOsm/L")
    
    # Confidence Interval?
    # Simple bootstrapping of residuals or standard error of prediction?
    # Let's print range of predictions vs truth
    
    # Analyze Coefficients
    mean_coefs = np.mean(coefficients, axis=0)
    # Most important bands?
    print("\nTop 3 Bands (by Ridge Coef Magnitude):")
    coef_indices = np.argsort(np.abs(mean_coefs))[::-1]
    for idx in coef_indices[:3]:
        nm = wavelengths[idx]
        val = mean_coefs[idx]
        print(f"  {nm}nm: {val:.3f}")
        
    # Conclusion
    if r2 > 0.2:
        print("\nCONCLUSION: Multivariate signal Detected (Ridge R² > 0.2).")
    else:
        print("\nCONCLUSION: Signal too weak (Ridge R² <= 0.2).")

if __name__ == "__main__":
    detailed_analysis()

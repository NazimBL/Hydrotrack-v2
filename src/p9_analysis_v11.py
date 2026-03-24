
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

def p9_analysis_v11():
    print("---------------------------------------------------")
    print("   Analysis of v11 (Baseline + SNV)")
    print("---------------------------------------------------")
    
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v11_baseline_snv.csv")
    if not os.path.exists(input_file):
        print("Dataset v11 not found!")
        return

    df_full = pd.read_csv(input_file)
    
    # FILTER FOR p9
    df = df_full[df_full['SessionID'].str.startswith('p9')].reset_index(drop=True)
    print(f"Loaded p9 sessions: {len(df)}")
    
    # 1. Sign Consistency (940nm)
    # We enforce Delta Osm > 0.
    # Majority direction in v10 was Positive Delta OD.
    # Let's see what it is here.
    
    d940 = df["Delta_OD_940nm"]
    neg_count = len(d940[d940 < 0]) 
    priv_count = len(d940[d940 > 0])
    
    print("\n--- p9 Consistency Check (Delta OD 940nm) ---")
    print(f"Negative (<0): {neg_count} ({neg_count/len(df)*100:.1f}%)")
    print(f"Positive (>0): {priv_count} ({priv_count/len(df)*100:.1f}%)")
    
    majority_sign = 1 if priv_count >= neg_count else -1
    print(f"Majority Direction: {'Positive' if majority_sign > 0 else 'Negative'}")
    
    print("\n--- Inconsistent Samples (Opposite to Majority) ---")
    inconsistent = df[np.sign(df["Delta_OD_940nm"]) != majority_sign]
    if not inconsistent.empty:
        print(inconsistent[["SessionID", "Delta_Osmolarity", "Delta_OD_940nm"]])
    else:
        print("None! All consistent.")

    # 2. Spectral Plot
    feature_cols = [c for c in df.columns if "Delta_OD_" in c]
    wavelengths = [int(c.split('_')[-1].replace('nm','')) for c in feature_cols]
    idx = np.argsort(wavelengths)
    wavelengths = np.array(wavelengths)[idx]
    feature_cols = np.array(feature_cols)[idx]
    
    plt.figure(figsize=(10, 6))
    norm = plt.Normalize(df['Delta_Osmolarity'].min(), df['Delta_Osmolarity'].max())
    cmap = plt.cm.viridis
    
    for _, row in df.iterrows():
        y = row[feature_cols].values.astype(float)
        # Highlight inconsistent ones with dashed lines?
        style = '--' if np.sign(row["Delta_OD_940nm"]) != majority_sign else '-'
        alpha = 1.0 if np.sign(row["Delta_OD_940nm"]) != majority_sign else 0.5
        
        color = cmap(norm(row['Delta_Osmolarity']))
        plt.plot(wavelengths, y, marker='o', linestyle=style, alpha=alpha, color=color, label=row['SessionID'] if style=='--' else "")
        
    plt.title("p9 Delta OD (Baseline+SNV) Spectra")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Delta Normalized OD")
    plt.legend()
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, label="Delta Osmolarity", ax=plt.gca())
    plt.grid(True, alpha=0.3)
    
    plot_path = os.path.join(config.OUTPUT_DIR, "plots", "p9_spectra_v11.png")
    if not os.path.exists(os.path.dirname(plot_path)):
        os.makedirs(os.path.dirname(plot_path))
    plt.savefig(plot_path)
    print(f"Saved plot to {plot_path}")
    plt.close()

    # 3. Correlation Spectrum
    print("\n--- Correlation Analysis ---")
    corrs = []
    for col in feature_cols:
        r, p = pearsonr(df[col], df['Delta_Osmolarity'])
        corrs.append(r)
        
    d940_idx = np.where(wavelengths == 940)[0][0]
    print(f"Correlation at 940nm: {corrs[d940_idx]:.3f}")
    
    # 4. Ridge Regression (LOO-CV)
    print("\n--- Ridge Regression (LOOCV) ---")
    X = df[feature_cols].values
    y = df['Delta_Osmolarity'].values
    
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_std[X_std==0] = 1
    X_scaled = (X - X_mean) / X_std
    
    loo = LeaveOneOut()
    y_true, y_pred = [], []
    
    model = Ridge(alpha=1.0)
    
    for train_index, test_index in loo.split(X_scaled):
        X_train, X_test = X_scaled[train_index], X_scaled[test_index]
        y_train, y_test = y[train_index], y[test_index]
        model.fit(X_train, y_train)
        pred = model.predict(X_test)[0]
        y_true.append(y_test[0])
        y_pred.append(pred)
        
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    print(f"R² Score: {r2:.3f}")
    print(f"RMSE: {rmse:.2f}")

if __name__ == "__main__":
    p9_analysis_v11()

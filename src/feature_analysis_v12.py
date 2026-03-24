
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def analyze_features_v12():
    print("---------------------------------------------------")
    print("   Detailed Feature Analysis (v12)")
    print("---------------------------------------------------")
    
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected.csv")
    if not os.path.exists(input_file):
        print("Dataset v12 not found!")
        return

    df = pd.read_csv(input_file)
    df = df[df['SessionID'].str.startswith('p9')].reset_index(drop=True)
    print(f"Loaded {len(df)} sessions (p9 only).")

    # Define Feature Sets
    wave_cols = [c for c in df.columns if "Delta_OD_" in c]
    # Sort wavelengths
    wavelengths = [int(c.split('_')[-1].replace('nm','')) for c in wave_cols]
    idx = np.argsort(wavelengths)
    wave_cols = np.array(wave_cols)[idx]
    
    extra_cols = [
        "Cgreen", "Cred", 
        "NIR_Contrast_940_860", "NIR_Contrast_940_900", "NIR_Contrast_940_810"
    ]
    # Filter only those that exist
    extra_cols = [c for c in extra_cols if c in df.columns]
    
    all_features = list(wave_cols) + extra_cols
    
    # Storage for metrics
    results = []
    
    for feat in all_features:
        # Correlation
        r, p = pearsonr(df[feat], df['Delta_Osmolarity'])
        
        # Consistency
        # We assume the "Correct" direction is the sign of the Correlation.
        # i.e. if r > 0, we count how many samples are positive.
        # if r < 0, we count how many samples are negative.
        # This tells us how "reliable" that direction is across samples.
        target_sign = np.sign(r)
        if target_sign == 0: target_sign = 1 
        
        consistent_count = np.sum(np.sign(df[feat]) == target_sign)
        consistency_pct = (consistent_count / len(df)) * 100
        
        results.append({
            "Feature": feat,
            "Correlation": r,
            "P_Value": p,
            "Consistency_Pct": consistency_pct,
            "Direction": "Positive" if r > 0 else "Negative"
        })

    res_df = pd.DataFrame(results)
    print("\n--- Feature Metrics ---")
    print(res_df.sort_values("Correlation", ascending=False).to_string(index=False))
    
    # ---------------------------------------------------------
    # PLOTS
    # ---------------------------------------------------------
    plot_dir = os.path.join(config.OUTPUT_DIR, "plots_v12")
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        
    # 1. Correlation Bar Plot
    plt.figure(figsize=(14, 8))
    sns.barplot(data=res_df, x="Feature", y="Correlation", hue="Direction", palette={"Positive":"teal", "Negative":"salmon"})
    plt.xticks(rotation=45, ha='right')
    plt.title("Feature Correlations with Delta Osmolarity")
    plt.axhline(0, color='black', linewidth=0.8)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "feature_correlations.png"))
    plt.close()
    
    # 2. Consistency Bar Plot
    plt.figure(figsize=(14, 8))
    sns.barplot(data=res_df, x="Feature", y="Consistency_Pct", color="royalblue")
    plt.xticks(rotation=45, ha='right')
    plt.axhline(50, color='red', linestyle='--', label="Random Chance (50%)")
    plt.axhline(90, color='green', linestyle='--', label="High Reliability (90%)")
    plt.title("Feature Direction Consistency (%)")
    plt.ylabel("% Samples matching dominant direction")
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "feature_consistency.png"))
    plt.close()
    
    # 3. Scatter Plots for Extra Features
    # Create a grid of scatter plots
    num_extra = len(extra_cols)
    if num_extra > 0:
        cols = 3
        rows = (num_extra // cols) + (1 if num_extra % cols > 0 else 0)
        plt.figure(figsize=(cols*5, rows*4))
        
        for i, feat in enumerate(extra_cols):
            plt.subplot(rows, cols, i+1)
            sns.regplot(data=df, x=feat, y="Delta_Osmolarity", color="purple")
            r = res_df[res_df["Feature"]==feat]["Correlation"].values[0]
            plt.title(f"{feat} (r={r:.2f})")
            
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "extra_features_scatter.png"))
        plt.close()
        
    # 4. Heatmap of Feature Cross-Correlation
    # To see if extra features are just duplicates of bands
    plt.figure(figsize=(12, 10))
    # Select bands and extra features
    corr_matrix = df[all_features].corr()
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, annot=False)
    plt.title("Feature Cross-Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "feature_cross_corr.png"))
    plt.close()

    print(f"\nPlots saved to {plot_dir}")

if __name__ == "__main__":
    analyze_features_v12()

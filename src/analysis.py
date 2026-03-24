
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import numpy as np
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def analyze_data():
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v9.csv")
    if not os.path.exists(input_file):
        print(f"Error: File {input_file} not found.")
        return

    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} sessions.")
    
    # Create plot dir
    plot_dir = os.path.join(config.OUTPUT_DIR, "plots")
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)
        
    # ---------------------------------------------------------
    # 1. Prepare Spectral Data
    # ---------------------------------------------------------
    feature_cols = [c for c in df.columns if "Delta_OD_" in c]
    wavelengths = [int(c.split('_')[-1].replace('nm','')) for c in feature_cols]
    
    # Sort just in case
    sorted_indices = np.argsort(wavelengths)
    wavelengths = np.array(wavelengths)[sorted_indices]
    feature_cols = np.array(feature_cols)[sorted_indices]
    
    # ---------------------------------------------------------
    # 2. Plot Delta OD Spectra (Overlay)
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 6))
    
    # Plot each session
    # Color by Delta Osmolarity? Or just overlay?
    # User asked for "Overlay" and "Look for consistent sign" and "Outliers"
    
    # Let's use color map for Delta Osmolarity to see if magnitude correlates visible
    norm = plt.Normalize(df['Delta_Osmolarity'].min(), df['Delta_Osmolarity'].max())
    cmap = plt.cm.viridis
    
    for _, row in df.iterrows():
        y = row[feature_cols].values.astype(float)
        label = row['SessionID']
        color = cmap(norm(row['Delta_Osmolarity']))
        
        # Highlight outliers?
        # Simple outlier check: if max(abs(y)) > threshold?
        # Let's just plot all first.
        plt.plot(wavelengths, y, marker='o', linestyle='-', alpha=0.7, label=label)
        
    plt.title("Delta OD Spectra Overlay (Colored by Delta Osmolarity)")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Delta OD (T0 - T1)")
    plt.grid(True, alpha=0.3)
    
    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    plt.colorbar(sm, label="Delta Osmolarity (mOsm/L)", ax=plt.gca())
    
    # Region shading for NIR
    plt.axvspan(700, 950, color='gray', alpha=0.1, label='NIR Region')
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "spectra_overlay.png"))
    plt.close()
    print("Generated spectra_overlay.png")

    # ---------------------------------------------------------
    # 3. Correlation Analysis
    # ---------------------------------------------------------
    # correlations = []
    # p_values = []
    
    # from scipy.stats import pearsonr
    
    target = df['Delta_Osmolarity']
    
    correlations = []
    for col in feature_cols:
        # Drop NaNs if any
        valid = df[[col, 'Delta_Osmolarity']].dropna()
        if len(valid) < 2:
            corr = 0
        else:
            corr = valid[col].corr(valid['Delta_Osmolarity'])
        correlations.append(corr)
        
    # Plot Correlation
    plt.figure(figsize=(10, 5))
    plt.bar(wavelengths, correlations, width=15, color='teal', alpha=0.7)
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title("Correlation of Delta OD with Delta Osmolarity")
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Pearson Correlation")
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "correlation_spectrum.png"))
    plt.close()
    print("Generated correlation_spectrum.png")
    
    # ---------------------------------------------------------
    # 4. Distributions & Outliers
    # ---------------------------------------------------------
    print("\n--- Distribution Analysis ---")
    print(df['Delta_Osmolarity'].describe())
    
    plt.figure(figsize=(6, 4))
    sns.histplot(df['Delta_Osmolarity'], bins=10, kde=True)
    plt.title("Distribution of Delta Osmolarity")
    plt.xlabel("Delta mOsm/L")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "osmolarity_dist.png"))
    plt.close()
    
    # Dominant Subject
    print("\n--- Subject Analysis ---")
    df['Subject'] = df['SessionID'].apply(lambda x: x.split('_')[0])
    print(df['Subject'].value_counts())
    
    # Check if p9 covers the range
    global_range = (df['Delta_Osmolarity'].min(), df['Delta_Osmolarity'].max())
    for sub in df['Subject'].unique():
        sub_df = df[df['Subject'] == sub]
        sub_range = (sub_df['Delta_Osmolarity'].min(), sub_df['Delta_Osmolarity'].max())
        print(f"Subject {sub}: Count={len(sub_df)}, Range={sub_range} (Global: {global_range})")

    # ---------------------------------------------------------
    # 5. Outlier Detection (Spectral)
    # ---------------------------------------------------------
    # Convert features to z-scores to find deviating sessions
    feature_df = df[feature_cols]
    z_scores = (feature_df - feature_df.mean()) / feature_df.std()
    
    # Mean Abs Z-score per session
    df['Mean_Abs_Z'] = z_scores.abs().mean(axis=1)
    
    print("\n--- Potential Spectral Outliers (High Mean Abs Z-score) ---")
    outliers = df.sort_values('Mean_Abs_Z', ascending=False).head(5)
    print(outliers[['SessionID', 'Mean_Abs_Z', 'Delta_Osmolarity']])
    
    # Check consistency in NIR (940nm)
    # "Consistent sign near NIR for hydration changes"
    # We expect Delta OD and Delta Osm to be correlated.
    # If Delta Osm > 0 (Dehydration), what happens to OD?
    # Physics check showed Inverse (Osm Up -> OD Down). 
    # But wait, we inverted the calculation to T0-T1. 
    # T0 (Dehy) has LOWER Signal (Higher OD?). 
    # Let's check the sign of Delta_OD_940 vs Delta_Osmolarity.
    
    print("\n--- NIR Consistency Check (940nm) ---")
    # Count how many have same sign vs opposite sign
    # Ideally they should have consistent relationship (e.g. all positive or all negative correlation)
    
    # We saw earlier: "p7 Osm +43, OD -0.04" (Inverse logic still holds?)
    # Let's just print the correlation for 940nm specifically.
    d940_idx = np.where(wavelengths == 940)[0][0]
    corr_940 = correlations[d940_idx]
    print(f"Correlation at 940nm: {corr_940:.3f}")
    
    # Print individual signs
    print(df[['SessionID', 'Delta_Osmolarity', 'Delta_OD_940nm']].head(10))

if __name__ == "__main__":
    analyze_data()

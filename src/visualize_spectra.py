
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import re

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def visualize_spectra():
    print("===================================================")
    print("   Visualizing Spectral Data (v12 Corrected)")
    print("===================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected - Copy.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    print(f"Loaded {len(df)} sessions.")
    
    # 2. Extract Spectral Columns
    # Regex to find Delta_OD_XXXnm
    wvl_cols = [c for c in df.columns if c.startswith("Delta_OD_") and c.endswith("nm")]
    
    # Sort by wavelength
    def extract_wvl(col_name):
        return int(re.search(r'(\d+)nm', col_name).group(1))
    
    wvl_cols.sort(key=extract_wvl)
    wvls = [extract_wvl(c) for c in wvl_cols]
    
    print(f"Found {len(wvls)} wavelengths: {wvls}")
    
    # 3. Create Plots
    output_plot_dir = os.path.join(config.OUTPUT_DIR, "plots_visualization")
    os.makedirs(output_plot_dir, exist_ok=True)
    
    # Plot 1: Spectral Overlay (Lines)
    plt.figure(figsize=(15, 8))
    
    # Melt dataframe for Seaborn
    df_melted = df.melt(id_vars=["SessionID", "Delta_Osmolarity"], 
                        value_vars=wvl_cols, 
                        var_name="Wavelength_Col", 
                        value_name="Delta_OD")
    
    # Convert Wavelength_Col to numeric Wavelength
    df_melted["Wavelength"] = df_melted["Wavelength_Col"].apply(extract_wvl)
    
    # Create a continuous color palette based on Delta Osmolarity
    norm = plt.Normalize(df['Delta_Osmolarity'].min(), df['Delta_Osmolarity'].max())
    sm = plt.cm.ScalarMappable(cmap="coolwarm", norm=norm)
    sm.set_array([])

    sns.lineplot(data=df_melted, x="Wavelength", y="Delta_OD", hue="Delta_Osmolarity", 
                 units="SessionID", estimator=None, palette="coolwarm", alpha=0.7, linewidth=2, legend=False)
    
    plt.colorbar(sm, ax=plt.gca(), label="Delta Osmolarity (mOsm/L)")
    plt.title("Spectral Change (Delta OD) vs Wavelength\nColored by Osmolarity Change", fontsize=16)
    plt.xlabel("Wavelength (nm)", fontsize=14)
    plt.ylabel("Delta OD (-log(T1/T0))", fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.axhline(0, color='black', linewidth=1)
    
    # Mark key features
    key_wvls = [940, 610, 705]
    for w in key_wvls:
        plt.axvline(w, color='green', linestyle=':', alpha=0.8, label=f"{w}nm" if w == key_wvls[0] else "")
    
    plt.savefig(os.path.join(output_plot_dir, "spectral_overlay.png"))
    plt.close()
    
    # Plot 2: Heatmap of Spectra (Samples x Wavelengths)
    plt.figure(figsize=(12, 10))
    
    # Sort samples by Delta Osmolarity for better visualization
    df_sorted = df.sort_values("Delta_Osmolarity")
    
    # Prepare matrix
    matrix = df_sorted[wvl_cols].values
    yticklabels = [f"{row['SessionID']} ($\Delta${row['Delta_Osmolarity']:.0f})" for _, row in df_sorted.iterrows()]
    xticklabels = wvls
    
    sns.heatmap(matrix, xticklabels=xticklabels, yticklabels=yticklabels, cmap="RdBu_r", center=0, annot=True, fmt=".3f")
    plt.title("Heatmap of Delta OD Spectra (Sorted by Osmolarity)", fontsize=16)
    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Sample")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_plot_dir, "spectral_heatmap.png"))
    plt.close()
    
    print(f"Plots saved to {output_plot_dir}")

if __name__ == "__main__":
    visualize_spectra()

import pandas as pd
import numpy as np
import os
import sys
import glob
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.loader import find_sessions, load_file
from src.metadata import MetadataIndex
from src.preprocessing import calculate_od, normalize_snv, calculate_window_features

def run_window_pipeline():
    print("Starting HydroTrack Window Pipeline (v14)...")
    
    # 1. Initialize Metadata
    metadata = MetadataIndex()
    if metadata.df.empty:
        print("CRITICAL: Metadata could not be loaded. Exiting.")
        return

    # 2. Find Sessions
    sessions = find_sessions(config.DATA_ROOT)
    print(f"Found {len(sessions)} potential sessions.")
    
    # 3. Processing
    window_data = []
    WINDOW_SIZE = 10 # 10 samples ~ 1 second at 10Hz
    STEP_SIZE = 5    # 50% Overlap
    
    # Process each session
    for session in sessions:
        # Load Data
        # load_file returns (timestamp, df)
        res_t0 = load_file(session.t0_path)
        ts_t0, df_t0 = res_t0 if res_t0 else (None, None)
        
        res_t1 = load_file(session.t1_path)
        ts_t1, df_t1 = res_t1 if res_t1 else (None, None)
        
        res_base = load_file(session.baseline_path) if session.baseline_path else None
        ts_base, df_base = res_base if res_base else (None, None)
        
        if df_t0 is None or df_t1 is None or df_base is None:
             # Basic logging if needed, but keeping it clean as per user pref
             continue

        # Find Metadata match using MetadataIndex
        meta_t0 = metadata.find_match(session.t0_path, ts_t0)
        meta_t1 = metadata.find_match(session.t1_path, ts_t1)
        
        if not meta_t0 or not meta_t1:
             print(f"Skipping {session.id}: Metadata match failed.")
             continue
             
        # Extract Osmolarity
        try:
            osm_t0 = float(meta_t0.get(config.COL_VALUE, np.nan))
            osm_t1 = float(meta_t1.get(config.COL_VALUE, np.nan))
        except (ValueError, TypeError):
            print(f"Skipping {session.id}: Invalid Osmolarity values.")
            continue
            
        if np.isnan(osm_t0) or np.isnan(osm_t1):
            continue

        # --- PREPROCESSING (Baseline + SNV) ---
        # 1. Calculate OD with Baseline Subtraction
        # We need to preserve time dimension!
        # And we need to know which columns are wavelengths.
        wave_cols = [c for c in df_t0.columns if c in config.WAVELENGTHS]
        if not wave_cols: wave_cols = [c for c in df_t0.columns if c != "timestamp"]
            
        # returns numpy array (N x M) if reduce_time=False
        od_t0_arr = calculate_od(df_t0, baseline_df=df_base, reduce_time=False)
        od_t1_arr = calculate_od(df_t1, baseline_df=df_base, reduce_time=False)
        
        # 2. Apply SNV (Row-wise)
        # normalize_snv handles 2D arrays now
        od_t0_snv = normalize_snv(od_t0_arr)
        od_t1_snv = normalize_snv(od_t1_arr)
        
        # Convert back to DataFrame
        od_t0 = pd.DataFrame(od_t0_snv, columns=wave_cols)
        od_t1 = pd.DataFrame(od_t1_snv, columns=wave_cols)
        
        # --- CORRECTION FOR p9_s9 ---
        if session.id == "p9_s9":
            od_t0, od_t1 = od_t1, od_t0
            osm_t0, osm_t1 = osm_t1, osm_t0 # Swap metadata too

        # Enforce T0 = Dehydrated (High Osm) -> T1 = Hydrated (Low Osm)
        # Delta = Osm_T0 - Osm_T1 (Positive)
        if osm_t0 < osm_t1:
             osm_t0, osm_t1 = osm_t1, osm_t0
             # Swap data too
             od_t0, od_t1 = od_t1, od_t0
             
        delta_osm = osm_t0 - osm_t1
        
        if delta_osm < 0:
             # Should be positive now
             pass

        # --- WINDOWING ---
        min_len = min(len(od_t0), len(od_t1))
        num_windows = (min_len - WINDOW_SIZE) // STEP_SIZE + 1
        
        if num_windows <= 0:
             print(f"Skipping {session.id}: Too short ({min_len} < {WINDOW_SIZE})")
             continue
        
        print(f"Processing {session.id}: {num_windows} windows")

        for i in range(num_windows):
            start = i * STEP_SIZE
            end = start + WINDOW_SIZE
            
            # Slice DataFrame
            win_t0 = od_t0.iloc[start:end]
            win_t1 = od_t1.iloc[start:end]
            
            # Extract Features
            feats_t0 = calculate_window_features(win_t0)
            feats_t1 = calculate_window_features(win_t1)
            
            # Compute Delta Features (T0 - T1)
            delta_feats = {
                "SessionID": session.id,
                "WindowID": i,
                "Delta_Osmolarity": delta_osm
            }
            
            for key in feats_t0.keys():
                delta_feats[f"Delta_{key}"] = feats_t0[key] - feats_t1[key]
                
            # Add Derived Features (Contrast, Cgreen) - based on Means
            # Keys in feats_t0 are like "Mean_940nm", "Std_940nm"
            try:
                base = "Mean"
                # Contrast: Mean_940 - Mean_810
                # Delta Contrast = (Mean_T0_940 - Mean_T1_940) - (Mean_T0_810 - Mean_T1_810)
                # = Delta_Mean_940 - Delta_Mean_810
                
                if f"Mean_940nm" in feats_t0 and f"Mean_810nm" in feats_t0:
                     d940 = delta_feats[f"Delta_Mean_940nm"]
                     d810 = delta_feats[f"Delta_Mean_810nm"]
                     delta_feats["NIR_Contrast_940_810"] = d940 - d810
                
                # Cgreen: Mean of 535, 560, 585
                green_bands = ["535nm", "560nm", "585nm"]
                d_greens = [delta_feats[f"Delta_Mean_{b}"] for b in green_bands if f"Delta_Mean_{b}" in delta_feats]
                if d_greens:
                    delta_feats["Cgreen"] = np.mean(d_greens)
                
            except KeyError:
                pass

            window_data.append(delta_feats)

    # 4. Save
    if not window_data:
        print("No windows generated!")
        return

    df_out = pd.DataFrame(window_data)
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
        
    out_path = os.path.join(config.OUTPUT_DIR, "hydrotrack_windowed_v14.csv")
    df_out.to_csv(out_path, index=False)
    print(f"Success! Saved {len(df_out)} windows to {out_path}")

if __name__ == "__main__":
    run_window_pipeline()

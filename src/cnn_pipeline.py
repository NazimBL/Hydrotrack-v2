
import pandas as pd
import numpy as np
import os
import sys
from tqdm import tqdm

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.loader import find_sessions, load_file
from src.metadata import MetadataIndex
from src.preprocessing import calculate_od, normalize_snv

def run_cnn_pipeline():
    print("Starting HydroTrack CNN Pipeline (Raw Data Export)...")
    
    # 1. Initialize Metadata
    metadata = MetadataIndex()
    if metadata.df.empty:
        print("CRITICAL: Metadata could not be loaded. Exiting.")
        return

    # 2. Find Sessions
    sessions = find_sessions(config.DATA_ROOT)
    print(f"Found {len(sessions)} potential sessions.")
    
    # 3. Processing
    X_list = []
    y_list = []
    groups_list = []
    
    WINDOW_SIZE = 10 
    STEP_SIZE = 5    
    
    # Process each session
    for session in sessions:
        # Load Data
        res_t0 = load_file(session.t0_path)
        ts_t0, df_t0 = res_t0 if res_t0 else (None, None)
        
        res_t1 = load_file(session.t1_path)
        ts_t1, df_t1 = res_t1 if res_t1 else (None, None)
        
        res_base = load_file(session.baseline_path) if session.baseline_path else None
        ts_base, df_base = res_base if res_base else (None, None)
        
        if df_t0 is None or df_t1 is None or df_base is None:
             continue

        # Find Metadata match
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
            continue
            
        if np.isnan(osm_t0) or np.isnan(osm_t1):
            continue

        # --- PREPROCESSING (Baseline + SNV) ---
        # 1. Calculate OD (Keep Time Dimension)
        wave_cols = [c for c in df_t0.columns if c in config.WAVELENGTHS]
        if not wave_cols: wave_cols = [c for c in df_t0.columns if c != "timestamp"]
            
        # returns numpy array (N x M)
        od_t0_arr = calculate_od(df_t0, baseline_df=df_base, reduce_time=False)
        od_t1_arr = calculate_od(df_t1, baseline_df=df_base, reduce_time=False)
        
        # 2. Apply SNV (Row-wise)
        od_t0_snv = normalize_snv(od_t0_arr)
        od_t1_snv = normalize_snv(od_t1_arr)
        
        # --- CORRECTION FOR p9_s9 ---
        if session.id == "p9_s9":
            od_t0_snv, od_t1_snv = od_t1_snv, od_t0_snv
            osm_t0, osm_t1 = osm_t1, osm_t0 

        # Enforce T0 = Dehydrated (High Osm)
        if osm_t0 < osm_t1:
             osm_t0, osm_t1 = osm_t1, osm_t0
             od_t0_snv, od_t1_snv = od_t1_snv, od_t0_snv
             
        delta_osm = osm_t0 - osm_t1

        # --- WINDOWING ---
        min_len = min(len(od_t0_snv), len(od_t1_snv))
        num_windows = (min_len - WINDOW_SIZE) // STEP_SIZE + 1
        
        if num_windows <= 0:
             continue
        
        # We need Delta Features? 
        # CNN Input Strategy:
        # Option A: Input T0 window and T1 window as 2 channels? (Time x Wavelengths x 2)
        # Option B: Input Delta Window (T0 - T1)? (Time x Wavelengths)
        # Since we assume paired subtraction removes static noise, Delta Window is best.
        
        print(f"Processing {session.id}: {num_windows} windows")

        for i in range(num_windows):
            start = i * STEP_SIZE
            end = start + WINDOW_SIZE
            
            win_t0 = od_t0_snv[start:end] # Shape (10, 18)
            win_t1 = od_t1_snv[start:end] # Shape (10, 18)
            
            # Compute Delta Window
            delta_win = win_t0 - win_t1   # Shape (10, 18)
            
            X_list.append(delta_win)
            y_list.append(delta_osm)
            groups_list.append(session.id)

    # 4. Save
    if not X_list:
        print("No windows generated!")
        return

    X = np.array(X_list) # Shape (N, 10, 18)
    y = np.array(y_list) # Shape (N,)
    groups = np.array(groups_list)
    
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
        
    np.save(os.path.join(config.OUTPUT_DIR, "X_cnn_v14.npy"), X)
    np.save(os.path.join(config.OUTPUT_DIR, "y_cnn_v14.npy"), y)
    np.save(os.path.join(config.OUTPUT_DIR, "groups_cnn_v14.npy"), groups)
    
    print(f"Success! Saved raw data to {config.OUTPUT_DIR}")
    print(f"X shape: {X.shape}, y shape: {y.shape}")

if __name__ == "__main__":
    run_cnn_pipeline()

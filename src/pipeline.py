
import pandas as pd
import os
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.loader import find_sessions, load_file
from src.metadata import MetadataIndex
from src.preprocessing import compute_delta

def run_pipeline():
    print("Starting HydroTrack Pipeline (v10 - SNV Normalized)...")
    
    # 1. Initialize Metadata
    metadata = MetadataIndex()
    if metadata.df.empty:
        print("CRITICAL: Metadata could not be loaded. Exiting.")
        return
        
    # 2. Find Sessions
    sessions = find_sessions()
    print(f"Found {len(sessions)} potential sessions.")
    
    # 2b. Baseline Loading removed for v9/v10
    
    full_data = []
    
    # 3. Process each session
    # Select Normalization Mode
    norm_mode = "snv" 
    use_baseline = True # v11: Baseline Data + SNV
    
    for session in sessions:
        if session.id == "p0":
            print("Skipping anomaly session: p0")
            continue
            
        print(f"Processing {session.id} (Mode: {norm_mode}, Baseline: {use_baseline})...")
        # Pass normalization argument
        row = compute_delta(session, metadata, normalization=norm_mode, use_baseline=use_baseline)
        if row:
            full_data.append(row)
        else:
            print(f"Skipping {session.id} due to errors/missing data.")
            
    # 4. Save Result
    if not full_data:
        print("No valid data rows generated.")
        return
        
    df_out = pd.DataFrame(full_data)
    
    # Reorder columns slightly for readability
    cols = ["SessionID", "Time_T0", "Time_T1", "Osm_T0", "Osm_T1", "Delta_Osmolarity"]
    cols += [c for c in df_out.columns if c not in cols]
    df_out = df_out[cols]
    
    if not os.path.exists(config.OUTPUT_DIR):
        os.makedirs(config.OUTPUT_DIR)
        
    # UPDATE OUTPUT FILENAME FOR v12
    out_path = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected.csv")
    df_out.to_csv(out_path, index=False)
    print(f"Success! Saved {len(df_out)} rows to {out_path}")

if __name__ == "__main__":
    run_pipeline()

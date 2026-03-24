
import os
import pandas as pd
import numpy as np
from datetime import datetime
import sys

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class Session:
    def __init__(self, session_id):
        self.id = session_id
        self.t0_path = None # Dehydrated
        self.t1_path = None # Hydrated
        self.baseline_path = None # Dark Reference
        self.metadata = None

    def is_complete(self):
        return self.t0_path and self.t1_path and self.baseline_path

    def __repr__(self):
        return f"Session({self.id}, Complete={self.is_complete()})"


def parse_p9_file(file_path):
    """Parses p9-style CSV with timestamp header and 19 columns."""
    try:
        # Read with header 0 (row 1 in 1-indexed view) which is "timestamp,ch1,..."
        df = pd.read_csv(file_path)
        
        # Check if timestamp column exists
        if "timestamp" in df.columns:
             # Returns full dataframe for preprocessing to handle (median aggregation)
             # We need the timestamp from the first row for metadata matching
             first_ts_str = df["timestamp"].iloc[0]
             file_timestamp = pd.to_datetime(first_ts_str)
             
             # RENAME COLUMNS to standard wavelengths
             # p9 has ch1..ch18. config.WAVELENGTHS has 410nm..940nm
             rename_map = {}
             for i in range(1, 19):
                 if i-1 < len(config.WAVELENGTHS):
                     rename_map[f"ch{i}"] = config.WAVELENGTHS[i-1]
             
             df = df.rename(columns=rename_map)
             
             # Return full dataframe (or just spectral cols + timestamp?)
             return file_timestamp, df
        else:
            raise ValueError("p9 format expected 'timestamp' column")
            
    except Exception as e:
        print(f"Error parsing p9 file {file_path}: {e}")
        return None, None

def parse_standard_file(file_path):
    """Parses standard (p0/p5/p7) CSV with wavelength headers."""
    try:
        # Read CSV. Headers are wavelengths: 410nm, 435nm...
        df = pd.read_csv(file_path)
        
        # Return none for timestamp, but full df for spectral data
        return None, df 
        
    except Exception as e:
        print(f"Error parsing standard file {file_path}: {e}")
        return None, None

def load_file(file_path):
    """Dispatcher to load file based on content/name detection."""
    if not file_path or not os.path.exists(file_path):
        return None, None
        
    # Simple heuristic: check header line or filename
    try:
        with open(file_path, 'r') as f:
            header = f.readline()
        
        if "timestamp" in header:
            return parse_p9_file(file_path)
        else:
            return parse_standard_file(file_path)
    except Exception as e:
        print(f"Error loading file {file_path}: {e}")
        return None, None

def find_sessions(root_dir=config.DATA_ROOT):
    sessions = {}
    
    if not os.path.exists(root_dir):
        print(f"Data root {root_dir} does not exist!")
        return []
        
    for item in os.listdir(root_dir):
        path = os.path.join(root_dir, item)
        if not os.path.isdir(path): continue
        
        if item == "p9":
            # Handle p9 subfolders
            for sub in os.listdir(path):
                subpath = os.path.join(path, sub)
                if not os.path.isdir(subpath): continue
                
                # Session ID: p9_s1, p9_s2...
                sess_id = f"p9_{sub}"
                session = Session(sess_id)
                
                # contents: baseline, dehy, hyd/hydrated
                files = os.listdir(subpath)
                for f in files:
                    if not f.endswith('.csv'): continue
                    fpath = os.path.join(subpath, f)
                    lower_f = f.lower()
                    
                    # Robust matching for p9
                    if "baseline" in lower_f or "baaseline" in lower_f:
                        session.baseline_path = fpath
                    elif "dehy" in lower_f:
                        session.t0_path = fpath # T0 = Dehydrated
                    elif "hyd" in lower_f or "hy" in lower_f or "hydration" in lower_f:
                         # 'hy' matches 'dehy', so check 'dehy' first!
                         # actually 'dehy' is matched above. 
                         # But 'p9_hy_...' vs 'p9_dehy...'
                         if "dehy" not in lower_f:
                             session.t1_path = fpath # T1 = Hydrated
                
                sessions[sess_id] = session
                
        else:
            # Handle p0, p5, p7
            sess_id = item
            session = Session(sess_id)
            
            files = os.listdir(path)
            for f in files:
                 if not f.endswith('.csv'): continue
                 fpath = os.path.join(path, f)
                 lower_f = f.lower()
                 
                 if "baseline" in lower_f:
                     session.baseline_path = fpath
                 elif "post" in lower_f:
                     session.t0_path = fpath
                 elif "pre" in lower_f:
                     session.t1_path = fpath
            
            sessions[sess_id] = session

    return list(sessions.values())

if __name__ == "__main__":
    # Test
    sessions = find_sessions()
    print(f"Found {len(sessions)} sessions.")
    for s in sessions:
        print(s)

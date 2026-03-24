
import pandas as pd
import os
from datetime import datetime, timedelta
import re
import sys

# Add project root to path to import config
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

class MetadataIndex:
    def __init__(self, metadata_path=config.METADATA_FILE):
        try:
            self.df = pd.read_csv(metadata_path)
            # Standardize column names if needed, but assuming user provided names match config
            
            # Convert 'Time' to datetime objects
            # Handling potential mixed formats if necessary, but starting with standard parse
            self.df[config.COL_TIME] = pd.to_datetime(self.df[config.COL_TIME], errors='coerce')
            
            # Drop rows without time if time is essential for matching (for p9)
            # converting Name to string for easier matching
            self.df[config.COL_NAME] = self.df[config.COL_NAME].astype(str)
            
            print(f"Loaded metadata with {len(self.df)} rows.")
            
        except Exception as e:
            print(f"Error loading metadata: {e}")
            self.df = pd.DataFrame()

    def find_match(self, file_path, file_timestamp=None):
        """
        Finds the corresponding metadata entry for a given file.
        
        Args:
            file_path (str): Full path to the spectral file.
            file_timestamp (datetime, optional): Extracted timestamp from file content (for p9).
            
        Returns:
            dict: Matching row as dictionary, or None.
        """
        filename = os.path.basename(file_path)
        folder = os.path.basename(os.path.dirname(file_path))
        parent_folder = os.path.basename(os.path.dirname(os.path.dirname(file_path)))
        
        # Strategy 1: Match by Time (High Precision, for p9)
        if file_timestamp is not None:
             # Filter by rough date first to speed up
            subset = self.df[self.df[config.COL_TIME].dt.date == file_timestamp.date()]
            
            if not subset.empty:
                # Find nearest time
                time_diff = abs(subset[config.COL_TIME] - file_timestamp)
                min_diff = time_diff.min()
                
                # Tolerance: e.g. 1 hour mapping window? 
                # Measurements might be taken before/after scan. 
                # Let's say if within 2 hours it's a likely match.
                if min_diff < timedelta(hours=2):
                    idx = time_diff.idxmin()
                    return subset.loc[idx].to_dict()

        # Strategy 2: Match by Filename/Folder patterns (for p0, p5, p7)
        # Patterns: "patient0_pre", "patient0_post" -> Name in CSV might be "patient0_pre" or just "patient0"
        
        # Extract potential keyword from filename
        # e.g. "patient0_preworkout..." -> "patient0_pre"
        name_search = None
        if "patient0" in filename:
            if "pre" in filename.lower(): name_search = "patient0_pre"
            elif "post" in filename.lower(): name_search = "patient0_post"
            else: name_search = "patient0"
        elif "patient5" in filename:
             if "pre" in filename.lower(): name_search = "patient5_pre"
             elif "post" in filename.lower(): name_search = "patient5_post"
             else: name_search = "patient5"
        elif "patient7" in filename: # User folder says p7 but file says patient7
             if "pre" in filename.lower(): name_search = "patient07_pre" # CSV has patient07_pre
             elif "post" in filename.lower(): name_search = "patient07_post"
             else: name_search = "patient7"
        
        if name_search:
            # Try exact match on Name column
            match = self.df[self.df[config.COL_NAME] == name_search]
            if not match.empty:
                return match.iloc[0].to_dict()
                
            # Fallback: Try matching just the user ID (e.g. "patient0") and maybe date?
            # But the 'Name' column in measurements.csv seems to encode state too "patient0_pre"
            
        # Strategy 3: p9 special handling if timestamp match failed or not available?
        # p9 names in CSV: "participant9"
        if "p9" in parent_folder or "p9" in folder or "p9" in filename:
             # If we fail time match, we might fall back to manual p9 logic if needed
             pass

        return None

if __name__ == "__main__":
    # Test stub
    md = MetadataIndex()
    # Mock test
    print("Test lookup patient0_pre:", md.find_match("dummy/patient0_preworkout.csv"))

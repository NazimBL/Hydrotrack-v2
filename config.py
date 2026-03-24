
import os

# Data Paths
DATA_ROOT = r"c:\Users\NazimAhmed_Belabbaci\OneDrive - UMass Lowell\Documents\Antigravity\HydroTrack\data"
METADATA_FILE = os.path.join(DATA_ROOT, "measurements.csv")

# Sensor Config
WAVELENGTHS = [
    "410nm", "435nm", "460nm", "485nm", "510nm", "535nm", 
    "560nm", "585nm", "610nm", "645nm", "680nm", "705nm", 
    "730nm", "760nm", "810nm", "860nm", "900nm", "940nm"
]

# Metadata Columns
COL_NAME = "Name"
COL_TYPE = "Type"
COL_VALUE = "Value"
COL_STATUS = "Status"
COL_TIME = "Time"

# Output
OUTPUT_DIR = "output"
FINAL_DATASET_NAME = "hydrotrack_paired_difference_v9.csv"

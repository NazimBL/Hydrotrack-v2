
import numpy as np
import pandas as pd
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from src.loader import load_file



            
def calculate_od(signal_df, baseline_df=None, reduce_time=True):
    """
    Calculates OD.
    If baseline_df is None: OD = -log10(Signal) (Raw Log)
    If baseline_df is provided: OD = -log10(Signal / Baseline) (Standard)
    
    Args:
        reduce_time (bool): If True, returns median spectrum (1D). 
                            If False, returns full time series (2D).
    """
    try:
        # Extract spectral data (excluding timestamp)
        spectral_cols = [c for c in signal_df.columns if c in config.WAVELENGTHS]
        if not spectral_cols:
             spectral_cols = [c for c in signal_df.columns if c != "timestamp"]
             
        S_raw = signal_df[spectral_cols].values.astype(float)
        
        # Protect against zeros
        S_raw = np.maximum(S_raw, 1e-9)
        
        if baseline_df is not None:
            # Align baseline
            # If baseline_df has same columns
            B_raw = baseline_df[spectral_cols].values.astype(float)
            B_raw = np.maximum(B_raw, 1e-9)
            
            # Take median of baseline recording to get a single Reference Spectrum
            B_ref = np.median(B_raw, axis=0)
            
            # Calculate Transmission T = S / B
            # Broadcast B_ref across S_raw (S_raw is N_samples x N_wavelengths)
            Transmission = S_raw / B_ref
            
            # OD = -log10(T)
            OD_t = -np.log10(Transmission)
            
        else:
            # Raw Log (v9)
            OD_t = -np.log10(S_raw)
        
        # Median across time for the session
        if reduce_time:
            OD_median = np.median(OD_t, axis=0)
            return OD_median
        else:
            return OD_t
        
    except Exception as e:
        print(f"Error in OD calc: {e}")
        return None

    # Target: Delta Osmolarity
    # Direction: T0 (Dehydrated/High) - T1 (Hydrated/Low) -> Positive Change
    delta_osm = osm_t0 - osm_t1
    
def normalize_snv(spectrum):
    """
    Standard Normal Variate (SNV) Normalization.
    (Spectrum - Mean) / Std Dev
    Supports 1D (single spectrum) and 2D (time series, row-wise).
    """
    if spectrum.ndim == 1:
        return (spectrum - spectrum.mean()) / spectrum.std()
    elif spectrum.ndim == 2:
        # Row-wise (axis=1)
        mean = spectrum.mean(axis=1, keepdims=True)
        std = spectrum.std(axis=1, keepdims=True)
        # Avoid div by zero
        std[std == 0] = 1e-9
        return (spectrum - mean) / std
    return spectrum

def compute_delta(session, metadata_index, normalization='none', use_baseline=False):
    """
    Computes delta OD features and target for a given session.
    normalization: 'none' or 'snv'
    use_baseline: bool, if True loads baseline file
    """
    # Check completeness
    if not session.t0_path or not session.t1_path:
        print(f"Skipping incomplete session: {session.id}")
        return None
        
    if use_baseline and not session.baseline_path:
        print(f"Skipping session {session.id} (Missing Baseline)")
        return None
        
    ts_t0, df_t0 = load_file(session.t0_path)
    ts_t1, df_t1 = load_file(session.t1_path)
    
    df_base = None
    if use_baseline:
        ts_base, df_base = load_file(session.baseline_path)
    
    if df_t0 is None or df_t1 is None:
        print(f"Error loading data for session {session.id}")
        return None
    
    if use_baseline and df_base is None:
         print(f"Error loading baseline for session {session.id}")
         return None
        
    # Calculate OD for T0 and T1
    od_t0 = calculate_od(df_t0, baseline_df=df_base)
    od_t1 = calculate_od(df_t1, baseline_df=df_base)
    
    if od_t0 is None or od_t1 is None:
        return None
        
    # --- NORMALIZATION ---
    if normalization == 'snv':
        od_t0 = normalize_snv(od_t0)
        od_t1 = normalize_snv(od_t1)
        
    # --- CORRECTION FOR p9_s9 (Directionality Fix) ---
    if session.id == "p9_s9":
        # User confirmed this sample was measured in reverse order (or labeled reverse).
        # We swap T0/T1 ODs to align with the physical direction of hydration found in other samples.
        # We Do NOT swap the Osmolarity values because we assume the label "Dehydrated" (+55 osm change)
        # matches the intended state, but the files T0/T1 were physically swapped.
        od_t0, od_t1 = od_t1, od_t0
        # print(f"Applied directionality correction for {session.id}")

    # Delta OD = OD_T0 - OD_T1 (Dehydrated - Hydrated)
    delta_features = od_t0 - od_t1
    
    # Metadata / Target
    meta_t0 = metadata_index.find_match(session.t0_path, ts_t0)
    meta_t1 = metadata_index.find_match(session.t1_path, ts_t1)
    
    if not meta_t0 or not meta_t1:
        print(f"Metadata missing for session {session.id}")
        return None
        
    osm_t0 = float(meta_t0.get(config.COL_VALUE, np.nan))
    osm_t1 = float(meta_t1.get(config.COL_VALUE, np.nan))
    
    if np.isnan(osm_t0) or np.isnan(osm_t1):
        print(f"Osmolarity value missing for session {session.id}")
        return None
        
    # Enforce Positive Delta (High Osm -> Low Osm) for physical consistency
    # T0 should represent High Osmolarity (Dehydrated) state.
    swapped = False
    if osm_t0 < osm_t1:
        # Swap values
        osm_t0, osm_t1 = osm_t1, osm_t0
        meta_t0, meta_t1 = meta_t1, meta_t0
        od_t0, od_t1 = od_t1, od_t0
        # Re-calc delta if swapped (normalized or raw)
        delta_features = od_t0 - od_t1
        swapped = True
        
    # Target: Delta Osmolarity
    delta_osm = osm_t0 - osm_t1
    
    row = {
        "SessionID": session.id,
        "Osm_T0": osm_t0,
        "Osm_T1": osm_t1,
        "Delta_Osmolarity": delta_osm,
        "Time_T0": meta_t0.get(config.COL_TIME),
        "Time_T1": meta_t1.get(config.COL_TIME)
    }
    
    for i, wave in enumerate(config.WAVELENGTHS):
        if i < len(delta_features):
            row[f"Delta_OD_{wave}"] = delta_features[i]
            
    # Add NIR Anchor Features 
    def get_delta_od(wavelength):
        idx = config.WAVELENGTHS.index(wavelength)
        return delta_features[idx]

    try:
        d940 = get_delta_od("940nm")
        row["NIR_Contrast_940_860"] = d940 - get_delta_od("860nm")
        row["NIR_Contrast_940_900"] = d940 - get_delta_od("900nm")
        row["NIR_Contrast_940_810"] = d940 - get_delta_od("810nm")
        
        # --- NEW HEMODYNAMIC FEATURES (v12) ---
        # Cgreen = mean(535, 560, 585)
        # Cred   = mean(645, 680, 705)
        
        def get_mean_od(waves):
            vals = [get_delta_od(w) for w in waves]
            return np.mean(vals)
            
        row["Cgreen"] = get_mean_od(["535nm", "560nm", "585nm"])
        row["Cred"] = get_mean_od(["645nm", "680nm", "705nm"])
        
    except ValueError:
        pass
            
    return row

if __name__ == "__main__":
    # Test stub
    pass

def calculate_window_features(df_window, sampling_rate=10):
    """
    Calculates statistical and spectral features for a given time window.
    
    Args:
        df_window (pd.DataFrame): Window of optical data.
        sampling_rate (int): Hz (Approx 10Hz for this sensor).
        
    Returns:
        dict: Feature dictionary { "Mean_535nm": val, "Std_535nm": val, ... }
    """
    features = {}
    
    # 1. Per-Wavelength Features
    for col in config.WAVELENGTHS:
        col_name = f"{col}" # e.g. "535nm"
        if col_name not in df_window.columns:
            continue
            
        signal = df_window[col_name].values
        
        # DC
        mean_val = np.mean(signal)
        features[f"Mean_{col}"] = mean_val
        
        # AC (Dynamics)
        std_val = np.std(signal)
        features[f"Std_{col}"] = std_val
        features[f"P2P_{col}"] = np.ptp(signal) # Peak-to-Peak
        
        # AC/DC Ratio (Perfusion Index proxy)
        if mean_val != 0:
            features[f"ACDC_{col}"] = std_val / abs(mean_val)
        else:
            features[f"ACDC_{col}"] = 0
            
        # Spectral Power (Cardiac Band: 0.8 - 2.5 Hz ~ 48 - 150 BPM)
        # Simple FFT
        try:
            n = len(signal)
            freqs = np.fft.rfftfreq(n, d=1/sampling_rate)
            fft_vals = np.abs(np.fft.rfft(signal))
            
            # Mask for Cardiac Band
            mask = (freqs >= 0.8) & (freqs <= 2.5)
            power = np.sum(fft_vals[mask]**2)
            features[f"Power_{col}"] = power
        except Exception:
            features[f"Power_{col}"] = 0

    return features

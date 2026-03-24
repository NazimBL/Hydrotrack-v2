# HydroTrack — Non-Invasive Hydration Monitoring via NIR Spectroscopy

## Overview

HydroTrack explores whether **non-invasive near-infrared (NIR) optical spectroscopy** can predict changes in blood osmolarity — a gold-standard biomarker for hydration status. An 18-channel spectral sensor (410–940 nm) captures optical absorbance through the skin at two time points (pre- and post-hydration), and we build a **differential osmolarity regression model** that maps the spectral change to the measured change in osmolarity (ΔmOsm/L).

### Theoretical Basis

Water absorbs strongly in the NIR region (~900–940 nm). When a subject hydrates, blood plasma water content increases, lowering osmolarity and altering the optical absorption profile. By computing the **paired difference** in Optical Density (OD) spectra between a dehydrated state (T0) and a hydrated state (T1), we isolate the hydration-induced spectral signature while canceling out static tissue contributions (skin pigmentation, sensor placement, etc.).

## Pipeline

1. **Data Loading** — Raw CSV files from each measurement session are parsed and organized into paired (T0, T1) sessions per subject.
2. **Preprocessing** — Optical Density is computed via `OD = -log₁₀(Signal / Baseline)`, followed by Standard Normal Variate (SNV) normalization to remove scatter effects. Per-session direction correction ensures consistent dehydrated→hydrated ordering.
3. **Feature Engineering** — Beyond the raw 18-channel ΔOD spectrum, we engineer domain-informed features:
   - **NIR Contrast features** — Differences between the 940 nm water-absorption anchor and neighboring NIR bands (810, 860, 900 nm), capturing the shape of the water absorption peak.
   - **Hemodynamic composites** — Mean green-band (535/560/585 nm) and red-band (645/680/705 nm) clusters (`Cgreen`, `Cred`), which reflect perfusion and oxygenation changes accompanying hydration.
   - **Window-level statistics** (for time-series models) — Per-wavelength mean (DC), standard deviation, peak-to-peak amplitude (AC), AC/DC ratio (perfusion index proxy), and cardiac-band FFT power, capturing pulsatile vascular dynamics.
4. **Modeling & Evaluation** — All models are evaluated with **Leave-One-Group-Out (LOGO) cross-validation** grouped by SessionID to prevent data leakage.

## Models Explored

| Model | Description | Outcome |
|---|---|---|
| **Ridge Regression** | Linear baseline | Negative R², confirming the relationship is non-linear |
| **Support Vector Regression (SVR)** | RBF-kernel non-linear model | Moderate R² (~0.39), detects non-linear trends |
| **Random Forest Regressor** | Ensemble of decision trees | Best performer — R² ≈ 0.82, RMSE ≈ 5.76 mOsm/L |
| **1D-CNN** | Convolutional model on windowed time-series | Explored for temporal feature extraction |

### Key Result

Random Forest with the engineered feature set (940 nm, 610 nm, 705 nm, NIR Contrast) achieved **R² ≈ 0.82** and **RMSE ≈ 5.76 mOsm/L**, demonstrating that the hydration signal is present and learnable with a non-linear model.

## Project Structure

```
HydroTrack/
├── config.py              # Paths, wavelength definitions, constants
├── src/
│   ├── loader.py          # Session discovery & CSV parsing
│   ├── metadata.py        # Osmolarity metadata index
│   ├── preprocessing.py   # OD calculation, SNV, delta features
│   ├── pipeline.py        # End-to-end dataset generation
│   ├── analysis.py        # Correlation & outlier analysis
│   ├── window_analysis.py # Window-level regression (RF, SVR)
│   └── ...                # Additional analysis scripts
└── output/                # Generated datasets, plots, results
```

## Requirements

- Python 3.8+
- numpy, pandas, scikit-learn, matplotlib, seaborn

## Usage

```bash
# Generate the paired-difference dataset
python -m src.pipeline

# Run analysis
python -m src.analysis
```

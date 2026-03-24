
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def compare_models_v12():
    print("---------------------------------------------------")
    print("   Model Comparison (v12 - Selected Features)")
    print("---------------------------------------------------")
    
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected.csv")
    if not os.path.exists(input_file):
        print("Dataset v12 not found!")
        return

    df = pd.read_csv(input_file)
    df = df[df['SessionID'].str.startswith('p9')].reset_index(drop=True)
    print(f"Loaded {len(df)} sessions (p9 only).")

    # SELECTED FEATURES
    selected_features = [
        "Delta_OD_940nm",
        "Delta_OD_610nm",
        "Delta_OD_705nm",
        "NIR_Contrast_940_810"
    ]
    
    # Check if they exist
    missing = [f for f in selected_features if f not in df.columns]
    if missing:
        print(f"Error: Missing columns: {missing}")
        return

    X = df[selected_features].values
    y = df['Delta_Osmolarity'].values
    
    # LOO-CV
    loo = LeaveOneOut()
    
    # Models
    models = {
        "Ridge (Linear)": Ridge(alpha=1.0),
        "SVR (RBF)": SVR(kernel='rbf', C=10, epsilon=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
    }
    
    results = []
    
    for name, model in models.items():
        y_true, y_pred = [], []
        
        for train_index, test_index in loo.split(X):
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]
            
            # Scale inside CV Loop to avoid leakage
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            model.fit(X_train_scaled, y_train)
            pred = model.predict(X_test_scaled)[0]
            
            y_true.append(y_test[0])
            y_pred.append(pred)
            
        r2 = r2_score(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        results.append({
            "Model": name,
            "R2": r2,
            "RMSE": rmse
        })
        
        # Plot predictions vs actual for best model inspection
        if name == "Random Forest": # or others
            plt.figure(figsize=(6, 6))
            plt.scatter(y_true, y_pred, color='blue', alpha=0.7)
            plt.plot([min(y_true), max(y_true)], [min(y_true), max(y_true)], 'k--', lw=1)
            plt.xlabel("Actual Delta Osmolarity")
            plt.ylabel("Predicted")
            plt.title(f"{name} Predictions (R2={r2:.2f})")
            plt.grid(True, alpha=0.3)
            out_plot = os.path.join(config.OUTPUT_DIR, "plots_v12", f"pred_{name.replace(' ','_')}.png")
            plt.savefig(out_plot)
            plt.close()

    # Tabulate
    res_df = pd.DataFrame(results)
    print("\n--- Model Performance (LOOCV) ---")
    print(res_df.to_string(index=False))
    
    # Highlight best
    best = res_df.loc[res_df['RMSE'].idxmin()]
    print(f"\nBest Model: {best['Model']} (RMSE={best['RMSE']:.2f})")

if __name__ == "__main__":
    compare_models_v12()

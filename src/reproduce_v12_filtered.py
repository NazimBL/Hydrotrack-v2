
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_regression

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def reproduce_v12_filtered_experiment():
    print("=========================================================")
    print("   Reproducing v12 Results (Filtered: No p9_s7/p9_s8)")
    print("=========================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected - Copy.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    print(f"Initial loaded: {len(df)} sessions.")
    
    # FILTER OUTLIERS
    outliers = ["p9_s7", "p9_s8"]
    df = df[~df["SessionID"].isin(outliers)].reset_index(drop=True)
    print(f"Filtered loaded: {len(df)} sessions (Removed: {outliers})")
    
    # Define Feature Sets
    # A. All Features
    cols = df.columns
    feature_cols = [c for c in cols if c.startswith("Delta_OD_") or c.startswith("NIR_Contrast_") or c in ["Cgreen", "Cred"]]
    
    # B. Selected Features (from v13 success)
    selected_features = [
        "Delta_OD_940nm",
        "Delta_OD_610nm",
        "Delta_OD_705nm",
        "NIR_Contrast_940_810"
    ]
    
    target_col = "Delta_Osmolarity"
    X_all = df[feature_cols]
    y = df[target_col]
    
    # 2. Feature Analysis
    output_plot_dir = os.path.join(config.OUTPUT_DIR, "plots_v12_filtered")
    os.makedirs(output_plot_dir, exist_ok=True)
    
    print("\n--- Feature Analysis (Filtered) ---")
    
    # Correlation
    correlations = X_all.corrwith(y).sort_values(ascending=False)
    print("\nTop 5 Correlated Features (Pearson):")
    print(correlations.head(5))
    
    # Mutual Information
    mi = mutual_info_regression(X_all, y, discrete_features=False, random_state=42)
    mi_series = pd.Series(mi, index=X_all.columns).sort_values(ascending=False)
    print("\nTop 5 Mutual Information Features:")
    print(mi_series.head(5))
    
    # Save Feature Importance Plot
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    correlations.plot(kind='bar')
    plt.title("Pearson Correlation (Filtered)")
    plt.ylabel("Correlation Coefficient")
    
    plt.subplot(1, 2, 2)
    mi_series.plot(kind='bar')
    plt.title("Mutual Information (Filtered)")
    plt.ylabel("MI Score")
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_plot_dir, "feature_importance_filtered.png"))
    plt.close()
    
    # Scatter Plots for Top 4 MI Features
    top_4_mi = mi_series.head(4).index.tolist()
    
    plt.figure(figsize=(14, 10))
    for i, feature in enumerate(top_4_mi):
        plt.subplot(2, 2, i+1)
        sns.scatterplot(x=df[feature], y=y)
        sns.regplot(x=df[feature], y=y, scatter=False, color='red')
        plt.title(f"{feature} vs Delta_Osmolarity (MI={mi_series[feature]:.2f})")
        plt.xlabel(feature)
        plt.ylabel("Delta Osmolarity")
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_plot_dir, "top_features_scatter_filtered.png"))
    plt.close()

    # 3. Model Comparison
    
    feature_sets = {
        "All Features": feature_cols,
        "Selected Features": selected_features,
        "Top 4 MI Features": top_4_mi
    }
    
    models = {
        "Ridge (Linear)": Ridge(alpha=1.0),
        "SVR (RBF)": SVR(kernel='rbf', C=10, epsilon=0.1),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, max_depth=3) # Max depth reduced for small N
    }
    
    results = []
    
    print("\n--- Model Comparison (LOO-CV) [Filtered N={}] ---".format(len(df)))
    
    for f_name, f_cols in feature_sets.items():
        X_subset = df[f_cols].values
        
        for m_name, model in models.items():
            y_true, y_pred = [], []
            loo = LeaveOneOut()
            
            for train_index, test_index in loo.split(X_subset):
                X_train, X_test = X_subset[train_index], X_subset[test_index]
                y_train, y_test = y[train_index], y[test_index]
                
                # Scale features
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_test_scaled = scaler.transform(X_test)
                
                model.fit(X_train_scaled, y_train)
                pred = model.predict(X_test_scaled)[0]
                
                y_true.append(y_test.iloc[0])
                y_pred.append(pred)
            
            r2 = r2_score(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            
            results.append({
                "Feature Set": f_name,
                "Model": m_name,
                "R2": r2,
                "RMSE": rmse,
                "N_Features": len(f_cols)
            })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    
    # Save results
    results_df.to_csv(os.path.join(output_plot_dir, "reproduction_results_filtered.csv"), index=False)

if __name__ == "__main__":
    reproduce_v12_filtered_experiment()


import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import LeaveOneOut
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def run_classification_experiment():
    print("=========================================================")
    print("   Hydration Classification Analysis (Filtered)")
    print("   Classes: 0 (Low <40), 1 (Mild <80), 2 (Mod >=80)")
    print("=========================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_paired_difference_v12_corrected - Copy.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    
    # 2. Filter Outliers
    outliers = ["p9_s7", "p9_s8"]
    df = df[~df["SessionID"].isin(outliers)].reset_index(drop=True)
    
    # 3. Create Labels (Bucketing)
    # Class 0: < 40 mOsm (Low Change)
    # Class 1: 40 - 79 mOsm (Mild Change)
    # Class 2: >= 80 mOsm (Significant Change)
    def assign_class(row):
        delta = row["Delta_Osmolarity"]
        if delta < 40:
            return 0
        elif delta < 80:
            return 1
        else:
            return 2
            
    df["Class_Label"] = df.apply(assign_class, axis=1)
    
    # Report counts
    print("\nClass Distribution:")
    print(df["Class_Label"].value_counts().sort_index())
    
    # 4. Features (Best: Selected Features)
    features = ["Delta_OD_940nm", "Delta_OD_610nm", "Delta_OD_705nm", "NIR_Contrast_940_810"]
    X = df[features].values
    y = df["Class_Label"].values
    
    # 5. Models
    models = {
        "LogisticRegression": LogisticRegression(random_state=42),
        "SVM (Linear)": SVC(kernel='linear', C=1.0),
        "SVM (RBF)": SVC(kernel='rbf', C=10.0),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
    }
    
    # 6. Run LOO-CV
    loo = LeaveOneOut()
    scaler = StandardScaler()
    
    results = []
    
    for model_name, model in models.items():
        y_true_all, y_pred_all = [], []
        
        for train_idx, test_idx in loo.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # Scale
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)
            
            # Train/Predict
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            
            y_true_all.append(y_test[0])
            y_pred_all.append(pred[0])
            
        acc = accuracy_score(y_true_all, y_pred_all)
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {acc:.2%}")
        print("Confusion Matrix:")
        cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1, 2])
        print(cm)
        
        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "Confusion Matrix": cm
        })

    # Save summary
    res_df = pd.DataFrame(results)
    output_path = os.path.join(config.OUTPUT_DIR, "classification_results_v12.csv")
    res_df.to_csv(output_path, index=False)
    print("\nResults saved to:", output_path)

if __name__ == "__main__":
    run_classification_experiment()

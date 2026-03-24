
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
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
from sklearn.preprocessing import StandardScaler

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

def run_production_classifier():
    print("=========================================================")
    print("   Production Binary Classifier (Stable vs Changing)")
    print("   Threshold: 40 mOsm")
    print("   Class 0 (Stable): < 40")
    print("   Class 1 (Changing): >= 40")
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
    
    # 3. Create Binary Labels
    # Threshold = 40
    df["Class_Label"] = df["Delta_Osmolarity"].apply(lambda x: 1 if x >= 40 else 0)
    
    print("\nClass Distribution:")
    print(df["Class_Label"].value_counts().sort_index())
    
    # 4. Features (Selected)
    features = ["Delta_OD_940nm", "Delta_OD_610nm", "Delta_OD_705nm", "NIR_Contrast_940_810"]
    X = df[features].values
    y = df["Class_Label"].values
    
    # 5. Models
    # Note: SVM needs 'probability=True' if we want scores later, but for decision we just need predict
    models = {
        "LogisticRegression": LogisticRegression(random_state=42, solver='liblinear'),
        "SVM (Linear)": SVC(kernel='linear', C=1.0, probability=True, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=3, random_state=42)
    }
    
    # 6. Run LOO-CV
    loo = LeaveOneOut()
    scaler = StandardScaler()
    
    results = []
    
    # Store coefficients/importances from the full fit later
    final_models = {}
    
    for model_name, model in models.items():
        y_true_all, y_pred_all = [], []
        
        # LOO Validation Loop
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
        f1 = f1_score(y_true_all, y_pred_all)
        
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {acc:.2%}")
        print(f"F1 Score: {f1:.2f}")
        print("Confusion Matrix:")
        cm = confusion_matrix(y_true_all, y_pred_all, labels=[0, 1])
        print(cm)
        
        results.append({
            "Model": model_name,
            "Accuracy": acc,
            "F1": f1,
            "CM_TP": cm[1][1],
            "CM_TN": cm[0][0],
            "CM_FP": cm[0][1],
            "CM_FN": cm[1][0]
        })
        
        # Train on Full Data for Export
        X_scaled_full = scaler.fit_transform(X)
        model.fit(X_scaled_full, y)
        final_models[model_name] = (model, scaler)

    # 7. Export Coefficients
    print("\n--- Firmware Parameters (Trained on Full Data) ---")
    
    # Logistic Regression Weights
    lr_model, lr_scaler = final_models["LogisticRegression"]
    print("\n[Logistic Regression Coefficients]")
    print(f"Intercept (Bias): {lr_model.intercept_[0]:.4f}")
    for feature, weight in zip(features, lr_model.coef_[0]):
        print(f"Weight {feature}: {weight:.4f}")
        
    print("\n[Scaler Mean/Scale]")
    for feature, mean, scale in zip(features, lr_scaler.mean_, lr_scaler.scale_):
         print(f"{feature}: Mean={mean:.4f}, Scale={scale:.4f}")

    # Random Forest Importances
    rf_model, _ = final_models["RandomForest"]
    print("\n[Random Forest Importances]")
    for feature, imp in zip(features, rf_model.feature_importances_):
        print(f"{feature}: {imp:.4f}")

    # Save summary
    res_df = pd.DataFrame(results)
    output_path = os.path.join(config.OUTPUT_DIR, "production_classifier_results.csv")
    res_df.to_csv(output_path, index=False)
    print("\nResults saved to:", output_path)

if __name__ == "__main__":
    run_production_classifier()

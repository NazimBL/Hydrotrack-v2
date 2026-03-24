
import pandas as pd
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# --- 1. Define 1D CNN Model ---
class SpectralCNN(nn.Module):
    def __init__(self, num_channels=1, num_features=18):
        super(SpectralCNN, self).__init__()
        
        # Input: (Batch, Channels=1, Sequence=18)
        # Treating the 18 wavelengths as a sequence
        
        self.features = nn.Sequential(
            # Conv1: Input (B, 1, 18) -> Output (B, 16, 18)
            nn.Conv1d(in_channels=num_channels, out_channels=16, kernel_size=3, padding=1),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # -> (B, 16, 9)
            
            # Conv2: Input (B, 16, 9) -> Output (B, 32, 9)
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)  # -> (B, 32, 4)
        )
        
        # Calculate Flatten Dim: 32 * 4 = 128
        self.flatten_dim = 32 * 4 
        
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
        
    def forward(self, x):
        x = self.features(x)
        x = self.regressor(x)
        return x

def train_model(model, train_loader, epochs=50, lr=0.001, device='cpu'):
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    model.train()
    for epoch in range(epochs):
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

def evaluate_model(model, test_loader, device='cpu'):
    model.eval()
    preds = []
    actuals = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            preds.extend(outputs.cpu().numpy())
            actuals.extend(targets.cpu().numpy())
    return np.array(actuals), np.array(preds).flatten()

def run_filtered_cnn_analysis():
    print("=========================================================")
    print("   CNN Window Analysis (Filtered: No p9_s7/p9_s8)")
    print("   Model: 1D CNN on 18-band spectral curve")
    print("=========================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_windowed_v14.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    print(f"Total Windows: {len(df)}")
    
    # 2. Filter Outliers
    outliers = ["p9_s7", "p9_s8"]
    df = df[~df["SessionID"].isin(outliers)].reset_index(drop=True)
    print(f"Filtered Windows: {len(df)} (Removed sessions: {outliers})")
    
    # 3. Extract Features (Sequence of Wavelengths)
    # Ensure they are in spectral order
    wavelengths = [
        "410nm", "435nm", "460nm", "485nm", "510nm", "535nm", "560nm", "585nm",
        "610nm", "645nm", "680nm", "705nm", "730nm", "760nm", "810nm", "860nm", "900nm", "940nm"
    ]
    feature_cols = [f"Delta_Mean_{wl}" for wl in wavelengths]
    
    # Check if all exist
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        print(f"Error: Missing columns {missing}")
        return

    X = df[feature_cols].values
    y = df["Delta_Osmolarity"].values
    groups = df["SessionID"].values
    
    print(f"Feature Matrix Shape: {X.shape}")
    
    # 4. Visualization (PCA & t-SNE)
    output_plot_dir = os.path.join(config.OUTPUT_DIR, "plots_cnn_filtered")
    os.makedirs(output_plot_dir, exist_ok=True)
    
    print("Generating Window Visualizations...")
    
    # Standardize for Viz
    scaler_viz = StandardScaler()
    X_viz = scaler_viz.fit_transform(X)
    
    # PCA
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_viz)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_pca[:,0], y=X_pca[:,1], hue=y, palette="coolwarm", s=60, alpha=0.8)
    plt.title("PCA of Spectral Windows (Colored by Delta Osmolarity)")
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.2%})")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.2%})")
    plt.legend(title="Delta Osm")
    plt.savefig(os.path.join(output_plot_dir, "window_pca.png"))
    plt.close()
    
    # t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42)
    X_tsne = tsne.fit_transform(X_viz)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=X_tsne[:,0], y=X_tsne[:,1], hue=y, palette="coolwarm", s=60, alpha=0.8)
    plt.title("t-SNE of Spectral Windows")
    plt.savefig(os.path.join(output_plot_dir, "window_tsne.png"))
    plt.close()
    
    # 5. Prepare Data for CNN
    # Reshape X to (Batch, Channel=1, Sequence=18)
    X_cnn = X.reshape(X.shape[0], 1, X.shape[1])
    
    # Convert to Tensor
    X_tensor = torch.tensor(X_cnn, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    
    # 6. Training Loop (LOGO)
    logo = LeaveOneGroupOut()
    y_true_all, y_pred_all = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")
    
    fold = 1
    for train_idx, test_idx in logo.split(X, y, groups):
        test_group = groups[test_idx][0]
        # print(f"Fold {fold}: Testing on {test_group}")
        fold += 1
        
        X_train, X_test = X_tensor[train_idx], X_tensor[test_idx]
        y_train, y_test = y_tensor[train_idx], y_tensor[test_idx]
        
        # Scale locally (Fit on Train, Transform Test) - IMPORTANT for DL
        # But we need to scale the numpy part and put back to tensor, or use batchnorm in model
        # To match sklearn workflow, let's scale the features (dim 2)
        
        # Flatten for scaling
        X_train_np = X_train.numpy().squeeze(1)
        X_test_np = X_test.numpy().squeeze(1)
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_np)
        X_test_scaled = scaler.transform(X_test_np)
        
        # Reshape back
        X_train_scaled = torch.tensor(X_train_scaled.reshape(X_train.shape), dtype=torch.float32)
        X_test_scaled = torch.tensor(X_test_scaled.reshape(X_test.shape), dtype=torch.float32)
        
        # Dataloaders
        train_ds = TensorDataset(X_train_scaled, y_train)
        test_ds = TensorDataset(X_test_scaled, y_test)
        
        train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
        
        # Init Model
        model = SpectralCNN().to(device)
        
        # Train
        train_model(model, train_loader, epochs=50, lr=0.001, device=device)
        
        # Evaluate
        y_true, y_pred = evaluate_model(model, test_loader, device=device)
        
        y_true_all.extend(y_true)
        y_pred_all.extend(y_pred)
        
    # 7. Final Results
    y_true_all = np.array(y_true_all).flatten()
    y_pred_all = np.array(y_pred_all).flatten()
    
    r2 = r2_score(y_true_all, y_pred_all)
    rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
    
    print("\n--- CNN Results (Filtered) ---")
    print(f"R2 Score: {r2:.4f}")
    print(f"RMSE:     {rmse:.4f}")
    
    # Save Predictions
    res_df = pd.DataFrame({"Actual": y_true_all, "Predicted": y_pred_all})
    res_df.to_csv(os.path.join(output_plot_dir, "cnn_predictions.csv"), index=False)
    
    # Scatter Plot
    plt.figure(figsize=(8, 8))
    sns.scatterplot(x=y_true_all, y=y_pred_all, alpha=0.6)
    plt.plot([min(y_true_all), max(y_true_all)], [min(y_true_all), max(y_true_all)], 'r--')
    plt.xlabel("Actual Delta Osmolarity")
    plt.ylabel("Predicted Delta Osmolarity")
    plt.title(f"CNN Predictions (R2={r2:.2f}, RMSE={rmse:.2f})")
    plt.savefig(os.path.join(output_plot_dir, "cnn_prediction_scatter.png"))
    plt.close()

if __name__ == "__main__":
    run_filtered_cnn_analysis()

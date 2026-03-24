
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import r2_score, mean_squared_error

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# --- 1. Define Model ---
class HydroCNN(nn.Module):
    def __init__(self, num_channels=18, window_size=10):
        super(HydroCNN, self).__init__()
        
        # Input: (Batch, Channels, Time) -> (B, 18, 10)
        
        self.features = nn.Sequential(
            # Conv1: 18 -> 32 filters, kernel 3
            nn.Conv1d(in_channels=num_channels, out_channels=32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2), # Output Time: 10 -> 5
            
            # Conv2: 32 -> 64 filters, kernel 3
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)  # Output Time: 5 -> 2
        )
        
        # Flatten and Dense
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 2, 64), # 64 channels * 2 timepoints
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

def run_cnn_analysis():
    print("---------------------------------------------------")
    print("   CNN 1D Analysis (PyTorch)")
    print("---------------------------------------------------")
    
    # Load Data
    try:
        X = np.load(os.path.join(config.OUTPUT_DIR, "X_cnn_v14.npy"))
        y = np.load(os.path.join(config.OUTPUT_DIR, "y_cnn_v14.npy"))
        groups = np.load(os.path.join(config.OUTPUT_DIR, "groups_cnn_v14.npy"))
    except FileNotFoundError:
        print("Data files not found! Run cnn_pipeline.py first.")
        return

    print(f"Loaded Data: X={X.shape}, y={y.shape}")
    
    # Check shape
    # X shape is (N, Time, Channels) = (N, 10, 18)
    # PyTorch Conv1D expects (N, Channels, Time) -> (N, 18, 10)
    X = np.transpose(X, (0, 2, 1))
    print(f"Transposed for PyTorch: {X.shape}")
    
    # Convert to Tensor
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1)
    
    # Validation Loop
    logo = LeaveOneGroupOut()
    
    y_true_all, y_pred_all = [], []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    for i, (train_idx, test_idx) in enumerate(logo.split(X, y, groups)):
        test_group = groups[test_idx][0]
        # print(f"Fold {i+1}: Testing on {test_group}")
        
        # Split
        X_train, X_test = X_tensor[train_idx], X_tensor[test_idx]
        y_train, y_test = y_tensor[train_idx], y_tensor[test_idx]
        
        # Dataloaders
        train_ds = TensorDataset(X_train, y_train)
        test_ds = TensorDataset(X_test, y_test)
        
        train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        
        # Init Model
        model = HydroCNN().to(device)
        
        # Train
        train_model(model, train_loader, epochs=100, lr=0.001, device=device)
        
        # Evaluate
        y_true, y_pred = evaluate_model(model, test_loader, device=device)
        
        y_true_all.extend(y_true)
        y_pred_all.extend(y_pred)
        
    # Final Metrics
    y_true_all = np.array(y_true_all)
    y_pred_all = np.array(y_pred_all)
    
    r2 = r2_score(y_true_all, y_pred_all)
    rmse = np.sqrt(mean_squared_error(y_true_all, y_pred_all))
    
    print("\n--- CNN Results (LOGO CV) ---")
    print(f"R2 Score: {r2:.4f}")
    print(f"RMSE:     {rmse:.4f}")
    
if __name__ == "__main__":
    run_cnn_analysis()

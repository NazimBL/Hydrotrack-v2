
import pandas as pd
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# --- Models ---
class SimpleMLP(nn.Module):
    def __init__(self, input_dim):
        super(SimpleMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.net(x)

class Simple1DCNN(nn.Module):
    def __init__(self, input_dim):
        super(Simple1DCNN, self).__init__()
        # Input: (Batch, 1, Features) -> Treating features as a sequence
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        # After pool (kernel 2), dimension is input_dim // 2
        flattened_dim = 16 * (input_dim // 2) 
        self.fc1 = nn.Linear(flattened_dim, 16)
        self.fc2 = nn.Linear(16, 1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        # x shape: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return self.sigmoid(x)

# --- Training Helper ---
def train_model(model, X_train, y_train, epochs=20, lr=0.001):
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Convert to tensor
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    model.train()
    for epoch in range(epochs):
        for inputs, targets in loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
    return model

def evaluate_model(model, X_test):
    model.eval()
    X_t = torch.tensor(X_test, dtype=torch.float32)
    with torch.no_grad():
        preds = model(X_t)
    return preds.numpy().flatten()

# --- Main Experiment ---
def run_window_classification():
    print("=========================================================")
    print("   Window-Based Classification Analysis")
    print("   Models: MLP vs 1D-CNN (Majority Vote)")
    print("=========================================================")
    
    # 1. Load Data
    input_file = os.path.join(config.OUTPUT_DIR, "hydrotrack_windowed_v14.csv")
    if not os.path.exists(input_file):
        print(f"Error: Dataset not found at {input_file}")
        return

    df = pd.read_csv(input_file)
    
    # 2. Filter Outliers
    outliers = ["p9_s7", "p9_s8"]
    df = df[~df["SessionID"].isin(outliers)].reset_index(drop=True)
    
    # 3. Features & Labels
    # Use "Delta_Mean..." counterparts of the selected features
    features = [
        "Delta_Mean_940nm", 
        "Delta_Mean_610nm", 
        "Delta_Mean_705nm", 
        "NIR_Contrast_940_810"
    ]
    
    X = df[features].values
    # Label: 1 if Delta >= 40, else 0
    y = (df["Delta_Osmolarity"] >= 40).astype(int).values
    groups = df["SessionID"].values
    
    unique_groups = np.unique(groups)
    print(f"Total Windows: {len(df)}")
    print(f"Total Sessions: {len(unique_groups)}")
    
    # 4. Leave-One-Group-Out CV
    logo = LeaveOneGroupOut()
    scaler = StandardScaler()
    
    results = {"MLP": [], "CNN": []}
    avg_conf_matrices = {"MLP": np.zeros((2,2)), "CNN": np.zeros((2,2))}
    
    # We need to map session -> true label for final accuracy calculation
    session_true_labels = {}
    for g in unique_groups:
        # Get label from first window of this group
        label = y[groups == g][0]
        session_true_labels[g] = label

    # Loop
    for train_idx, test_idx in logo.split(X, y, groups=groups):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        # Identify Test Session
        test_group = groups[test_idx][0]
        true_label = session_true_labels[test_group]
        
        # Scale
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        # --- MLP ---
        mlp = SimpleMLP(input_dim=len(features))
        mlp = train_model(mlp, X_train, y_train)
        pred_probs_mlp = evaluate_model(mlp, X_test)
        # Majority Vote
        pred_label_mlp = 1 if np.mean(pred_probs_mlp > 0.5) > 0.5 else 0
        results["MLP"].append((true_label, pred_label_mlp))

        # --- CNN ---
        cnn = Simple1DCNN(input_dim=len(features))
        cnn = train_model(cnn, X_train, y_train)
        pred_probs_cnn = evaluate_model(cnn, X_test)
        # Majority Vote
        pred_label_cnn = 1 if np.mean(pred_probs_cnn > 0.5) > 0.5 else 0
        results["CNN"].append((true_label, pred_label_cnn))
        
        print(f"Session {test_group}: True={true_label}, MLP={pred_label_mlp}, CNN={pred_label_cnn}")

    # 5. Summarize
    print("\n--- Final Results (Session Level) ---")
    for model_name in ["MLP", "CNN"]:
        y_true = [t for t, p in results[model_name]]
        y_pred = [p for t, p in results[model_name]]
        
        acc = accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        
        print(f"\nModel: {model_name}")
        print(f"Accuracy: {acc:.2%} ({sum(1 for t, p in zip(y_true, y_pred) if t==p)}/{len(y_true)})")
        print(f"Confusion Matrix (TP=Changing):\n{cm}")
        
    output_path = os.path.join(config.OUTPUT_DIR, "window_classification_results.csv")
    res_df = pd.DataFrame() # Just placeholder, printing is enough
    print(f"\nCompleted.")

if __name__ == "__main__":
    run_window_classification()

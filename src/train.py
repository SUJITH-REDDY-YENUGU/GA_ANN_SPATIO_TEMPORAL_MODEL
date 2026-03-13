# src/train.py

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

from src.model_ann import ANNModel
from src.ga_optimizer import genetic_algorithm

# --- Load dataset ---
data_path = os.path.join("data", "dataset_cleaned.csv")
df = pd.read_csv(data_path)

# Drop non-numeric columns (keep features only)
features = df.select_dtypes(include=["float64", "int64"]).dropna(axis=1)

# Example target: Dissolved Oxygen (DO). Change if needed.
X = features.drop(columns=["DO"], errors="ignore")
y = features["DO"] if "DO" in features.columns else features.iloc[:, -1]

# --- Train/Val Split ---
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Normalize
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Convert to tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32)
X_val_tensor = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor = torch.tensor(y_val.values, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=32)

# --- Run Genetic Algorithm ---
device = "cuda" if torch.cuda.is_available() else "cpu"
best_params = genetic_algorithm(train_loader, val_loader, generations=3, population_size=4, device=device)

# --- Train Final Model ---
input_dim = X_train.shape[1]
model = ANNModel(input_dim, best_params["hidden_units"], best_params["dropout"]).to(device)
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"])

epochs = 20
for epoch in range(epochs):
    model.train()
    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        preds = model(X_batch).squeeze()
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}/{epochs} - Loss: {loss.item():.4f}")

# --- Evaluate Final Model ---
model.eval()
with torch.no_grad():
    preds_val = model(X_val_tensor.to(device)).cpu().squeeze().numpy()

rmse = np.sqrt(mean_squared_error(y_val, preds_val))
mae = mean_absolute_error(y_val, preds_val)
r2 = r2_score(y_val, preds_val)

print(f" Evaluation Metrics → RMSE: {rmse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")

# --- Save Best Model ---
os.makedirs("results/models", exist_ok=True)
torch.save(model.state_dict(), "results/models/best_ann_model.pt")

# --- Save Metrics ---
os.makedirs("results/metrics", exist_ok=True)
metrics_path = "results/metrics/evaluation_results.txt"
with open(metrics_path, "w") as f:
    f.write(f"Best Params: {best_params}\n")
    f.write(f"RMSE: {rmse:.4f}\n")
    f.write(f"MAE: {mae:.4f}\n")
    f.write(f"R²: {r2:.4f}\n")

print(f" Metrics saved to {metrics_path}")
print(" Best model saved to results/models/best_ann_model.pt")
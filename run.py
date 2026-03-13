# run.py

import os
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from src.model_ann import ANNModel

# --- Load Cleaned Dataset ---
data_path = os.path.join("data", "dataset_cleaned.csv")
df = pd.read_csv(data_path)

# Use the same features as training
features = df.select_dtypes(include=["float64", "int64"]).dropna(axis=1)

X = features.drop(columns=["DO"], errors="ignore")   # Inputs
y = features["DO"] if "DO" in features.columns else features.iloc[:, -1]  # Target

# --- Prepare Last Week’s Data ---
# Assume last week’s values are used to predict next week
last_week = X.tail(1).values

# Normalize with scaler fitted on full dataset
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
last_week_scaled = scaler.transform(last_week)

# --- Load Best Model ---
input_dim = X.shape[1]
model = ANNModel(input_dim, [64, 32], 0.1)  # Use best params from GA
model.load_state_dict(torch.load("results/models/best_ann_model.pt"))
model.eval()

# --- Predict Next Week ---
with torch.no_grad():
    last_week_tensor = torch.tensor(last_week_scaled, dtype=torch.float32)
    prediction = model(last_week_tensor).item()

print(f" Predicted DO value for next week: {prediction:.4f}")



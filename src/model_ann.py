# src/model_ann.py

import torch
import torch.nn as nn

class ANNModel(nn.Module):
    def __init__(self, input_dim: int, hidden_units: list = [64, 32], dropout_rate: float = 0.2):
        super(ANNModel, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Hidden layers
        for units in hidden_units:
            layers.append(nn.Linear(prev_dim, units))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = units
        
        # Output layer (regression → single value prediction)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

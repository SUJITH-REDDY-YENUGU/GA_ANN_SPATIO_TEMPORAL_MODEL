# src/ga_optimizer.py

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from src.model_ann import ANNModel

# Fitness function: train ANN and return validation loss
def evaluate_solution(solution, train_loader, val_loader, device="cpu"):
    input_dim = next(iter(train_loader))[0].shape[1]
    hidden_units = solution["hidden_units"]
    dropout_rate = solution["dropout"]
    lr = solution["lr"]

    model = ANNModel(input_dim, hidden_units, dropout_rate).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    # Train for a few epochs (lightweight for GA evaluation)
    for epoch in range(5):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(X_batch).squeeze()
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()

    # Validation loss
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_val, y_val in val_loader:
            X_val, y_val = X_val.to(device), y_val.to(device)
            preds = model(X_val).squeeze()
            val_loss += criterion(preds, y_val).item()
    return val_loss / len(val_loader)


# Genetic Algorithm
def genetic_algorithm(train_loader, val_loader, generations=5, population_size=6, device="cpu"):
    # Define search space
    hidden_space = [[32, 16], [64, 32], [128, 64]]
    dropout_space = [0.1, 0.2, 0.3]
    lr_space = [0.001, 0.005, 0.01]

    # Initialize population
    population = [
        {"hidden_units": random.choice(hidden_space),
         "dropout": random.choice(dropout_space),
         "lr": random.choice(lr_space)}
        for _ in range(population_size)
    ]

    for gen in range(generations):
        print(f"Generation {gen+1}/{generations}")
        scores = []
        for sol in population:
            score = evaluate_solution(sol, train_loader, val_loader, device)
            scores.append((score, sol))
            print(f"Solution {sol} → Val Loss: {score:.4f}")

        # Select best half
        scores.sort(key=lambda x: x[0])
        population = [sol for _, sol in scores[:population_size//2]]

        # Crossover + Mutation
        new_population = []
        while len(new_population) < population_size:
            parent1, parent2 = random.sample(population, 2)
            child = {
                "hidden_units": random.choice([parent1["hidden_units"], parent2["hidden_units"]]),
                "dropout": random.choice([parent1["dropout"], parent2["dropout"]]),
                "lr": random.choice([parent1["lr"], parent2["lr"]])
            }
            # Mutation
            if random.random() < 0.2:
                child["lr"] = random.choice(lr_space)
            new_population.append(child)

        population = new_population

    # Return best solution
    best_score, best_sol = min(scores, key=lambda x: x[0])
    print(f"Best Solution: {best_sol} → Val Loss: {best_score:.4f}")
    return best_sol

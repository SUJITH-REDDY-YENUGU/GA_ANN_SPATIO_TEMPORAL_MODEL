# src/preprocessing.py

import pandas as pd
import os

def preprocess_data(input_path: str, output_path: str):
    # Load dataset
    df = pd.read_csv(input_path)

    # --- Basic Cleaning ---
    # Drop duplicates
    df = df.drop_duplicates()

    # Handle missing values (simple fill forward/backward)
    df = df.fillna(method="ffill").fillna(method="bfill")

    # Convert MonitoringDate to datetime
    df["MonitoringDate"] = pd.to_datetime(df["MonitoringDate"], errors="coerce")

    # --- Pivot Indicators ---
    # Each row becomes one station-week with multiple indicators as columns
    df_pivot = df.pivot_table(
        index=["MonitoringLocationIdentifier", "LongitudeMeasure_WGS84",
               "LatitudeMeasure_WGS84", "MonitoringYear", "MonitoringWeek", "MonitoringDate",
               "MonitoringLocationDescriptionText"],
        columns="IndicatorsName",
        values="Value",
        aggfunc="mean"
    ).reset_index()

    # --- Save Cleaned File ---
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_pivot.to_csv(output_path, index=False)
    print(f" (●'◡'●) Preprocessed dataset saved to {output_path}")


if __name__ == "__main__":
    # Paths
    input_file = os.path.join("data", "weekly_land.csv")
    output_file = os.path.join("data", "dataset_cleaned.csv")

    preprocess_data(input_file, output_file)
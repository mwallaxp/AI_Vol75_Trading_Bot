# quick_diagnostic.py
import pandas as pd
import numpy as np

# Load your data
df = pd.read_parquet('data/ohlcv_data.parquet')
print(f"Data shape: {df.shape}")
print(f"Data columns: {list(df.columns)}")

# Check for issues
print(f"\nNaN values: {df.isna().sum().sum()}")
print(f"Inf values: {np.isinf(df.values).sum()}")

# Check data types
print(f"\nData types:")
print(df.dtypes)

# Basic statistics
print(f"\nBasic statistics:")
print(df.describe())

# Save a sample for inspection
df.head(100).to_csv('data_sample.csv')
print("\nSample saved to data_sample.csv")
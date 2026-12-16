import numpy as np
import pandas as pd

# AeroTwin - Day 6
# Continuity Results Analysis

x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Valid field
U1 = 2 * X
V1 = -2 * Y

# Invalid field
U2 = 2 * X
V2 = 2 * Y

# Calculate residuals
valid = np.gradient(U1, x, axis=1) + np.gradient(V1, y, axis=0)
invalid = np.gradient(U2, x, axis=1) + np.gradient(V2, y, axis=0)

# Create results
results = pd.DataFrame({
    "Velocity Field": ["Valid", "Invalid"],
    "Mean Residual": [
        np.mean(np.abs(valid)),
        np.mean(np.abs(invalid))
    ],
    "Maximum Residual": [
        np.max(np.abs(valid)),
        np.max(np.abs(invalid))
    ]
})

print(results)

# Save CSV
results.to_csv("dataset/day6_continuity_results.csv", index=False)

print("\nDay 6 CSV Results Saved Successfully!")
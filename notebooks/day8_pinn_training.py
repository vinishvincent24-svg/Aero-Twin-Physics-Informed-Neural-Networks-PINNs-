
import numpy as np
import pandas as pd

# AeroTwin - Day 8
# Reference Training Dataset

x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Reference velocity field
a = 1.0
rho = 1.225

U = a * X
V = -a * Y

# Reference pressure
P = 100000 - 0.5 * rho * a**2 * (X**2 + Y**2)

# Create dataset
data = pd.DataFrame({
    "X": X.flatten(),
    "Y": Y.flatten(),
    "U": U.flatten(),
    "V": V.flatten(),
    "Pressure": P.flatten()
})

data.to_csv(
    "dataset/day8_reference_data.csv",
    index=False
)

print("AEROTWIN - DAY 8 TRAINING DATA")
print("--------------------------------")
print("Total Data Points:", len(data))
print("\nFirst Five Rows:")
print(data.head())

print("\nReference Dataset Saved Successfully!")

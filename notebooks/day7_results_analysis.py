
import numpy as np
import pandas as pd

# AeroTwin - Day 7
# Momentum Results Analysis

rho = 1.225
nu = 1.5e-5
a = 1.0

x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Velocity and pressure fields
U = a * X
V = -a * Y

P = 100000 - 0.5 * rho * a**2 * (X**2 + Y**2)

# Analytical momentum residuals
residual_x = np.zeros_like(X)
residual_y = np.zeros_like(Y)

# Create results dataset
results = pd.DataFrame({
    "X Position": X.flatten(),
    "Y Position": Y.flatten(),
    "Horizontal Velocity": U.flatten(),
    "Vertical Velocity": V.flatten(),
    "Pressure": P.flatten(),
    "X Momentum Residual": residual_x.flatten(),
    "Y Momentum Residual": residual_y.flatten()
})

# Save CSV
results.to_csv(
    "dataset/day7_momentum_results.csv",
    index=False
)

print("AEROTWIN - DAY 7 RESULTS")
print("-----------------------------")
print(results.head())

print("\nTotal Data Points:", len(results))
print("Mean Pressure:", results["Pressure"].mean())
print("Mean X Residual:", results["X Momentum Residual"].abs().mean())
print("Mean Y Residual:", results["Y Momentum Residual"].abs().mean())

print("\nDay 7 CSV Saved Successfully!")

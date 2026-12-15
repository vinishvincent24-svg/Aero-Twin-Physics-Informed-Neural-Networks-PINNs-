
import numpy as np
import pandas as pd

# AeroTwin - Day 5
# Reynolds Number Comparison

air_density = 1.225
dynamic_viscosity = 1.81e-5
chord_length = 1.0

velocities = [5, 10, 15, 20, 25]

results = []

for velocity in velocities:

    Re = (
        air_density * velocity * chord_length
    ) / dynamic_viscosity

    results.append({
        "Air Velocity (m/s)": velocity,
        "Reynolds Number": round(Re, 2)
    })

df = pd.DataFrame(results)

print("\nAEROTWIN - REYNOLDS NUMBER ANALYSIS")
print("-----------------------------------")
print(df.to_string(index=False))

df.to_csv("dataset/day5_reynolds_results.csv", index=False)

print("\nDataset saved successfully!")

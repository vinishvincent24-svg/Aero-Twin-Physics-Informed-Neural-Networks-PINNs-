
import numpy as np
import pandas as pd

# AeroTwin - Day 4
# Results Analysis

V = 10
angles = [0, 5, 10, 15]

results = []

for angle in angles:
    alpha = np.radians(angle)

    U = V * np.cos(alpha)
    W = V * np.sin(alpha)

    results.append({
        "Angle (Degrees)": angle,
        "Horizontal Velocity": round(U, 3),
        "Vertical Velocity": round(W, 3),
        "Total Velocity": round(np.sqrt(U**2 + W**2), 3)
    })

df = pd.DataFrame(results)

print("\nAEROTWIN - DAY 4 RESULTS")
print("------------------------")
print(df.to_string(index=False))

df.to_csv("dataset/day4_results.csv", index=False)

print("\nResults saved successfully!")

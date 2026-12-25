import pandas as pd
import matplotlib.pyplot as plt

# Load Day 13 comparison results
data = pd.read_csv("dataset/day13_model_comparison.csv")

print("\nDAY 14 - MODEL PERFORMANCE ANALYSIS")
print("-----------------------------------")

print("\nOriginal Model Results:")
print(data.to_string(index=False))

# Calculate average MAE
mae_columns = ["U_MAE", "V_MAE", "Pressure_MAE"]

data["Average_MAE"] = data[mae_columns].mean(axis=1)

print("\nAverage MAE:")
print(data[["Model", "Average_MAE"]].to_string(index=False))

# Find best model based on average MAE
best_model = data.loc[data["Average_MAE"].idxmin()]

print("\nBest Overall Model (based on average MAE):")
print(best_model["Model"])
print(f"Average MAE: {best_model['Average_MAE']:.6f}")

# Save analysis results
data.to_csv(
    "dataset/day14_performance_analysis.csv",
    index=False
)

# Create average MAE graph
plt.figure(figsize=(8, 5))

plt.bar(data["Model"], data["Average_MAE"])

plt.title("Average MAE Comparison of PINN Models")
plt.xlabel("Model")
plt.ylabel("Average MAE")

plt.tight_layout()
plt.savefig("graphs/day14_average_mae.png", dpi=300)
plt.show()

print("\nDay 14 Performance Analysis Completed!")
import pandas as pd
import matplotlib.pyplot as plt

# AeroTwin - Day 21
# Final Model Performance Evaluation

data = pd.read_csv(
    "dataset/day20_final_testing_results.csv"
)

parameters = ["U", "V", "Pressure"]
mae_values = []

for parameter in parameters:

    actual = data[f"Actual_{parameter}"]
    predicted = data[f"Predicted_{parameter}"]

    mae = (actual - predicted).abs().mean()
    mae_values.append(mae)

    print(parameter, "MAE:", mae)

# Save results
summary = pd.DataFrame({
    "Parameter": parameters,
    "MAE": mae_values
})

summary.to_csv(
    "dataset/day21_final_performance.csv",
    index=False
)

# Create graph
plt.figure(figsize=(8, 5))

plt.bar(parameters, mae_values)

plt.title("AeroTwin - Final Model Performance")
plt.xlabel("Parameters")
plt.ylabel("Mean Absolute Error")
plt.grid(axis="y")

plt.tight_layout()

plt.savefig(
    "graphs/day21_final_performance.png",
    dpi=300
)

plt.show()

print("Day 21 Completed Successfully!")
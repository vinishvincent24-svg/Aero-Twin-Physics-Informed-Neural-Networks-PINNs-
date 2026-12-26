import pandas as pd
import matplotlib.pyplot as plt
import shutil
import os

# Load Day 14 performance results
data = pd.read_csv("dataset/day14_performance_analysis.csv")

print("\nDAY 15 - FINAL MODEL SELECTION")
print("--------------------------------")

# Display model performance
print(data[["Model", "U_MAE", "V_MAE",
            "Pressure_MAE", "Average_MAE"]])

# Select model with lowest average MAE
best_model = data.loc[data["Average_MAE"].idxmin()]

print("\nSelected Model:", best_model["Model"])
print(f"Average MAE: {best_model['Average_MAE']:.6f}")

# Model checkpoint paths
model_files = {
    "Day 9": "day8_aerotwin_pinn.pth",
    "Day 10": "day10_improved_pinn.pth",
    "Day 11": "day11_physics_informed_pinn.pth"
}

selected_model = best_model["Model"]
source_file = model_files[selected_model]

# Copy selected model as final model
if os.path.exists(source_file):
    shutil.copy(source_file, "final_aerotwin_pinn.pth")
    print("\nFinal model saved as final_aerotwin_pinn.pth")
else:
    print("\nModel file not found:", source_file)

# Save selection summary
best_model.to_frame().T.to_csv(
    "dataset/day15_final_model_selection.csv",
    index=False
)

# Create model comparison graph
plt.figure(figsize=(8, 5))

plt.bar(data["Model"], data["Average_MAE"])

plt.title("Final PINN Model Selection")
plt.xlabel("Model")
plt.ylabel("Average MAE")

plt.tight_layout()

plt.savefig(
    "graphs/day15_final_model_selection.png",
    dpi=300
)

plt.show()

print("\nDay 15 Model Selection Completed!")
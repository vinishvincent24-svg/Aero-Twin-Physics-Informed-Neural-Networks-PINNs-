
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =====================================
# DAY 12 - MODEL PERFORMANCE EVALUATION
# =====================================

# Step 1: Device setup
device = torch.device("cpu")

# Step 2: Define PINN architecture
class AeroTwinPINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 64),
            nn.Tanh(),

            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.network(x)


# Step 3: Load Day 11 trained model
model = AeroTwinPINN().to(device)

model.load_state_dict(
    torch.load(
        "day11_physics_informed_pinn.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Day 11 PINN model loaded successfully!")


# Step 4: Load evaluation dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X = data[["X", "Y"]].values

Y = data[["U", "V"]].values

pressure = data["Pressure"].values - 100000

Y = np.column_stack((Y, pressure))

X_tensor = torch.tensor(
    X, dtype=torch.float32
).to(device)

Y_tensor = torch.tensor(
    Y, dtype=torch.float32
).to(device)

print("Evaluation dataset loaded successfully!")
print("Total samples:", len(data))


# Step 5: Generate predictions
with torch.no_grad():
    predictions = model(X_tensor)

actual = Y_tensor.cpu().numpy()
predicted = predictions.cpu().numpy()


# Step 6: Calculate MAE
u_mae = np.mean(
    np.abs(actual[:, 0] - predicted[:, 0])
)

v_mae = np.mean(
    np.abs(actual[:, 1] - predicted[:, 1])
)

pressure_mae = np.mean(
    np.abs(actual[:, 2] - predicted[:, 2])
)

print("\nDAY 11 MODEL PERFORMANCE")
print("------------------------")
print(f"U Velocity MAE: {u_mae:.6f}")
print(f"V Velocity MAE: {v_mae:.6f}")
print(f"Pressure MAE: {pressure_mae:.6f}")


# Step 7: Save prediction results
results = pd.DataFrame({
    "X": X[:, 0],
    "Y": X[:, 1],
    "Actual_U": actual[:, 0],
    "Predicted_U": predicted[:, 0],
    "Actual_V": actual[:, 1],
    "Predicted_V": predicted[:, 1],
    "Actual_Pressure": actual[:, 2],
    "Predicted_Pressure": predicted[:, 2]
})

results.to_csv(
    "dataset/day12_evaluation_results.csv",
    index=False
)

print("\nPrediction results saved successfully!")


# Step 8: Save MAE summary
mae_results = pd.DataFrame({
    "Variable": [
        "U Velocity",
        "V Velocity",
        "Pressure"
    ],
    "MAE": [
        u_mae,
        v_mae,
        pressure_mae
    ]
})

mae_results.to_csv(
    "dataset/day12_mae_summary.csv",
    index=False
)

print("MAE summary saved successfully!")
print(mae_results)


# Step 9: Actual vs Predicted graph
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].scatter(actual[:, 0], predicted[:, 0], alpha=0.5)
axes[0].set_title("U Velocity")
axes[0].set_xlabel("Actual U")
axes[0].set_ylabel("Predicted U")

axes[1].scatter(actual[:, 1], predicted[:, 1], alpha=0.5)
axes[1].set_title("V Velocity")
axes[1].set_xlabel("Actual V")
axes[1].set_ylabel("Predicted V")

axes[2].scatter(actual[:, 2], predicted[:, 2], alpha=0.5)
axes[2].set_title("Pressure")
axes[2].set_xlabel("Actual Pressure")
axes[2].set_ylabel("Predicted Pressure")

plt.tight_layout()

plt.savefig(
    "graphs/day12_actual_vs_predicted.png",
    dpi=300
)

plt.show()

print("\nDay 12 evaluation completed successfully!")

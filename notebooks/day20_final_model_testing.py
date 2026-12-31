
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# Day 20 - Final PINN Model Testing

# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X_test = data[["X", "Y"]].values

Y_test = data[["U", "V"]].copy()
Y_test["Pressure"] = data["Pressure"] - 100000
Y_test = Y_test[["U", "V", "Pressure"]].values

# Convert to tensors
X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
)

# Define final model architecture
class AeroTwinPINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)


# Load selected final model
model = AeroTwinPINN()

model.load_state_dict(
    torch.load(
        "final_aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Predict
with torch.no_grad():
    predictions = model(X_test_tensor).numpy()

# Calculate MAE
mae = np.mean(
    np.abs(Y_test - predictions),
    axis=0
)

print("AeroTwin - Day 20 Final Model Testing")
print("------------------------------------")
print("Testing Samples:", len(X_test))
print("U Velocity MAE:", mae[0])
print("V Velocity MAE:", mae[1])
print("Pressure MAE:", mae[2])

# Save predictions
results = pd.DataFrame({
    "Actual_U": Y_test[:, 0],
    "Predicted_U": predictions[:, 0],
    "Actual_V": Y_test[:, 1],
    "Predicted_V": predictions[:, 1],
    "Actual_Pressure": Y_test[:, 2],
    "Predicted_Pressure": predictions[:, 2]
})

results.to_csv(
    "dataset/day20_final_testing_results.csv",
    index=False
)

# Save MAE summary
summary = pd.DataFrame({
    "Parameter": ["U Velocity", "V Velocity", "Pressure"],
    "MAE": mae
})

summary.to_csv(
    "dataset/day20_final_mae_summary.csv",
    index=False
)

# Create comparison graph
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

labels = ["U Velocity", "V Velocity", "Pressure"]

for i in range(3):
    axes[i].scatter(
        Y_test[:, i],
        predictions[:, i],
        alpha=0.6
    )

    axes[i].set_xlabel("Actual")
    axes[i].set_ylabel("Predicted")
    axes[i].set_title(labels[i])
    axes[i].grid(True)

plt.suptitle("AeroTwin - Final Model Testing")
plt.tight_layout()

plt.savefig(
    "graphs/day20_final_model_testing.png",
    dpi=300
)

plt.show()

print("\nDay 20 Testing Completed!")
print("Results saved successfully!")

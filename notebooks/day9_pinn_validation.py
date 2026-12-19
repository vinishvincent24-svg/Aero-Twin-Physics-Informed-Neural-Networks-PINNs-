import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split

# AeroTwin - Day 9
# PINN Model Validation

# Load dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X = data[["X", "Y"]].values

Y = data[["U", "V"]].copy()
Y["Pressure"] = data["Pressure"] - 100000
Y = Y[["U", "V", "Pressure"]].values

# Split dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

# Convert testing inputs to tensor
X_test_tensor = torch.tensor(
    X_test, dtype=torch.float32
)

# Define same neural network architecture as Day 8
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


# Load trained model
model = AeroTwinPINN()

model.load_state_dict(
    torch.load(
        "day8_aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Predict unseen testing data
with torch.no_grad():
    predictions = model(X_test_tensor).numpy()

print("AeroTwin - Day 9 PINN Validation")
print("--------------------------------")
print("Testing Samples:", len(X_test))
print("Prediction Shape:", predictions.shape)
print("First 5 Predictions:")
print(predictions[:5])

print("\nModel Prediction Completed!")
# Calculate Mean Absolute Error
mae = np.mean(np.abs(Y_test - predictions), axis=0)

print("\nModel Validation Results")
print("------------------------")
print("U Velocity MAE:", mae[0])
print("V Velocity MAE:", mae[1])
print("Pressure MAE:", mae[2])
import matplotlib.pyplot as plt

# Actual vs Predicted Velocity

plt.figure(figsize=(8, 5))

plt.scatter(
    Y_test[:, 0],
    predictions[:, 0],
    alpha=0.6,
    label="U Velocity"
)

plt.xlabel("Actual U Velocity")
plt.ylabel("Predicted U Velocity")
plt.title("AeroTwin - Actual vs Predicted U Velocity")
plt.legend()
plt.grid(True)

plt.savefig("graphs/day9_velocity_validation.png", dpi=300)
plt.show()

print("Day 9 Validation Graph Saved Successfully!")
# Save validation predictions to CSV

results = pd.DataFrame({
    "Actual_U": Y_test[:, 0],
    "Predicted_U": predictions[:, 0],
    "Actual_V": Y_test[:, 1],
    "Predicted_V": predictions[:, 1],
    "Actual_Pressure": Y_test[:, 2],
    "Predicted_Pressure": predictions[:, 2]
})

results.to_csv(
    "dataset/day9_validation_results.csv",
    index=False
)

print("Validation Results Saved Successfully!")
print("File: dataset/day9_validation_results.csv")
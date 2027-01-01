
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# AeroTwin - Day 22
# Final Airflow and Pressure Visualization

# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

# Create coordinate grid
x = np.linspace(-2, 2, 100)
y = np.linspace(-2, 2, 80)

X, Y = np.meshgrid(x, y)

points = np.column_stack((X.ravel(), Y.ravel()))
points_tensor = torch.tensor(points, dtype=torch.float32)

# Define final PINN model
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
        "final_aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Predict airflow and pressure
with torch.no_grad():
    predictions = model(points_tensor).numpy()

U = predictions[:, 0].reshape(X.shape)
V = predictions[:, 1].reshape(X.shape)
P = predictions[:, 2].reshape(X.shape)

# Airflow visualization
plt.figure(figsize=(10, 6))

speed = np.sqrt(U**2 + V**2)

plt.streamplot(
    X, Y, U, V,
    color=speed,
    cmap="viridis",
    density=1.5
)

plt.title("AeroTwin - Final Airflow Prediction")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.colorbar(label="Velocity Magnitude")

plt.tight_layout()
plt.savefig("graphs/day22_final_airflow.png", dpi=300)
plt.show()

# Pressure visualization
plt.figure(figsize=(10, 6))

contour = plt.contourf(
    X, Y, P,
    levels=30,
    cmap="coolwarm"
)

plt.title("AeroTwin - Final Pressure Distribution")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.colorbar(contour, label="Gauge Pressure")

plt.tight_layout()
plt.savefig("graphs/day22_final_pressure.png", dpi=300)
plt.show()

# Save prediction dataset
results = pd.DataFrame({
    "X": X.ravel(),
    "Y": Y.ravel(),
    "U": U.ravel(),
    "V": V.ravel(),
    "Pressure": P.ravel()
})

results.to_csv(
    "dataset/day22_final_visualization_results.csv",
    index=False
)

print("Day 22 Final Visualization Completed Successfully!")

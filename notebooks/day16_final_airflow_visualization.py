import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt


# Final PINN model architecture
class PINN(nn.Module):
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


# Load final selected model
model = PINN()

model.load_state_dict(
    torch.load(
        "final_aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Final PINN model loaded successfully!")


# Generate coordinate points
x = np.linspace(-2, 2, 50)
y = np.linspace(-2, 2, 50)

X, Y = np.meshgrid(x, y)

coordinates = np.column_stack((X.flatten(), Y.flatten()))

input_tensor = torch.tensor(
    coordinates,
    dtype=torch.float32
)


# Predict velocity and pressure
with torch.no_grad():
    predictions = model(input_tensor).numpy()

U = predictions[:, 0].reshape(X.shape)
V = predictions[:, 1].reshape(Y.shape)
P = predictions[:, 2].reshape(X.shape)


# Calculate velocity magnitude
velocity = np.sqrt(U**2 + V**2)


# Plot airflow velocity
plt.figure(figsize=(10, 6))

plt.streamplot(
    X, Y, U, V,
    density=1.5,
    color=velocity,
    cmap="viridis"
)

plt.colorbar(label="Velocity Magnitude")
plt.title("Final PINN Predicted Airflow")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.tight_layout()

plt.savefig(
    "graphs/day16_final_airflow.png",
    dpi=300
)

plt.show()


# Plot pressure distribution
plt.figure(figsize=(8, 6))

plt.contourf(X, Y, P, levels=30, cmap="coolwarm")

plt.colorbar(label="Gauge Pressure")
plt.title("Final PINN Predicted Pressure Distribution")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.tight_layout()

plt.savefig(
    "graphs/day16_final_pressure.png",
    dpi=300
)

plt.show()


print("\nDay 16 Airflow Visualization Completed!")
print("Generated graphs:")
print("1. graphs/day16_final_airflow.png")
print("2. graphs/day16_final_pressure.png")
import pandas as pd

# Save predicted airflow results
results = pd.DataFrame({
    "X": X.flatten(),
    "Y": Y.flatten(),
    "U_Velocity": U.flatten(),
    "V_Velocity": V.flatten(),
    "Velocity_Magnitude": velocity.flatten(),
    "Pressure": P.flatten()
})

results.to_csv(
    "dataset/day16_final_predictions.csv",
    index=False
)

print("Prediction dataset saved successfully!")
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


# Load selected model
model = PINN()

model.load_state_dict(
    torch.load(
        "final_aerotwin_pinn.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

print("Final PINN model loaded!")


# Generate airflow coordinates
x = np.linspace(-2, 2, 100)
y = np.linspace(-1, 1, 60)

X, Y = np.meshgrid(x, y)

coordinates = np.column_stack((X.flatten(), Y.flatten()))

input_tensor = torch.tensor(
    coordinates,
    dtype=torch.float32
)


# Predict velocity
with torch.no_grad():
    predictions = model(input_tensor).numpy()

U = predictions[:, 0].reshape(X.shape)
V = predictions[:, 1].reshape(Y.shape)

velocity = np.sqrt(U**2 + V**2)


# NACA 0012 wing profile
chord = 1.0
thickness = 0.12

x_wing = np.linspace(0, chord, 200)

yt = 5 * thickness * (
    0.2969 * np.sqrt(x_wing)
    - 0.1260 * x_wing
    - 0.3516 * x_wing**2
    + 0.2843 * x_wing**3
    - 0.1015 * x_wing**4
)

upper = yt
lower = -yt


# Plot wing and predicted airflow
plt.figure(figsize=(12, 6))

plt.streamplot(
    X, Y, U, V,
    density=1.5,
    color=velocity,
    cmap="viridis"
)

plt.plot(x_wing, upper, color="black", linewidth=2)
plt.plot(x_wing, lower, color="black", linewidth=2)

plt.fill_between(
    x_wing,
    upper,
    lower,
    color="gray",
    alpha=0.5
)

plt.title("PINN Predicted Airflow Around NACA 0012 Wing")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.colorbar(label="Velocity Magnitude")

plt.xlim(-1, 2)
plt.ylim(-0.5, 0.5)

plt.tight_layout()

plt.savefig(
    "graphs/day17_wing_airflow.png",
    dpi=300
)

plt.show()

print("Day 17 Wing Airflow Visualization Completed!")
import pandas as pd

# Save wing airflow prediction results
results = pd.DataFrame({
    "X": X.flatten(),
    "Y": Y.flatten(),
    "U_Velocity": U.flatten(),
    "V_Velocity": V.flatten(),
    "Velocity_Magnitude": velocity.flatten()
})

results.to_csv(
    "dataset/day17_wing_airflow_results.csv",
    index=False
)

print("Day 17 prediction results saved successfully!")
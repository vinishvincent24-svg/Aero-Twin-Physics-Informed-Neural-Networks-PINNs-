
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# AeroTwin - Day 8
# PINN Model Evaluation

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

    def forward(self, inputs):
        return self.network(inputs)


# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

coordinates = torch.tensor(
    data[["X", "Y"]].values,
    dtype=torch.float32
)

# Load trained model
model = AeroTwinPINN()
model.load_state_dict(
    torch.load("day8_aerotwin_pinn.pth", map_location="cpu")
)
model.eval()

# Generate predictions
with torch.no_grad():
    predictions = model(coordinates).numpy()

# Convert pressure back to original scale
predicted_u = predictions[:, 0]
predicted_v = predictions[:, 1]
predicted_p = predictions[:, 2] + 100000

# Calculate errors
u_mae = np.mean(np.abs(predicted_u - data["U"].values))
v_mae = np.mean(np.abs(predicted_v - data["V"].values))
p_mae = np.mean(np.abs(predicted_p - data["Pressure"].values))

print("AEROTWIN - PINN EVALUATION")
print("-----------------------------")
print("U Velocity MAE:", u_mae)
print("V Velocity MAE:", v_mae)
print("Pressure MAE:", p_mae)

# Save prediction results
results = data.copy()
results["Predicted U"] = predicted_u
results["Predicted V"] = predicted_v
results["Predicted Pressure"] = predicted_p

results.to_csv(
    "dataset/day8_pinn_predictions.csv",
    index=False
)

# Plot velocity comparison
plt.figure(figsize=(10, 5))

plt.plot(data["U"].values[:100], label="Reference U")
plt.plot(predicted_u[:100], label="Predicted U")

plt.title("AeroTwin - U Velocity Prediction")
plt.xlabel("Data Point")
plt.ylabel("Velocity")
plt.legend()
plt.grid(True)

plt.savefig("graphs/day8_velocity_prediction.png", dpi=300)
plt.show()

print("\nPINN Evaluation Completed!")


import torch
import torch.nn as nn

# AeroTwin - Day 11
# Physics Loss Integration

# Air properties
rho = 1.225
mu = 1.81e-5
nu = mu / rho

# Improved PINN architecture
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

    def forward(self, coordinates):
        return self.network(coordinates)


# Physics residual calculation
def calculate_physics_loss(model, coordinates):

    coordinates = coordinates.clone().detach()
    coordinates.requires_grad_(True)

    output = model(coordinates)

    u = output[:, 0:1]
    v = output[:, 1:2]
    p = output[:, 2:3]

    def derivative(value, coordinate):
        return torch.autograd.grad(
            value,
            coordinate,
            grad_outputs=torch.ones_like(value),
            create_graph=True,
            retain_graph=True
        )[0]

    du = derivative(u, coordinates)
    dv = derivative(v, coordinates)
    dp = derivative(p, coordinates)

    u_x = du[:, 0:1]
    u_y = du[:, 1:2]
    v_x = dv[:, 0:1]
    v_y = dv[:, 1:2]

    p_x = dp[:, 0:1]
    p_y = dp[:, 1:2]

    u_xx = derivative(u_x, coordinates)[:, 0:1]
    u_yy = derivative(u_y, coordinates)[:, 1:2]
    v_xx = derivative(v_x, coordinates)[:, 0:1]
    v_yy = derivative(v_y, coordinates)[:, 1:2]

    # Continuity equation
    continuity = u_x + v_y

    # Momentum equations
    momentum_x = (
        u * u_x + v * u_y
        + p_x / rho
        - nu * (u_xx + u_yy)
    )

    momentum_y = (
        u * v_x + v * v_y
        + p_y / rho
        - nu * (v_xx + v_yy)
    )

    continuity_loss = torch.mean(continuity ** 2)
    momentum_x_loss = torch.mean(momentum_x ** 2)
    momentum_y_loss = torch.mean(momentum_y ** 2)

    total_physics_loss = (
        continuity_loss
        + momentum_x_loss
        + momentum_y_loss
    )

    return total_physics_loss


print("Day 11 Physics Equations Setup Successfully!")

# Create model
model = AeroTwinPINN()

# Generate sample coordinates
x = torch.linspace(-2, 2, 10)
y = torch.linspace(-2, 2, 10)

X, Y = torch.meshgrid(x, y, indexing="ij")

coordinates = torch.stack(
    [X.flatten(), Y.flatten()],
    dim=1
)

# Calculate physics loss
physics_loss = calculate_physics_loss(
    model, coordinates
)

print("\nDay 11 - Physics Loss Test")
print("--------------------------")
print("Number of Points:", len(coordinates))
print("Physics Loss:", physics_loss.item())

print("\nPhysics Loss Calculation Successful!")

# Day 11 - Combined Loss Test

import pandas as pd

# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X_data = data[["X", "Y"]].values
Y_data = data[["U", "V"]].copy()

# Convert pressure to gauge pressure
Y_data["Pressure"] = data["Pressure"] - 100000
Y_data = Y_data[["U", "V", "Pressure"]].values

# Convert into tensors
X_tensor = torch.tensor(X_data, dtype=torch.float32)
Y_tensor = torch.tensor(Y_data, dtype=torch.float32)

# Data prediction
predictions = model(X_tensor)

# Calculate data loss
criterion = nn.MSELoss()
data_loss = criterion(predictions, Y_tensor)

# Calculate physics loss
physics_loss = calculate_physics_loss(model, X_tensor)

# Combine losses
total_loss = data_loss + physics_loss

print("\nCombined Loss Results")
print("---------------------")
print("Data Loss:", data_loss.item())
print("Physics Loss:", physics_loss.item())
print("Total Loss:", total_loss.item())

# Day 11 - PINN Training

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

epochs = 1000

data_loss_history = []
physics_loss_history = []
total_loss_history = []

for epoch in range(epochs):

    optimizer.zero_grad()

    # Data loss
    predictions = model(X_tensor)
    data_loss = criterion(predictions, Y_tensor)

    # Physics loss
    physics_loss = calculate_physics_loss(
        model, X_tensor
    )

    # Combined loss
    total_loss = data_loss + physics_loss

    total_loss.backward()
    optimizer.step()

    data_loss_history.append(data_loss.item())
    physics_loss_history.append(physics_loss.item())
    total_loss_history.append(total_loss.item())

    if (epoch + 1) % 100 == 0:
        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Data: {data_loss.item():.6f} | "
            f"Physics: {physics_loss.item():.6f} | "
            f"Total: {total_loss.item():.6f}"
        )

# Save trained model
torch.save(
    model.state_dict(),
    "day11_physics_informed_pinn.pth"
)

print("\nDay 11 PINN Training Completed!")
# Day 11 - Training Loss Visualization

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.plot(data_loss_history, label="Data Loss")
plt.plot(physics_loss_history, label="Physics Loss")
plt.plot(total_loss_history, label="Total Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Day 11 - PINN Training Loss")
plt.legend()
plt.grid(True)

plt.savefig("graphs/day11_training_loss.png", dpi=300)
plt.show()

print("Day 11 training loss graph saved successfully!")# Day 11 - Save Prediction Results

import pandas as pd

model.eval()

with torch.no_grad():
    final_predictions = model(X_tensor).numpy()

results = pd.DataFrame({
    "X": X_tensor[:, 0].numpy(),
    "Y": X_tensor[:, 1].numpy(),
    "Actual_U": Y_tensor[:, 0].numpy(),
    "Predicted_U": final_predictions[:, 0],
    "Actual_V": Y_tensor[:, 1].numpy(),
    "Predicted_V": final_predictions[:, 1],
    "Actual_Pressure": Y_tensor[:, 2].numpy(),
    "Predicted_Pressure": final_predictions[:, 2]
})

results.to_csv("dataset/day11_pinn_predictions.csv", index=False)

print("Day 11 prediction CSV saved successfully!")
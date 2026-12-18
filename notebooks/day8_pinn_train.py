
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# AeroTwin - Day 8
# Physics-Informed Neural Network Training

torch.manual_seed(42)

rho = 1.225
nu = 1.5e-5

# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

coordinates = torch.tensor(
    data[["X", "Y"]].values,
    dtype=torch.float32
)

# Use gauge pressure to avoid large output values
target_values = torch.tensor(
    np.column_stack((
        data["U"].values,
        data["V"].values,
        data["Pressure"].values - 100000
    )),
    dtype=torch.float32
)

# Neural network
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


model = AeroTwinPINN()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)
data_loss_history = []
physics_loss_history = []
# Training
epochs = 2000

print("AEROTWIN - PINN TRAINING")
print("-------------------------------")

for epoch in range(epochs):

    optimizer.zero_grad()

    # Data loss
    predictions = model(coordinates)

    data_loss = torch.mean(
        (predictions - target_values) ** 2
    )

    # Physics loss
    coords = coordinates.clone().detach().requires_grad_(True)

    output = model(coords)

    u = output[:, 0:1]
    v = output[:, 1:2]
    p = output[:, 2:3]

    def derivative(value):
        return torch.autograd.grad(
            value,
            coords,
            grad_outputs=torch.ones_like(value),
            create_graph=True
        )[0]

    grad_u = derivative(u)
    grad_v = derivative(v)
    grad_p = derivative(p)

    du_dx = grad_u[:, 0:1]
    du_dy = grad_u[:, 1:2]
    dv_dx = grad_v[:, 0:1]
    dv_dy = grad_v[:, 1:2]

    dp_dx = grad_p[:, 0:1]
    dp_dy = grad_p[:, 1:2]

    grad_du_dx = derivative(du_dx)
    grad_du_dy = derivative(du_dy)
    grad_dv_dx = derivative(dv_dx)
    grad_dv_dy = derivative(dv_dy)

    d2u_dx2 = grad_du_dx[:, 0:1]
    d2u_dy2 = grad_du_dy[:, 1:2]
    d2v_dx2 = grad_dv_dx[:, 0:1]
    d2v_dy2 = grad_dv_dy[:, 1:2]

    continuity = du_dx + dv_dy

    momentum_x = (
        u * du_dx
        + v * du_dy
        + dp_dx / rho
        - nu * (d2u_dx2 + d2u_dy2)
    )

    momentum_y = (
        u * dv_dx
        + v * dv_dy
        + dp_dy / rho
        - nu * (d2v_dx2 + d2v_dy2)
    )

    physics_loss = (
        torch.mean(continuity ** 2)
        + torch.mean(momentum_x ** 2)
        + torch.mean(momentum_y ** 2)
    )

    total_loss = data_loss + physics_loss

    total_loss.backward()
    optimizer.step()
    data_loss_history.append(data_loss.item())
    physics_loss_history.append(physics_loss.item())

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Data Loss: {data_loss.item():.6f} | "
            f"Physics Loss: {physics_loss.item():.6f} | "
            f"Total Loss: {total_loss.item():.6f}"
        )

# Save trained model
torch.save(
    model.state_dict(),
    "day8_aerotwin_pinn.pth"
)

print("\nPINN Training Completed!")
print("Model saved successfully!")
import matplotlib.pyplot as plt

plt.figure(figsize=(9, 5))

plt.plot(data_loss_history, label="Data Loss")
plt.plot(physics_loss_history, label="Physics Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("AeroTwin - PINN Training Loss")

plt.legend()
plt.grid(True)

plt.savefig("graphs/day8_pinn_training_loss.png", dpi=300)
plt.show()

print("Training Loss Graph Saved Successfully!")
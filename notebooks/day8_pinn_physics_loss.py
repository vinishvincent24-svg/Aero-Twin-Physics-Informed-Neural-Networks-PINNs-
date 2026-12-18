
import torch
import torch.nn as nn

# AeroTwin - Day 8
# Physics-Informed Loss Function

# Neural Network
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


# Air properties
rho = 1.225
nu = 1.5e-5

# Create coordinate points
x = torch.linspace(-2, 2, 20)
y = torch.linspace(-2, 2, 20)

X, Y = torch.meshgrid(x, y, indexing="ij")

coordinates = torch.stack(
    [X.reshape(-1), Y.reshape(-1)], dim=1
).requires_grad_(True)

# Create model
model = AeroTwinPINN()

# Predict velocity and pressure
predictions = model(coordinates)

u_velocity = predictions[:, 0:1]
v_velocity = predictions[:, 1:2]
pressure = predictions[:, 2:3]

# Calculate first derivatives
def get_gradient(output, inputs):
    return torch.autograd.grad(
        output,
        inputs,
        grad_outputs=torch.ones_like(output),
        create_graph=True,
        retain_graph=True
    )[0]


grad_u = get_gradient(u_velocity, coordinates)
grad_v = get_gradient(v_velocity, coordinates)
grad_p = get_gradient(pressure, coordinates)

du_dx = grad_u[:, 0:1]
du_dy = grad_u[:, 1:2]

dv_dx = grad_v[:, 0:1]
dv_dy = grad_v[:, 1:2]

dp_dx = grad_p[:, 0:1]
dp_dy = grad_p[:, 1:2]

# Calculate second derivatives
grad_du_dx = get_gradient(du_dx, coordinates)
grad_du_dy = get_gradient(du_dy, coordinates)

grad_dv_dx = get_gradient(dv_dx, coordinates)
grad_dv_dy = get_gradient(dv_dy, coordinates)

d2u_dx2 = grad_du_dx[:, 0:1]
d2u_dy2 = grad_du_dy[:, 1:2]

d2v_dx2 = grad_dv_dx[:, 0:1]
d2v_dy2 = grad_dv_dy[:, 1:2]

# Continuity residual
continuity = du_dx + dv_dy

# Momentum residuals
momentum_x = (
    u_velocity * du_dx
    + v_velocity * du_dy
    + (1 / rho) * dp_dx
    - nu * (d2u_dx2 + d2u_dy2)
)

momentum_y = (
    u_velocity * dv_dx
    + v_velocity * dv_dy
    + (1 / rho) * dp_dy
    - nu * (d2v_dx2 + d2v_dy2)
)

# Physics loss
continuity_loss = torch.mean(continuity ** 2)
momentum_x_loss = torch.mean(momentum_x ** 2)
momentum_y_loss = torch.mean(momentum_y ** 2)

total_physics_loss = (
    continuity_loss
    + momentum_x_loss
    + momentum_y_loss
)

print("AEROTWIN - PINN PHYSICS LOSS")
print("----------------------------")

print("Continuity Loss:", continuity_loss.item())
print("X Momentum Loss:", momentum_x_loss.item())
print("Y Momentum Loss:", momentum_y_loss.item())
print("Total Physics Loss:", total_physics_loss.item())

print("\nPhysics Loss Calculation Completed!")

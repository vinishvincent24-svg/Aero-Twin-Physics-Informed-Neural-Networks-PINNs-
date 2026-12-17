
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 7
# Navier-Stokes Momentum Analysis

# Air properties
rho = 1.225
nu = 1.5e-5

# Coordinate grid
x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)
X, Y = np.meshgrid(x, y)

# Analytical test velocity field
a = 1.0
U = a * X
V = -a * Y

# Analytical pressure field
P = 100000 - 0.5 * rho * a**2 * (X**2 + Y**2)

# First derivatives
du_dx = np.gradient(U, x, axis=1)
du_dy = np.gradient(U, y, axis=0)

dv_dx = np.gradient(V, x, axis=1)
dv_dy = np.gradient(V, y, axis=0)

dp_dx = np.gradient(P, x, axis=1)
dp_dy = np.gradient(P, y, axis=0)

# Second derivatives
d2u_dx2 = np.gradient(du_dx, x, axis=1)
d2u_dy2 = np.gradient(du_dy, y, axis=0)

d2v_dx2 = np.gradient(dv_dx, x, axis=1)
d2v_dy2 = np.gradient(dv_dy, y, axis=0)

# X-direction momentum terms
conv_x = U * du_dx + V * du_dy
pressure_x = -(1 / rho) * dp_dx
viscous_x = nu * (d2u_dx2 + d2u_dy2)

residual_x = conv_x - pressure_x - viscous_x

# Y-direction momentum terms
conv_y = U * dv_dx + V * dv_dy
pressure_y = -(1 / rho) * dp_dy
viscous_y = nu * (d2v_dx2 + d2v_dy2)

residual_y = conv_y - pressure_y - viscous_y

# Display results
print("AEROTWIN - DAY 7")
print("-----------------------------")
print("Mean X Momentum Residual:",
      np.mean(np.abs(residual_x)))

print("Mean Y Momentum Residual:",
      np.mean(np.abs(residual_y)))

print("Mean Pressure:", np.mean(P))
print("Air Density:", rho)
print("Kinematic Viscosity:", nu)

# Plot velocity field
plt.figure(figsize=(9, 6))
plt.quiver(X, Y, U, V)

plt.title("AeroTwin - Day 7 Momentum Analysis")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.grid(True)
plt.axis("equal")

plt.savefig("graphs/day7_momentum_analysis.png", dpi=300)
plt.show()
# Pressure Distribution Visualization

plt.figure(figsize=(9, 6))

contour = plt.contourf(X, Y, P, levels=20, cmap="viridis")

plt.colorbar(contour, label="Pressure (Pa)")

plt.title("AeroTwin - Pressure Distribution")
plt.xlabel("X Position")
plt.ylabel("Y Position")

plt.grid(True)

plt.savefig("graphs/day7_pressure_distribution.png", dpi=300)

plt.show()

print("Pressure Distribution Graph Saved!")
print("\nDay 7 Momentum Analysis Completed!")

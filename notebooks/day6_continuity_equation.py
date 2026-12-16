
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 6
# Continuity Equation Analysis

# Create coordinate grid
x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Define velocity field
U = 2 * X
V = 2 * Y

# Calculate velocity derivatives
du_dx = np.gradient(U, x, axis=1)
dv_dy = np.gradient(V, y, axis=0)

# Continuity equation residual
continuity = du_dx + dv_dy

print("AEROTWIN - CONTINUITY ANALYSIS")
print("--------------------------------")

print("Mean Continuity Residual:",
      np.mean(np.abs(continuity)))

print("Maximum Continuity Residual:",
      np.max(np.abs(continuity)))

# Plot velocity field
plt.figure(figsize=(9, 6))

plt.quiver(X, Y, U, V)

plt.title("AeroTwin - 2D Velocity Field")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.grid(True)
plt.axis("equal")

plt.savefig("graphs/day6_continuity.png", dpi=300)
plt.show()

print("\nDay 6 Continuity Analysis Completed!")

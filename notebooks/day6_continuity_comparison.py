import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 6
# Valid vs Invalid Continuity Comparison

x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Valid velocity field
U1 = 2 * X
V1 = -2 * Y

# Invalid velocity field
U2 = 2 * X
V2 = 2 * Y

# Calculate continuity residuals
valid_residual = (
    np.gradient(U1, x, axis=1)
    + np.gradient(V1, y, axis=0)
)

invalid_residual = (
    np.gradient(U2, x, axis=1)
    + np.gradient(V2, y, axis=0)
)

print("AEROTWIN - CONTINUITY COMPARISON")
print("--------------------------------")

print("Valid Field Mean Residual:",
      np.mean(np.abs(valid_residual)))

print("Invalid Field Mean Residual:",
      np.mean(np.abs(invalid_residual)))

# Plot comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].quiver(X, Y, U1, V1)
axes[0].set_title("Valid Velocity Field")
axes[0].set_xlabel("X Position")
axes[0].set_ylabel("Y Position")
axes[0].grid(True)

axes[1].quiver(X, Y, U2, V2)
axes[1].set_title("Invalid Velocity Field")
axes[1].set_xlabel("X Position")
axes[1].set_ylabel("Y Position")
axes[1].grid(True)

plt.suptitle("AeroTwin - Continuity Comparison")
plt.tight_layout()

plt.savefig("graphs/day6_continuity_comparison.png", dpi=300)
plt.show()

print("\nDay 6 Comparison Completed Successfully!")
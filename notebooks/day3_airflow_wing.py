
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 3
# Airflow Around Aircraft Wing

# 1. Create coordinate points
x = np.linspace(-0.2, 1.2, 40)
y = np.linspace(-0.3, 0.3, 25)

# 2. Create 2D grid
X, Y = np.meshgrid(x, y)

# 3. Define airflow velocity
U = np.ones_like(X) * 5
V = np.zeros_like(Y)

# 4. Create aircraft wing coordinates
x_wing = np.linspace(0, 1, 100)

thickness = 0.12

y_wing = 5 * thickness * (
    0.2969 * np.sqrt(x_wing)
    - 0.1260 * x_wing
    - 0.3516 * x_wing**2
    + 0.2843 * x_wing**3
    - 0.1015 * x_wing**4
)

# 5. Plot airflow
plt.figure(figsize=(12, 5))

plt.quiver(X, Y, U, V, color="blue")

# 6. Plot wing shape
plt.plot(
    x_wing, y_wing,
    color="red",
    linewidth=2,
    label="Upper Wing"
)

plt.plot(
    x_wing, -y_wing,
    color="red",
    linewidth=2,
    label="Lower Wing"
)

# 7. Graph details
plt.title("AeroTwin - Airflow Around Aircraft Wing")
plt.xlabel("X Position")
plt.ylabel("Y Position")

plt.axis("equal")
plt.grid(True)
plt.legend()

# 8. Save graph
plt.savefig(
    "graphs/day3_airflow_wing.png",
    dpi=300
)

plt.show()

print("Day 3 Airflow Visualization Completed!")

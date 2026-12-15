
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 2
# Airflow Velocity Analysis

experiments = [
    {"U": 3, "V": 2, "name": "Experiment 1"},
    {"U": 6, "V": 4, "name": "Experiment 2"}
]

print("AEROTWIN - DAY 2 VELOCITY ANALYSIS")
print("----------------------------------")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

x = np.linspace(0, 5, 8)
y = np.linspace(0, 3, 6)
X, Y = np.meshgrid(x, y)

for i, exp in enumerate(experiments):

    U = np.ones_like(X) * exp["U"]
    V = np.ones_like(Y) * exp["V"]

    speed = np.sqrt(U**2 + V**2)

    print("\n", exp["name"])
    print("Horizontal Velocity:", exp["U"])
    print("Vertical Velocity:", exp["V"])
    print("Airflow Speed:", round(speed[0, 0], 3))

    axes[i].quiver(X, Y, U, V)
    axes[i].set_title(exp["name"])
    axes[i].set_xlabel("X Position")
    axes[i].set_ylabel("Y Position")
    axes[i].grid(True)

plt.suptitle("AeroTwin - Velocity Comparison")
plt.tight_layout()

plt.savefig("graphs/day2_velocity_analysis.png", dpi=300)
plt.show()

print("\nDay 2 Analysis Completed Successfully!")

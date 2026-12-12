
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 1
# Basic Airflow Visualization

# 1. Create coordinate points
x = np.linspace(0, 10, 20)
y = np.linspace(0, 5, 15)

# 2. Create 2D grid
X, Y = np.meshgrid(x, y)

# 3. Define airflow velocity
U = np.ones_like(X) * 6
V = np.ones_like(Y) * 4
speed = np.sqrt(U**2 + V**2)
print("Airflow Speed:", speed[0, 0])

# 4. Create airflow visualization
plt.figure(figsize=(10, 5))

plt.quiver(X, Y, U, V)

plt.title("AeroTwin - Basic Airflow Visualization")
plt.xlabel("X Position")
plt.ylabel("Y Position")

plt.grid(True)

# 5. Save graph
plt.savefig("graphs/day1_airflow.png", dpi=300)

# 6. Display graph
plt.show()

print("AeroTwin Day 1 completed successfully!")

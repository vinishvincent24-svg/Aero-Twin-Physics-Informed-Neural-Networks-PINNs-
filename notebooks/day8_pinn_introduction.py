
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 8
# PINN Input Data Preparation

# Create coordinate points
x = np.linspace(-2, 2, 30)
y = np.linspace(-2, 2, 30)

X, Y = np.meshgrid(x, y)

# Flatten coordinates
X_input = X.flatten()
Y_input = Y.flatten()

# Prepare neural network inputs
inputs = np.column_stack((X_input, Y_input))

print("AEROTWIN - DAY 8")
print("----------------------------")

print("Input Shape:", inputs.shape)
print("Total Training Points:", len(inputs))
print("Input Features: X and Y")

print("\nFirst 5 Input Points:")
print(inputs[:5])

# Visualize input points
plt.figure(figsize=(7, 5))

plt.scatter(X_input, Y_input, s=10)

plt.title("AeroTwin - PINN Input Points")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.grid(True)

plt.savefig("graphs/day8_training_points.png", dpi=300)
plt.show()

print("\nDay 8 Input Preparation Completed!")

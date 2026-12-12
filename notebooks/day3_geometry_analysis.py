
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 3
# Wing Geometry Analysis

# Generate chord coordinates
x = np.linspace(0.001, 1, 200)

# Airfoil thickness parameter
thickness = 0.12

# Calculate upper surface
y = 5 * thickness * (
    0.2969 * np.sqrt(x)
    - 0.1260 * x
    - 0.3516 * x**2
    + 0.2843 * x**3
    - 0.1015 * x**4
)

# Calculate lower surface
y_lower = -y

# Calculate total thickness
total_thickness = y - y_lower

# Find maximum thickness
max_thickness = np.max(total_thickness)
max_index = np.argmax(total_thickness)

# Find thickness position
max_position = x[max_index]

# Calculate thickness ratio
thickness_ratio = max_thickness * 100

# Display results
print("AEROTWIN - WING GEOMETRY ANALYSIS")
print("--------------------------------")
print("Chord Length:", 1.0)
print("Maximum Thickness:", round(max_thickness, 4))
print("Maximum Thickness Position:", round(max_position, 4))
print("Thickness Ratio:", round(thickness_ratio, 2), "%")

# Plot geometry
plt.figure(figsize=(10, 5))

plt.plot(x, y, label="Upper Surface")
plt.plot(x, y_lower, label="Lower Surface")

plt.scatter(
    max_position,
    y[max_index],
    color="green",
    label="Maximum Thickness"
)

plt.scatter(
    max_position,
    y_lower[max_index],
    color="green"
)

plt.title("AeroTwin - Wing Geometry Analysis")
plt.xlabel("Chord Length")
plt.ylabel("Wing Thickness")

plt.axis("equal")
plt.grid(True)
plt.legend()

plt.savefig("graphs/day3_geometry_analysis.png", dpi=300)
plt.show()

print("Geometry Analysis Completed!")

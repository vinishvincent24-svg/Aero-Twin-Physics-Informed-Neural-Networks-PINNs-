
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 3
# Basic Aircraft Wing Geometry

# 1. Generate x coordinates
x = np.linspace(0, 1, 100)

# 2. Define wing thickness
thickness = 0.12

# 3. Calculate upper wing surface
y = 5 * thickness * (
    0.2969 * np.sqrt(x)
    - 0.1260 * x
    - 0.3516 * x**2
    + 0.2843 * x**3
    - 0.1015 * x**4
)

# 4. Calculate lower wing surface
y_lower = -y
# 5. Calculate total wing thickness
total_thickness = y - y_lower

# 6. Find maximum thickness
max_thickness = np.max(total_thickness)

# 7. Find position of maximum thickness
max_index = np.argmax(total_thickness)

max_position = x[max_index]

print("Maximum Wing Thickness:", max_thickness)
print("Maximum Thickness Position:", max_position)

# 5. Plot wing geometry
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

# 6. Add graph details
plt.title("AeroTwin - Aircraft Wing Geometry")
plt.xlabel("Chord Length")
plt.ylabel("Wing Thickness")

plt.legend()
plt.grid(True)
plt.axis("equal")

# 7. Save graph
plt.savefig("graphs/day3_wing_geometry.png", dpi=300)

# 8. Display graph
plt.show()

print("Wing Geometry Created Successfully!")

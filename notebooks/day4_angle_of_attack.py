
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 4
# Angle of Attack Analysis

# Freestream velocity
V = 10

# Angles of attack
angles = [0, 5, 10, 15]

print("AEROTWIN - ANGLE OF ATTACK ANALYSIS")
print("-----------------------------------")

for angle in angles:

    alpha = np.radians(angle)

    U = V * np.cos(alpha)
    W = V * np.sin(alpha)

    print("\nAngle of Attack:", angle, "degrees")
    print("Horizontal Velocity:", round(U, 3))
    print("Vertical Velocity:", round(W, 3))

# Plot velocity components
plt.figure(figsize=(9, 5))

angle_values = np.array(angles)
radians = np.radians(angle_values)

U_values = V * np.cos(radians)
W_values = V * np.sin(radians)

plt.plot(angle_values, U_values, marker="o",
         label="Horizontal Velocity")

plt.plot(angle_values, W_values, marker="s",
         label="Vertical Velocity")

plt.title("AeroTwin - Velocity vs Angle of Attack")
plt.xlabel("Angle of Attack (Degrees)")
plt.ylabel("Velocity")
plt.grid(True)
plt.legend()

plt.savefig("graphs/day4_angle_of_attack.png", dpi=300)
plt.show()

print("\nDay 4 Completed Successfully!")

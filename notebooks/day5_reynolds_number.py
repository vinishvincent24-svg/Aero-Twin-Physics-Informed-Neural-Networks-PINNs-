
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 5
# Reynolds Number Analysis

# Air properties
air_density = 1.225
dynamic_viscosity = 1.81e-5

# Wing parameters
chord_length = 1.0
velocity = 10

# Reynolds Number calculation
reynolds_number = (
    air_density * velocity * chord_length
) / dynamic_viscosity

print("AEROTWIN - REYNOLDS NUMBER ANALYSIS")
print("-----------------------------------")

print("Air Density:", air_density, "kg/m3")
print("Air Velocity:", velocity, "m/s")
print("Chord Length:", chord_length, "m")
print("Dynamic Viscosity:", dynamic_viscosity, "Pa.s")

print("\nReynolds Number:", round(reynolds_number, 2))

# Reynolds Number for different velocities
velocities = np.array([5, 10, 15, 20, 25])

re_values = (
    air_density * velocities * chord_length
) / dynamic_viscosity

# Plot graph
plt.figure(figsize=(9, 5))

plt.plot(
    velocities,
    re_values,
    marker="o",
    label="Reynolds Number"
)

plt.title("AeroTwin - Reynolds Number vs Air Velocity")
plt.xlabel("Air Velocity (m/s)")
plt.ylabel("Reynolds Number")
plt.grid(True)
plt.legend()

plt.savefig("graphs/day5_reynolds_number.png", dpi=300)
plt.show()

print("\nDay 5 Analysis Completed Successfully!")

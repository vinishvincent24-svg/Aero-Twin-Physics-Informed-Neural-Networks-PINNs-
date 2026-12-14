
import pandas as pd
import matplotlib.pyplot as plt

# AeroTwin - Day 4
# Velocity Comparison

df = pd.read_csv("dataset/day4_results.csv")

plt.figure(figsize=(9, 5))

plt.plot(
    df["Angle (Degrees)"],
    df["Horizontal Velocity"],
    marker="o",
    label="Horizontal Velocity"
)

plt.plot(
    df["Angle (Degrees)"],
    df["Vertical Velocity"],
    marker="s",
    label="Vertical Velocity"
)

plt.plot(
    df["Angle (Degrees)"],
    df["Total Velocity"],
    marker="^",
    label="Total Velocity"
)

plt.title("AeroTwin - Velocity Component Comparison")
plt.xlabel("Angle of Attack (Degrees)")
plt.ylabel("Velocity")
plt.grid(True)
plt.legend()

plt.savefig("graphs/day4_velocity_comparison.png", dpi=300)
plt.show()

print("Velocity Comparison Graph Created Successfully!")

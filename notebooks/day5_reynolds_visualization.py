
import pandas as pd
import matplotlib.pyplot as plt

# AeroTwin - Day 5
# Reynolds Number Data Visualization

df = pd.read_csv("dataset/day5_reynolds_results.csv")

plt.figure(figsize=(9, 5))

plt.bar(
    df["Air Velocity (m/s)"],
    df["Reynolds Number"],
    width=2.5
)

plt.title("AeroTwin - Reynolds Number Comparison")
plt.xlabel("Air Velocity (m/s)")
plt.ylabel("Reynolds Number")

plt.grid(axis="y")
plt.tight_layout()

plt.savefig("graphs/day5_reynolds_comparison.png", dpi=300)
plt.show()

print("Day 5 Visualization Completed Successfully!")

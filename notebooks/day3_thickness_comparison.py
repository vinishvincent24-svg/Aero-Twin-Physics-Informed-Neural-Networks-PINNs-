
import numpy as np
import matplotlib.pyplot as plt

# AeroTwin - Day 3
# Airfoil Thickness Comparison

# 1. Create chord coordinates
x = np.linspace(0.001, 1, 200)

# 2. Test different thickness values
thickness_values = [0.08, 0.12, 0.16]

plt.figure(figsize=(10, 5))

# 3. Calculate and plot each airfoil
for thickness in thickness_values:

    y = 5 * thickness * (
        0.2969 * np.sqrt(x)
        - 0.1260 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )

    plt.plot(x, y, label=f"Upper - {thickness}")
    plt.plot(x, -y, label=f"Lower - {thickness}")

    print(
        f"Thickness parameter: {thickness}, "
        f"Maximum thickness: {2 * np.max(y):.4f}"
    )

# 4. Graph details
plt.title("AeroTwin - Airfoil Thickness Comparison")
plt.xlabel("Chord Length")
plt.ylabel("Vertical Thickness")

plt.legend()
plt.grid(True)
plt.axis("equal")

# 5. Save and display
plt.savefig("graphs/day3_thickness_comparison.png", dpi=300)
plt.show()

print("Thickness Comparison Completed!")

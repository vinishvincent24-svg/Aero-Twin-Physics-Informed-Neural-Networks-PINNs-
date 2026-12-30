
import numpy as np
import matplotlib.pyplot as plt

# Create 3D figure
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection="3d")

# Wing coordinates
x = np.linspace(-2, 2, 80)
y = np.linspace(-0.6, 0.6, 40)
X, Y = np.meshgrid(x, y)

# Wing surface
Z = 0.15 * (1 - (Y / 0.6) ** 2) * np.exp(-0.1 * X ** 2)

# Pressure distribution (illustrative)
pressure = 100000 - 5000 * np.exp(-X ** 2 - 3 * Y ** 2)

# Draw wing with pressure colours
surface = ax.plot_surface(
    X, Y, Z,
    facecolors=plt.cm.coolwarm(
        (pressure - pressure.min()) /
        (pressure.max() - pressure.min())
    ),
    edgecolor="none",
    alpha=0.95
)

# Add airflow direction arrows
for yy in np.linspace(-0.8, 0.8, 7):
    for zz in [-0.35, 0.35]:
        ax.quiver(
            -2.5, yy, zz,
            1.0, 0, 0,
            color="blue",
            arrow_length_ratio=0.2
        )

# Labels
ax.set_title("Day 19 - 3D Wing Pressure and Airflow Analysis")
ax.set_xlabel("Wing Length (X)")
ax.set_ylabel("Wing Width (Y)")
ax.set_zlabel("Height (Z)")

ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-1, 1)
ax.set_zlim(-0.8, 0.8)

# Colour bar
mappable = plt.cm.ScalarMappable(
    cmap="coolwarm",
    norm=plt.Normalize(pressure.min(), pressure.max())
)
mappable.set_array([])
fig.colorbar(mappable, ax=ax, shrink=0.6, label="Illustrative Pressure (Pa)")

ax.view_init(elev=25, azim=40)

plt.tight_layout()
plt.savefig("graphs/day19_3d_pressure_airflow.png", dpi=200)
# Save different viewing angles
for angle in [0, 45, 90, 135]:
    ax.view_init(elev=25, azim=angle)
    plt.savefig(
        f"graphs/day19_wing_view_{angle}.png",
        dpi=200
    )

plt.show()

print("Day 19 visualization saved successfully!")

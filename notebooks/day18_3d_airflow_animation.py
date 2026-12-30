
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D

# Create figure
fig = plt.figure(figsize=(11, 7))
ax = fig.add_subplot(111, projection="3d")

# Wing dimensions
x = np.linspace(-2, 2, 60)
y = np.linspace(-0.5, 0.5, 30)
X, Y = np.meshgrid(x, y)

# Simple 3D wing surface
Z = 0.12 * (1 - (Y / 0.5) ** 2) * np.exp(-0.15 * X**2)

# Airflow starting positions
rng = np.random.default_rng(42)
particles = rng.uniform(-2.5, 2.5, 100)
heights = rng.uniform(-0.8, 0.8, 100)
depths = rng.uniform(-0.8, 0.8, 100)

def update(frame):
    ax.clear()

    # Draw wing
    ax.plot_surface(
        X, Y, Z,
        cmap="viridis",
        edgecolor="none",
        alpha=0.9
    )

    # Move airflow particles around wing
    current_x = ((particles + frame * 0.08 + 2.5) % 5) - 2.5

   
    
    # Curved airflow lines
    for i in range(12):
        flow_x = np.linspace(-2.5, 2.5, 100)

        flow_y = 0.65 * np.sin(
            flow_x * 0.8 + frame * 0.08 + i * 0.5
        )

        flow_z = 0.25 * np.cos(
            flow_x * 0.8 + frame * 0.08 + i * 0.5
        ) + (i - 6) * 0.08

        ax.plot(
            flow_x, flow_y, flow_z,
            color="deepskyblue",
            linewidth=1.2
        )


    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-1, 1)
    ax.set_zlim(-1, 1)

    ax.set_xlabel("Wing Length (X)")
    ax.set_ylabel("Wing Width (Y)")
    ax.set_zlabel("Height (Z)")
    ax.set_title("Day 18 - 3D Animated Airflow Around Wing")

    ax.view_init(elev=25, azim=frame * 0.5)

animation = FuncAnimation(
    fig, update, frames=200,
    interval=50, blit=False
)


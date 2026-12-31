
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path

# Project root folder
BASE_DIR = Path(__file__).resolve().parent.parent
GRAPH_DIR = BASE_DIR / "graphs"

graph_files = [
    ("Day 1 - Airflow", "day1_airflow.png"),
    ("Day 3 - Wing Geometry", "day3_wing_geometry.png"),
    ("Day 4 - Angle of Attack", "day4_angle_of_attack.png"),
    ("Day 5 - Reynolds Number", "day5_reynolds_number.png"),
    ("Day 6 - Continuity", "day6_continuity.png"),
    ("Day 7 - Momentum Analysis", "day7_momentum_analysis.png"),
    ("Day 8 - PINN Training Loss", "day8_pinn_training_loss.png"),
    ("Day 9 - Validation", "day9_velocity_validation.png"),
    ("Day 10 - Model Comparison", "day10_model_comparison.png"),
    ("Day 11 - Physics Training", "day11_training_loss.png"),
    ("Day 12 - Evaluation", "day12_actual_vs_predicted.png"),
    ("Day 13 - Model Comparison", "day13_model_comparison.png"),
    ("Day 14 - Performance", "day14_average_mae.png"),
    ("Day 15 - Final Model", "day15_final_model_selection.png"),
    ("Day 16 - Final Airflow", "day16_final_airflow.png"),
    ("Day 16 - Pressure", "day16_final_pressure.png"),
    ("Day 17 - Wing Airflow", "day17_wing_airflow.png")
]

fig, axes = plt.subplots(6, 3, figsize=(18, 25))
axes = axes.flatten()

for ax, (title, filename) in zip(axes, graph_files):
    path = GRAPH_DIR / filename

    if path.exists():
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
    else:
        ax.text(0.5, 0.5, "Graph not found",
                ha="center", va="center")
        ax.set_title(title)

    ax.axis("off")

for ax in axes[len(graph_files):]:
    ax.axis("off")

plt.suptitle(
    "AeroTwin PINN - Mid Review Project Progress",
    fontsize=20
)
plt.tight_layout()
plt.savefig(
    GRAPH_DIR / "mid_review_dashboard.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

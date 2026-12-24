import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error


# Load dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X = data[["X", "Y"]].values
Y = data[["U", "V"]].values

pressure = data["Pressure"].values - 100000
Y = np.column_stack((Y, pressure))

# Same test split for all models
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)


# Model architecture
class PINN(nn.Module):
    def __init__(self, hidden_size, hidden_layers):
        super().__init__()

        layers = [nn.Linear(2, hidden_size), nn.Tanh()]

        for _ in range(hidden_layers - 1):
            layers.extend([
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh()
            ])

        layers.append(nn.Linear(hidden_size, 3))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


# Model configurations
models = {
    "Day 9": (32, 3, "day8_aerotwin_pinn.pth"),
    "Day 10": (64, 4, "day10_improved_pinn.pth"),
    "Day 11": (64, 4, "day11_physics_informed_pinn.pth")
}

results = []

X_tensor = torch.tensor(X_test, dtype=torch.float32)

Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32)


# Evaluate each model
for name, (hidden_size, hidden_layers, model_path) in models.items():

    model = PINN(hidden_size, hidden_layers)

    model.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True)
    )

    model.eval()

    with torch.no_grad():
        predictions = model(X_tensor).numpy()

    mae = mean_absolute_error(
        Y_test,
        predictions,
        multioutput="raw_values"
    )

    results.append({
        "Model": name,
        "U_MAE": mae[0],
        "V_MAE": mae[1],
        "Pressure_MAE": mae[2]
    })

    print(f"\n{name} Results")
    print(f"U Velocity MAE: {mae[0]:.6f}")
    print(f"V Velocity MAE: {mae[1]:.6f}")
    print(f"Pressure MAE: {mae[2]:.6f}")


# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    "dataset/day13_model_comparison.csv",
    index=False
)


# Create comparison graph
results_df.set_index("Model").plot(
    kind="bar",
    figsize=(9, 5)
)

plt.title("PINN Model Performance Comparison")
plt.ylabel("Mean Absolute Error")
plt.xlabel("Model")
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig("graphs/day13_model_comparison.png", dpi=300)
plt.show()

print("\nDay 13 Model Comparison Completed!")
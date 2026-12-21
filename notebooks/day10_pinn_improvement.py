
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# AeroTwin - Day 10
# Improved PINN Training

# Load reference dataset
data = pd.read_csv("dataset/day8_reference_data.csv")

X = data[["X", "Y"]].values.astype(np.float32)

Y = data[["U", "V"]].copy()
Y["Pressure"] = data["Pressure"] - 100000
Y = Y[["U", "V", "Pressure"]].values.astype(np.float32)

# Convert to tensors
X_tensor = torch.tensor(X)
Y_tensor = torch.tensor(Y)

# Improved neural network
class ImprovedAeroTwinPINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        return self.network(x)


# Initialize model
torch.manual_seed(42)
model = ImprovedAeroTwinPINN()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

criterion = nn.MSELoss()

loss_history = []

# Training
epochs = 2000

for epoch in range(epochs):

    optimizer.zero_grad()

    predictions = model(X_tensor)

    loss = criterion(predictions, Y_tensor)

    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

    if (epoch + 1) % 200 == 0:
        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Loss: {loss.item():.8f}"
        )

# Save improved model
torch.save(
    model.state_dict(),
    "day10_improved_pinn.pth"
)

# Save training loss graph
plt.figure(figsize=(8, 5))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Day 10 - Improved PINN Training Loss")
plt.grid(True)
plt.savefig(
    "graphs/day10_improved_training_loss.png",
    dpi=300
)
plt.show()

print("\nImproved PINN Training Completed!")

from sklearn.model_selection import train_test_split

# Split dataset using the same random state as Day 9
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, random_state=42
)

X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

# Evaluate improved model
model.eval()

with torch.no_grad():
    improved_predictions = model(X_test_tensor).numpy()

# Calculate MAE
improved_mae = np.mean(
    np.abs(Y_test - improved_predictions), axis=0
)

print("\nDay 10 - Improved Model Validation")
print("---------------------------------")
print("U Velocity MAE:", improved_mae[0])
print("V Velocity MAE:", improved_mae[1])
print("Pressure MAE:", improved_mae[2])

# Day 9 baseline MAE values
day9_mae = [0.002630717, 0.002341888, 0.004354255]

# Day 10 improved model MAE
day10_mae = improved_mae

# Comparison graph
labels = ["U Velocity", "V Velocity", "Pressure"]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width/2,
    day9_mae,
    width,
    label="Day 9 Model"
)

plt.bar(
    x + width/2,
    day10_mae,
    width,
    label="Day 10 Model"
)

plt.xticks(x, labels)
plt.ylabel("Mean Absolute Error")
plt.title("AeroTwin - PINN Model Performance Comparison")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

plt.savefig(
    "graphs/day10_model_comparison.png",
    dpi=300
)

plt.show()

print("Model Comparison Graph Saved Successfully!")

# Save model comparison results

comparison = pd.DataFrame({
    "Parameter": ["U Velocity", "V Velocity", "Pressure"],
    "Day9_MAE": day9_mae,
    "Day10_MAE": day10_mae
})

comparison.to_csv(
    "dataset/day10_model_comparison.csv",
    index=False
)

print("\nModel Comparison Results:")
print(comparison)

print("\nComparison CSV Saved Successfully!")

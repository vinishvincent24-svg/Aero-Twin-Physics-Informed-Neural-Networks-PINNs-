
import torch
import torch.nn as nn

# AeroTwin - Day 8
# Basic PINN Neural Network

class AeroTwinPINN(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(2, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 32),
            nn.Tanh(),

            nn.Linear(32, 3)
        )

    def forward(self, inputs):
        return self.network(inputs)


# Create model
model = AeroTwinPINN()

# Sample input coordinates
inputs = torch.tensor(
    [[0.0, 0.0],
     [0.5, 0.5],
     [1.0, 1.0]],
    dtype=torch.float32
)

# Predict outputs
predictions = model(inputs)

print("AEROTWIN - PINN MODEL")
print("----------------------------")

print("Input Shape:", inputs.shape)
print("Output Shape:", predictions.shape)

print("\nPredicted Values:")
print(predictions)

print("\nModel Architecture:")
print(model)

print("\nDay 8 Neural Network Created Successfully!")

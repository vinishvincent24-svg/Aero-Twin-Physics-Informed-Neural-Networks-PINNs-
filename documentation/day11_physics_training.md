# Day 11 - Physics-Informed Neural Network Training

## Objective
To improve the AeroTwin PINN model by combining data loss and physics loss.

## Model Architecture
- Input: X and Y coordinates
- Hidden layers: 4
- Neurons per layer: 64
- Activation: Tanh
- Output: U velocity, V velocity, Pressure

## Physics Equations

Continuity equation:

du/dx + dv/dy = 0

X-Momentum equation:

u(du/dx) + v(du/dy) + (1/rho)(dp/dx)
- nu(d2u/dx2 + d2u/dy2) = 0

Y-Momentum equation:

u(dv/dx) + v(dv/dy) + (1/rho)(dp/dy)
- nu(d2v/dx2 + d2v/dy2) = 0

## Training Configuration
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 1000
- Total loss = Data loss + Physics loss

## Output Files
- day11_physics_informed_pinn.pth
- dataset/day11_pinn_predictions.csv
- graphs/day11_training_loss.png

## Learning
Learned how to calculate physics residuals using PyTorch
Autograd and combine physics loss with data loss during training.

## Note
This experiment uses a synthetic analytical airflow dataset.
It is not yet validated against real CFD or experimental data.
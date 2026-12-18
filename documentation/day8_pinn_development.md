# AeroTwin – Day 8: Physics-Informed Neural Network Development

## 1. Objective

To develop a preliminary Physics-Informed Neural Network (PINN) using PyTorch for a simplified 2D incompressible airflow model.

## 2. Input Data Preparation

- Generated 900 coordinate points.
- Input features: X and Y positions.
- Created a synthetic analytical reference dataset.
- Saved the dataset in CSV format.

## 3. Neural Network Architecture

- Input layer: 2 neurons (X, Y).
- Hidden layers: 3 layers with 32 neurons each.
- Activation function: Tanh.
- Output layer: 3 neurons (U, V, Pressure).

## 4. Physics-Based Loss

The model uses:
- Continuity equation residual.
- X-direction momentum residual.
- Y-direction momentum residual.

## 5. Model Training

- Framework: PyTorch.
- Optimizer: Adam.
- Learning rate: 0.001.
- Training epochs: 2000.
- Combined data loss and physics loss.

## 6. Model Evaluation

The trained model was evaluated against the synthetic reference dataset using Mean Absolute Error (MAE) for:
- Horizontal velocity.
- Vertical velocity.
- Pressure.

## 7. Generated Outputs

- PINN training loss graph.
- Velocity prediction graph.
- Trained model weights.
- Prediction results CSV.

## 8. Conclusion

A preliminary PINN architecture was implemented and trained using synthetic analytical airflow data. The experiment demonstrates how neural networks can combine reference data with governing fluid-flow equations.

Note: This is an initial educational PINN prototype. It has not yet been validated against experimental measurements or CFD results for an aircraft wing.
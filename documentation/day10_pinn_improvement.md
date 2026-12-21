# AeroTwin – Day 10: PINN Model Improvement

## 1. Objective
To experiment with an improved neural network architecture and compare its prediction performance with the Day 9 baseline model.

## 2. Improved Architecture
- Input layer: 2 neurons (X, Y)
- Hidden layers: 4
- Neurons per hidden layer: 64
- Activation function: Tanh
- Output layer: 3 neurons (U, V, Pressure)

## 3. Training Configuration
- Optimizer: Adam
- Learning rate: 0.001
- Epochs: 2000
- Loss function: Mean Squared Error (MSE)
- Dataset: Day 8 synthetic reference dataset

## 4. Evaluation
The improved model was evaluated using the same 20% testing split used in Day 9.

Mean Absolute Error (MAE) was calculated for:
- U Velocity
- V Velocity
- Pressure (gauge)

## 5. Generated Files
- `notebooks/day10_pinn_improvement.py`
- `day10_improved_pinn.pth`
- `graphs/day10_improved_training_loss.png`
- `graphs/day10_model_comparison.png`
- `dataset/day10_model_comparison.csv`

## 6. Conclusion
A wider and deeper neural network architecture was tested against the Day 9 baseline.

The actual MAE results should be compared before deciding whether the new architecture improved prediction performance.

Note: This experiment uses data-only MSE training. Physics residual loss was not included in this improved model training. Therefore, it is an architecture comparison experiment rather than a fully physics-informed improvement.

Real CFD or experimental validation is still required for aircraft airflow prediction.
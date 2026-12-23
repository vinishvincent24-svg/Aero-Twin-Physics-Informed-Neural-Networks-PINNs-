# Day 12 - Model Performance Evaluation

## Objective
Evaluate the Day 11 Physics-Informed PINN model.

## Evaluation Results

| Parameter | MAE |
|---|---:|
| U Velocity | 0.003916 |
| V Velocity | 0.003681 |
| Pressure | 0.005985 |

## Analysis
The model generated predictions for U velocity,
V velocity and pressure.

The MAE values represent the average absolute
prediction errors on the 900 synthetic reference samples.

## Learning
- Model evaluation using MAE.
- Actual vs predicted visualization.
- Saving evaluation results using Pandas.
- Understanding prediction errors.

## Limitation
Evaluation was performed on the synthetic reference
dataset also used during Day 11 training.
Independent test-set validation is still required.
# AeroTwin – Day 9: PINN Validation

## 1. Objective
To evaluate the trained Physics-Informed Neural Network (PINN) using unseen testing data.

## 2. Dataset
- Total samples: 900
- Training samples: 720 (80%)
- Testing samples: 180 (20%)
- Input features: X and Y coordinates
- Output features: U velocity, V velocity and Pressure

## 3. Validation Method
The dataset was divided into training and testing sets using an 80:20 split.

The trained Day 8 PINN model was loaded and used to predict velocity and pressure values for the testing samples.

## 4. Evaluation Results

| Parameter | MAE |
|---|---:|
| U Velocity | 0.002631 |
| V Velocity | 0.002342 |
| Pressure (gauge) | 0.004354 |

## 5. Visualization
Actual and predicted U velocity values were compared using a scatter plot.

Graph: `graphs/day9_velocity_validation.png`

## 6. Output Dataset
Validation predictions were saved in:

`dataset/day9_validation_results.csv`

## 7. Conclusion
The trained PINN model produced predictions with low MAE values on the held-out synthetic testing samples.

This validation uses an analytical reference dataset. Further testing with real CFD or experimental airflow data is required before making claims about real aircraft airflow prediction.
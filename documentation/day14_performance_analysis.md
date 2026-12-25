# Day 14 – Model Performance Analysis

## Objective
Analyze and compare the overall performance of Day 9, Day 10, and Day 11 PINN models.

## Analysis Method
- Loaded the Day 13 model comparison results.
- Calculated the average MAE for each model.
- Compared velocity and pressure prediction errors.
- Identified the model with the lowest average MAE.

## Formula

Average MAE = (U MAE + V MAE + Pressure MAE) / 3

## Results

| Model | U MAE | V MAE | Pressure MAE |
|---|---:|---:|---:|
| Day 9 | 0.002631 | 0.002342 | 0.004354 |
| Day 10 | 0.001974 | 0.002336 | 0.007809 |
| Day 11 | 0.003873 | 0.003442 | 0.005580 |

## Generated Files
- dataset/day14_performance_analysis.csv
- graphs/day14_average_mae.png
- notebooks/day14_performance_analysis.py

## Conclusion
The average MAE provides an overall comparison of the three models. A lower average MAE indicates better prediction accuracy across the three evaluated outputs.

This analysis uses the same test dataset as Day 13.
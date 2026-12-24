# Day 13 – PINN Model Comparison

## Objective
Compare the performance of Day 9, Day 10, and Day 11 PINN models using the same test dataset.

## Evaluation Results

| Model | U Velocity MAE | V Velocity MAE | Pressure MAE |
|---|---:|---:|---:|
| Day 9 | 0.002631 | 0.002342 | 0.004354 |
| Day 10 | 0.001974 | 0.002336 | 0.007809 |
| Day 11 | 0.003873 | 0.003442 | 0.005580 |

## Observations
- Day 10 achieved the lowest U velocity MAE.
- Day 10 achieved the lowest V velocity MAE.
- Day 9 achieved the lowest pressure MAE.
- Day 11 did not achieve the lowest error in any of the three metrics.

## Conclusion
Day 10 performed best for velocity prediction, while Day 9 performed best for pressure prediction.

The results show that model performance varies depending on the predicted physical quantity.

## Files Generated
- dataset/day13_model_comparison.csv
- graphs/day13_model_comparison.png
- notebooks/day13_model_comparison.py
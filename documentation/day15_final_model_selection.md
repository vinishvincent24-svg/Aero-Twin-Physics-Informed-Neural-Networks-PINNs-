# Day 15 – Final PINN Model Selection

## Objective
Select the best-performing PINN model based on the average MAE results.

## Models Compared
- Day 9 PINN
- Day 10 PINN
- Day 11 PINN

## Performance Results

| Model | Average MAE |
|---|---:|
| Day 9 | 0.003109 |
| Day 10 | 0.004040 |
| Day 11 | 0.004298 |

## Final Model Selection
Day 9 was selected because it achieved the lowest average MAE.

## Selected Model File
- final_aerotwin_pinn.pth

## Generated Files
- dataset/day15_final_model_selection.csv
- graphs/day15_final_model_selection.png
- notebooks/day15_final_model_selection.py

## Conclusion
Day 9 achieved the lowest average error among the three evaluated models. It is selected as the current final model for the next stage of prediction visualization and testing.

This selection is based on the synthetic reference dataset and the evaluation method used in this project.
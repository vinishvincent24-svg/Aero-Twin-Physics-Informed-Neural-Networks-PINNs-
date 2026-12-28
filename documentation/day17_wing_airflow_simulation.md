# Day 17 – Wing Airflow Simulation

## Objective
Visualize the selected PINN model predictions together with an aircraft wing profile.

## Methodology
- Loaded the selected PINN model.
- Generated a 100 × 60 coordinate grid.
- Predicted U and V velocity components.
- Calculated velocity magnitude.
- Generated a NACA 0012 wing profile.
- Overlaid the wing profile and predicted airflow streamlines.

## Generated Files
- notebooks/day17_wing_airflow_simulation.py
- dataset/day17_wing_airflow_results.csv
- graphs/day17_wing_airflow.png

## Conclusion
The predicted velocity field was visualized alongside the NACA 0012 wing geometry.

Note: The wing profile is overlaid on the existing prediction field. The model has not been trained with wing geometry or wing boundary conditions. Therefore, this is a visualization experiment and not a validated wing airflow simulation.
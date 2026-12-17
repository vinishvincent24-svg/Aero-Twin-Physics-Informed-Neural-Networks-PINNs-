# AeroTwin – Day 7: Navier–Stokes Momentum Analysis

## 1. Objective

To understand the Navier–Stokes momentum equations and study the relationship between velocity, pressure and viscosity in a simplified 2D incompressible airflow model.

## 2. Mathematical Equations

### X-direction Momentum Equation

\[
u\frac{\partial u}{\partial x}
+v\frac{\partial u}{\partial y}
=
-\frac{1}{\rho}\frac{\partial p}{\partial x}
+\nu\nabla^2u
\]

### Y-direction Momentum Equation

\[
u\frac{\partial v}{\partial x}
+v\frac{\partial v}{\partial y}
=
-\frac{1}{\rho}\frac{\partial p}{\partial y}
+\nu\nabla^2v
\]

## 3. Air Properties

- Air density: 1.225 kg/m³
- Kinematic viscosity: 1.5 × 10⁻⁵ m²/s

## 4. Implementation

Python, NumPy and Matplotlib were used to:

- Define a 2D analytical velocity field.
- Calculate pressure distribution.
- Calculate velocity and pressure derivatives.
- Evaluate momentum equation residuals.
- Visualize the velocity field and pressure distribution.

## 5. Results

- Velocity field visualization generated.
- Pressure distribution graph generated.
- Analytical momentum residuals are zero for the selected test field.
- 900 coordinate points saved in the CSV dataset.

## 6. Files Created

- `notebooks/day7_momentum_analysis.py`
- `notebooks/day7_results_analysis.py`
- `graphs/day7_momentum_analysis.png`
- `graphs/day7_pressure_distribution.png`
- `dataset/day7_momentum_results.csv`
## Day 7 – Navier–Stokes Momentum Analysis

### Objective
To understand the relationship between velocity, pressure and viscosity using simplified 2D Navier–Stokes momentum equations.

### Work Completed
- Studied X-direction and Y-direction momentum equations.
- Created a 2D analytical velocity field.
- Calculated pressure distribution.
- Evaluated momentum equation residuals.
- Visualized velocity and pressure fields.
- Generated a CSV dataset containing 900 coordinate points.

### Results
- Velocity field graph generated.
- Pressure distribution graph generated.
- Analytical momentum residuals are approximately zero.

### Files Created
- `notebooks/day7_momentum_analysis.py`
- `notebooks/day7_results_analysis.py`
- `graphs/day7_momentum_analysis.png`
- `graphs/day7_pressure_distribution.png`
- `dataset/day7_momentum_results.csv`
- `documentation/day7_momentum_analysis.md`

### Conclusion
The experiment demonstrates a simplified analytical solution of the 2D incompressible Navier–Stokes momentum equations.

Note: This is not yet a trained PINN or validated aircraft-wing simulation.

## 7. Conclusion

This experiment demonstrates the relationship between velocity, pressure and viscosity using simplified Navier–Stokes momentum equations.

Note: This is an analytical test case, not a trained PINN or validated aircraft-wing CFD simulation.
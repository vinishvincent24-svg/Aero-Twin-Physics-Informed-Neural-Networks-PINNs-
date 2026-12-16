# AeroTwin – Day 6: Continuity Equation Analysis

## Objective
To understand the continuity equation and verify whether a two-dimensional velocity field satisfies mass conservation.

## 1. Continuity Equation

For two-dimensional incompressible flow:

\[
\frac{\partial u}{\partial x}+\frac{\partial v}{\partial y}=0
\]

Where:
- u = Horizontal velocity
- v = Vertical velocity
- x, y = Spatial coordinates

## 2. Valid Velocity Field

The velocity components are:

- U = 2X
- V = -2Y

The continuity residual is:

\[
2-2=0
\]

This field satisfies the incompressible continuity equation.

## 3. Invalid Velocity Field

The velocity components are:

- U = 2X
- V = 2Y

The continuity residual is:

\[
2+2=4
\]

This field does not satisfy the incompressible continuity equation.

## 4. Implementation

Python, NumPy, Pandas and Matplotlib were used to calculate velocity derivatives, compare continuity residuals, visualize velocity fields and save results as a CSV file.

## 5. Results

| Velocity Field | Mean Residual |
|---|---:|
| Valid | Approximately 0 |
| Invalid | Approximately 4 |

## 6. Conclusion

The experiment demonstrates how the continuity equation can be used to check mass conservation in a two-dimensional incompressible velocity field.

Note: These are simplified analytical test fields, not validated aircraft-wing airflow simulations or trained PINN predictions.
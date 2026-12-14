
# AeroTwin - Day 4
## Angle of Attack Analysis

### 1. Objective
To study how the angle of attack changes
the horizontal and vertical components
of incoming airflow velocity.

### 2. Methodology
A freestream velocity of 10 units was selected.
The angles considered were 0, 5, 10 and 15 degrees.

The velocity components were calculated using:

U = V * cos(alpha)

W = V * sin(alpha)

Where:
- V = Freestream velocity
- U = Horizontal velocity
- W = Vertical velocity
- alpha = Angle of attack

### 3. Results
As the angle of attack increases:
- Horizontal velocity decreases.
- Vertical velocity increases.
- Total velocity remains approximately constant.

### 4. Tools Used
- Python
- NumPy
- Pandas
- Matplotlib

### 5. Conclusion
The analysis demonstrates the mathematical
relationship between airflow direction and
velocity components at different angles.

Note: This is a simplified velocity-component
analysis, not a CFD or PINN simulation.

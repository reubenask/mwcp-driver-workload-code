# Multidomain Workload Classification Procedure code

This folder contains the classification procedure, synthetic unit tests, and Monte Carlo simulation for *Pedal and Steering Support Reduce Different Driver Workload Domains in a Driving Simulator: The Multidomain Workload Classification Procedure*.

- `a1_procedure.py` implements the classification rules.
- `A1_01_procedure_and_tests.ipynb` explains and tests the rules using synthetic inputs.
- `A1_03_simulation.ipynb` generates hypothetical workload measurements for specified sample sizes and scenarios. It uses aggregate estimates from the 51-driver study, including variability and mean changes, but contains no individual driving records.

The participant-level driving experiment data and its application notebooks are excluded because the consent terms restrict public release. Notebook outputs and execution histories are also excluded.

To run the simulation, open the notebook from this `code` directory with Python 3, NumPy, pandas, and SciPy installed. It writes aggregate results to a sibling `outputs` directory. Running `python a1_procedure.py` executes the synthetic unit tests and additionally requires `statsmodels`.

# Measurement order and quantum visibility of angular correlations beyond CHSH tests

**Habib Hamam · v1.1.0 · MIT** | [Zenodo, all versions](https://doi.org/10.5281/zenodo.25500810)

Verification software for the ordered spin-pointer model and quantum visibility of signed angular powers. Includes an executed notebook, Python script, simulated results, figures, finite spherical witnesses and independent quadrature checks. The signed-square thresholds are 3π/10 on a circle and 6/7 on the sphere. No empirical data are used.

## Running the checks

Install dependencies with python -m pip install -r requirements.txt. The reference outputs are at the repository root.

Run Spin_Visibility_AOP.ipynb from top to bottom, or run python verify.py after installing NumPy and Matplotlib. Tested with Python 3.12, NumPy 2.5.5 and Matplotlib 3.11.2. No external data are required. All trials are simulated. The random seed is 20261221. Execution times vary.

Outputs are written to spin_pointers_results in the current directory, or Outputs/Spin_Pointers under a mounted Colab MyDrive. Use a fresh folder to keep the supplied results unchanged.
* Table 1 and Figure 1 use the power family search in part 4. Table 2 uses part 3.
* Part 8 generates Table 3 values, visibility.pdf and order.pdf, and writes visibility.json. The last column in Table 3 equals 0.90 divided by the grid bound.
* sphere12.npz holds axes (288 rows), normalized weights, the polar witness and the degree-11 cutoff witness. Form the weighted sign-reversed matrix with sqrt(weights[i] weights[j]) times -E[i,j] and sum its entrywise product with the selected witness. A score above 1 excludes the quantum table in exact data. Fix the witness before observations.
* Part 9 independently integrates the two conditional rank laws and checks the odd harmonic coefficients through degree 19.

## Earlier release

The original Hamam_Spin_Pointers_v4.ipynb remains available for the [v1.0.0 calculations](https://doi.org/10.5281/zenodo.25500811). Use Spin_Visibility_AOP.ipynb for all current results.

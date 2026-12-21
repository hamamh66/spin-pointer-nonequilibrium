# Measurement order and super-quantum correlations under quantum nonequilibrium

Reproducible verification code for the article *What coincidences reveal when local statistics stay fixed: measurement order and super-quantum correlations under quantum nonequilibrium*.

Two spin-half particles in the singlet state are measured one after the other with idealized one-dimensional pointers. Each pointer follows a deterministic pilot-wave trajectory, and its outcome is fixed by the initial rank of the pointer coordinate inside its packet; quantum equilibrium means uniform ranks. For reflection-symmetric rank laws every local probability equals one half, yet the correlation curve equals 1 − 2F((1 + **a**·**b**)/2), where F is the rank law of the station measured second. A one-parameter family of such laws gives the correlation −sgn(c)|c|^s.

The notebook `Hamam_Spin_Pointers_v4.ipynb` reproduces every number in the article:

| Section | Content |
|---|---|
| 1 | Closed-form statistics for either order and any pair of rank laws |
| 2 | Runge–Kutta integration of the guidance equation with Gaussian packets against the rank rule |
| 3 | Seeded Monte Carlo experiment with standard errors (Table 2) |
| 4 | No-signalling audit; CHSH values of the power family at standard and optimal settings, coplanar grid search, random non-coplanar search, analytic lower bound (Table 1) |
| 5 | Order theorem: the coincidence curve images the rank law of the later station; reconstruction from sampled data |
| 6 | Controls: a local model with unbounded outputs, and the purity of a Gaussian pair |
| 7 | Figure 1 (`fig_power_family.pdf`) and saved results |

## Running

Python 3 with the standard library; matplotlib is needed only for the figure (`pip install -r requirements.txt`). Open the notebook in Jupyter or Google Colab and run all cells; the full run takes about one minute. On Colab with Google Drive mounted, results are saved to `MyDrive/Outputs/Spin_Pointers/`; otherwise to `spin_pointers_results/` in the working folder.

## Citation

See `CITATION.cff`. Licensed under the MIT License.

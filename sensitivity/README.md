# Sensitivity analysis and additional displays

Run commands from the extracted replication root. Install requirements.txt as described in the main README.

    python sensitivity/tables.py
    Rscript sensitivity/figure4.R sensitivity/reference sensitivity/generated

These commands build the whole-vector application table, supplementary Tables S3--S5, and Figure 4 from archived inputs. S5A uses replicate-level coefficient vectors, first-coefficient variances and full-data targets. S5B is checked against the 30 pairs of distances per model. S3 and S4 use archived CSV summaries. report.py and plots.R handle Figures 1 to 3, Figures S1 to S7, Tables 1 to 4 and Tables S1 and S2. The top-level reproduce.py script combines both workflows.

## Reconstruct the designs or refit models

1. Run python sensitivity/simulation_screen.py to recalculate and check all 60 fixed-data design comparisons (12 cases, five budgets). This step has no main-subsample refits.
2. Optional full simulation refits on Windows: python sensitivity/simulation/experiment.py. Case 6 uses gamma, r=3000; case 10 uses geometric, r=2000. The runner checks one half-cap control per case, reuses the archived half-cap results, and runs 1,000 relaxed-cap repetitions per case with three workers. Use Python 3.11.9 and the pinned packages. The new archive appears next to the script.
3. Run both applications/prepare.py commands in the main README to build and verify arrays from the public data. python sensitivity/application_screen.py reconstructs the cap diagnostics for both cohorts, using the original application pair summaries under sensitivity/reference.
4. For optional diabetes refits, copy applications/diabetes/data.npz to sensitivity/diabetes/data.npz and run python sensitivity/diabetes/run_caps.py on Windows with the pinned versions. This runner checks cohort array fingerprints independent of ZIP compression. In each model it reuses the half-cap results and the one unchanged design. The original archived scripts and run manifests are also inside the two reference result ZIPs. The SPARCS designs were unchanged in all 30 pairs.
5. tables.py reads sensitivity/reference. To tabulate new refits, replace the corresponding reference result ZIP in a separate copy of the archive. The reported Monte Carlo intervals are conditional on the studied data, not intervals over independent datasets.
6. To recreate the accuracy/design CSVs from new runs, run all 24 original cases, python report.py, then python sensitivity/rebuild_accuracy.py. The latter reads the full simulation/results/*/share_results.zip archives and writes into sensitivity/generated. The compact reference CSVs allow immediate table production without long simulations. The application L2 summaries use archived run-level coefficient vectors and timing measurements.

Individual-level health records are obtained from the data providers. The archive contains code, simulation output and aggregate application results.

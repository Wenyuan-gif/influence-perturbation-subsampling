# Perturbation subsampling guided by influence functions for the analysis of large health datasets

**Zhen Huang and Wenyuan Sun**  
Yanbian University

Replication materials for the manuscript and its supplementary results.

Clone the repository or extract the entire ZIP to a writable directory. Run all commands from the directory containing this README. No confidential records or executable environments are distributed. The quick route below reads archived numerical results. Full refits are separate and are not started by that route.

For Table S6, follow the [refit instructions](extra/README.md). The original instructions in extra/fixed/README.txt are preserved to verify the historical run hashes. They describe a separate Windows bundle. The commands below do not require that bundle.

## Quick reproduction from archived inputs

Use 64-bit Python 3.11.9 in a clean virtual environment for the original study environment. The numerical reporting step uses NumPy 2.3.5 and pandas 3.0.1. Full refits also use SciPy 1.16.3. For the figures, install R with Cairo graphics (the study used R 4.4.1 on Windows with Times New Roman). No external R packages are required. Font substitution can alter appearance on another machine.

~~~console
python reproduce.py --verify-only
python -m pip install -r requirements.txt
python reproduce.py --figures
~~~

For numerical results alone, use 'python reproduce.py'. To specify R explicitly, use 'python reproduce.py --figures --rscript "C:/Program Files/R/R-4.4.1/bin/Rscript.exe"'. Input verification checks the packaged files against SHA256SUMS.txt before running. Preserve the original files for this route. Run full refits or edits in a separate copy. No patient files, network access after installation, or Monte Carlo refitting are needed for quick reproduction.

## Output map

Read the files in generated/. Tables in CSV contain numerical data at higher precision. TeX fragments contain formatted results, independent of the journal layout. Numbers in the article use the displayed rounding. Results from EP and IF are ordered as indicated in the headers.

| Exhibit | Output | Contents |
|---|---|---|
| Figures 1, 2, 3 | figure_1.pdf to figure_3.pdf | Gamma perturbations for linear, logistic and probit regression |
| Figure 4 | figure_4.pdf | Certainty fractions and conditional MSE ratios |
| Figures S1 to S6 | figure_S1.pdf to figure_S6.pdf | Scaled beta, then geometric perturbations within each of the three models |
| Figure S7 | figure_S7.pdf | Mean computing time ratios |
| Tables 1, S1, S2 | table_1.csv, table_S1.csv, table_S2.csv | Coverage and interval length at expected sizes 3000, 1000 and 5000 |
| Table 2 | table_2.csv | Computing times at expected size 3000 |
| Tables 3 and 4 | table_3.csv, table_4.csv | Hospitalization costs and diabetes readmission coefficients |
| Table 5 | table_5.csv, table_5.tex | Whole vector distances, timing and certainty counts |
| Tables S3 and S4 | table_S3.tex, table_S4.tex | Error components and certainty set sizes |
| Table S5 | table_S5.tex | Paired sensitivity results for simulations and readmission |
| Table S6 | table_S6.csv, rows_S6.tex | Adaptive and fixed certainty counts |
| Table S7 | table_S7.csv, rows_S7.tex | Sensitivity to pilot size |

The ten plot files produced by plots.R are also available under their descriptive names. The fourth internal page in the LaTeX asset simulation_figures.pdf corresponds to Figure S7. The main Figure 4 is produced separately by sensitivity/figure4.R.
For Tables 3 and 4 the percentage MSE reduction uses unrounded estimates. EP denotes equal probability perturbation subsampling and IF denotes the proposed method. The file paired_MSE.csv records the 720 simulation comparisons and effective counts. In 716 comparisons the paired MSE ratio was below one. Computation times refer to the original machines and will vary on refitting.
See sensitivity/README.md for regeneration of the 60 design comparisons, the two detailed simulation refits, the diabetes sensitivity analysis, and the additional table inputs. Each route distinguishes summaries from refits.

## Rerun a simulation from its seed

```console
python run_case.py smoke
python run_case.py conditional 1
python run_case.py unconditional 1
```

The smoke run is a short installation check. Each formal command runs one of 12 cases under one mode, targeting 1,000 repetitions per case. Cases 1–4 are linear, 5–8 logistic and 9–12 probit. In each group the designs are mean-zero normal, nonzero-mean normal, Student t with 3 degrees of freedom, and Student t with 5 degrees of freedom. `simulation/configs/` contains the 24 archived configurations (including exact seeds, grid, pilot size, and original serial or three-worker execution). Formal runs are computationally intensive and save substantial intermediate output. Run independent cases separately. To resume, repeat the command in the same directory with the same environment. Avoid concurrent launches of the same case.

The numerical engine and both execution drivers were checked against the SHA-256 records embedded in the original result archives. The full-data fit is the conditional target and the population coefficient is the unconditional target. The comparison reported in the article uses the internal method `paper_original`. This is the implementation described in the article, with the first perturbation fit supplying each outer point estimate. Other exploratory outputs made by the original engine are outside the paper's comparison.

### From fresh simulation archives to paper exhibits

Each formal run prints its `share_results.zip` location. Pass this to the following reducer. Repeat for each case, then point the reporting script to that folder:

```console
python collect_case.py "path/to/share_results.zip" --out regenerated
python report.py --simulations regenerated --figures
```

To replace just one case, first copy the 24 small ZIPs from `reference/simulations/` into `regenerated/`, then run the reducer for that case. The reducer reads the outer fits, checks the reconstructed comparator point estimate against the stored estimate, and computes the comparator intervals from its own covariance rule. For the proposed method the paper uses the candidate first-order normal intervals, with the usual 95% normal critical value. These choices are also used in the supplied coverage summaries.

All 24 settings contributed results. In two original archives interrupted checkpoint writes left some cells unavailable. Conditional case 12 lacks repetitions 23 and 346 at expected sizes 2,000–5,000. Unconditional case 10 lacks repetition 106 at sizes 4,000 and 5,000 (zero-based repetition IDs). All other planned cells contributed. The exact ten omitted cells are listed in `reference/excluded_cells.json`. Fresh formal runs attempt the full grid. The reporting reducer applies the recorded inclusion mask when reconstructing the paper. This keeps the published denominators reproducible even when a new run completes those cells.

## Rebuild the two application cohorts

Download the original public files into a local directory. The redistribution package contains no individual discharge or encounter records, processed or raw.

1. New York State Department of Health. *Hospital Inpatient Discharges (SPARCS De-Identified): 2024*. [Health Data NY](https://health.data.ny.gov/Health/Hospital-Inpatient-Discharges-SPARCS-De-Identified/sf4k-39ay), dataset ID `sf4k-39ay`. Export the full CSV with original column headings and original row order, without filters or sorting. The analysis retains 1,890,889 adult discharges. The SPARCS script implements the admission categories, severity levels, cost criteria and diagnostic grouping used in the analysis.
2. Clore J, Cios K, DeShazo J, Strack B. *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository (2014). [Dataset and download](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), [DOI](https://doi.org/10.24432/C5230J). Download the ZIP or extract `diabetic_data.csv`. After disposition exclusions, the code keeps the first eligible encounter by encounter ID per patient. The resulting cohort comprises 67,308 patients, including 6,070 recorded readmissions within 30 days.

```console
python applications/prepare.py sparcs "path/to/SPARCS_2024.csv"
python applications/prepare.py diabetes "path/to/diabetes_download.zip"
```

Both commands check every analysis array, including row order and coefficient labels, against fingerprints from the study. `applications/source_file_hashes.json` also documents the exact downloaded files used. Repackaging a ZIP may change its byte hash while preserving the arrays. Registry updates or row reordering may change an array fingerprint. Obtain the corresponding original export if a check reports a mismatch. Input verification is particularly important for seeded subsampling.

## Rerun the applications

```console
python applications/sparcs/run.py
python applications/diabetes/run.py logit
python applications/diabetes/run.py probit
```

Each command produces 30 paired runs with expected subsample size 10,000, a pilot of size 2,000 for IF, 50 outer subsamples and 200 gamma perturbations. The seeds are 20261120 for SPARCS and 20261124 for diabetes. Add `--smoke` to test with two pairs and two outer subsamples in separate output directories. Formal runs save each completed pair and resume on the original machine. The study engines set BLAS thread counts before importing NumPy.

To make Tables 3–4 from the new formal results, pass the resulting archives:

```console
python report.py --sparcs applications/sparcs/SPARCS_30pairs_results.zip --logit applications/diabetes/logit_30pairs_results.zip --probit applications/diabetes/probit_30pairs_results.zip
```

The `reference/*_pairs.csv` files supplied for the quick route contain one row per run and reported contrast, with the full-data coefficient, the two subsample estimates and the recorded times. They contain no patient-level information. The simulation data are synthetic and generated by `simulation/engine.py`.

See extra/README.md for the additional analyses, seeds, comparison groups and optional refits.

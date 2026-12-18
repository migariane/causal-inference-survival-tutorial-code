# Code for *Causal inference for time-to-event outcomes*

Four scripts reproduce every number, table and figure in the article.
Run them in this order, from this directory.

| Script | Boxes | Produces |
|---|---|---|
| `causal_survival_tutorial.R` | 1–16, plus the oracle companion 12b and the bootstrap Box 19 | Outputs 1–16, Table 4, and a bootstrap 95% CI for the RMST difference (about 40 minutes, almost all of it the bootstrap) |
| `replicate_simulation.R` | 17 | Table 5 and `sim_results.rds` (about 26 minutes on four cores) |
| `figures.R` | 18 | `figures/fig1_dag.png` and `figures/fig2_estimates.png` |
| `causal_survival_tutorial.py` | B1–B7 | The Python appendix, numbered independently (about 10 seconds) |

The code in each box of the article appears, line for line, in these files.
Box 12b is the oracle companion to the Super Learner TMLE of Box 12, and the
Python appendix carries its own B1–B7 numbering so that nothing collides with
the R boxes. A Quarto rendering of the whole manuscript (code and prose
together) is in [`qmd/`](qmd/): `manuscript.qmd` is generated from the
article source by `qmd/build_qmd.py`.

**New to causal inference, TMLE, or this kind of R/Python code?** Both R
scripts and the Python script carry extended comments explaining not just
*what* each line does but *why* — what each estimator is doing conceptually,
what package functions like `survtmle()`, `basehaz()`, or
`predict_survival_function()` actually return, and where the manuscript's
"RMST discretization" correction (the `rmst_trap()` function) comes from.
Read the comments in the order the boxes run; each estimator is explained
once, the first time it appears, and later boxes refer back to it rather
than repeating the explanation.

## The scenario

A simulated population-based registry of 2,000 patients diagnosed with
colorectal cancer, with socioeconomic inequalities in access to treatment.
Seven covariates are recorded at diagnosis — age, sex, area-level deprivation
quintile, stage, Charlson comorbidity, emergency presentation and screen
detection. The treatment `A` is receipt of guideline-concordant treatment
(resection plus adjuvant chemotherapy) and the outcome is death from any cause
within five years. The data-generating process is known, so the population
difference in restricted mean survival time, 0.664 years, is exact.

Treatment depends on age through a curve and on an age-by-comorbidity
interaction, so the main-terms models an analyst would fit are close to, but
not equal to, the truth. That is what the Super Learner ensemble inside
`survtmle` is there for.

## R requirements

```r
install.packages(c("survival", "SuperLearner", "earth", "glmnet", "grf",
                   "ggplot2", "gridExtra"))
remotes::install_github("benkeser/survtmle")   # no longer on CRAN
```

`replicate_simulation.R` uses `parallel::mclapply`, which forks, so it runs in
parallel on Linux and macOS and falls back to a single core on Windows.

## Python requirements

```
pip install numpy pandas scipy statsmodels scikit-learn lifelines
```

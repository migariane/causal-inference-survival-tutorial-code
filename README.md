# Causal inference for time-to-event outcomes: reproducible code

Companion code for the tutorial manuscript (`migariane/TutorialSurvivalCausalInference`),
"Causal inference for time-to-event outcomes: a tutorial."

## Files

- `causal_survival_tutorial.R` — Boxes 1-16 (and 12b), run top to bottom in one R
  session. Reproduces every R output box and Table 4.
- `replicate_simulation.R` — Box 17, the 200-cohort replication study behind
  Table 5. Writes `sim_results.rds` (not committed; ~25-35 min on 7-8 cores).
- `figures.R` — Box 18, draws Figures 1 and 2 from `sim_results.rds`. Writes to
  `figures/` (not committed).
- `causal_survival_tutorial.py` — Boxes 19-25, the Python appendix (TMLE for the
  RMST from first principles, with logistic and cross-fitted gradient-boosting
  nuisance models).

## Requirements

R: `survival`, `survtmle` (from its development repository, no longer on CRAN),
`SuperLearner`, `grf`, `ggplot2`, `gridExtra`.

Python: `numpy`, `pandas`, `scipy`, `statsmodels`, `scikit-learn`, `lifelines`.

## Running order

```bash
Rscript causal_survival_tutorial.R      # Boxes 1-16, Table 4
Rscript replicate_simulation.R          # Box 17, Table 5 (slow)
Rscript figures.R                       # Box 18, Figures 1-2
python3 causal_survival_tutorial.py     # Boxes 19-25
```

## Note on RMST estimation

The discrete-time g-formula and both TMLE fits (`survtmle`, `survtmle` + Super
Learner) report survival on a coarse `K = 10` grid approximating continuous
decline. A left-Riemann sum over that grid overstates the area under the
curve it approximates, so these three estimators use the trapezoid rule
(`rmst_trap()` in R, `rmst_trap()` in Python) instead of the left-Riemann
`rmst()` used for the true step functions (Kaplan-Meier, IPTW, Cox g-formula).

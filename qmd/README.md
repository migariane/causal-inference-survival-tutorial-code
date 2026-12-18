# Quarto version of the manuscript

`manuscript.qmd` is generated from the Overleaf source `../main.tex`. Do not edit it by hand:
edit `main.tex`, then regenerate.

```bash
python3 qmd/build_qmd.py                # regenerates manuscript.qmd, copies figures and references.bib
quarto render qmd/manuscript.qmd        # HTML (embedded) and PDF (xelatex)
```

Requirements: Quarto, Pandoc, XeLaTeX, R with `survival`, `survtmle`, `SuperLearner`, `grf`,
`ggplot2`, `gridExtra`, `knitr`, `rmarkdown`, and Python with `numpy pandas scipy statsmodels
scikit-learn lifelines jupyter ipykernel`.

Boxes 17 (200-cohort replication) and 18 (figures) are not executed while rendering: they show
their code and recorded output. Run `code/replicate_simulation.R` and `code/figures.R` first if
you want to regenerate them.

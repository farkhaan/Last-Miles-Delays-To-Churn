# From Last-Mile Delays to Repeat Purchase

An observational analysis of first-delivered-order delays, customer review scores, and repeat purchasing in the Olist Brazilian marketplace dataset. The project includes a reproducible SQL/Python pipeline, cross-fitted adjusted association estimates, a chronological prediction holdout, exploratory review-text keyword indicators, and explicitly assumption-based voucher scenarios.

- The cohort starts with each customer's first **delivered** order. Repeat purchases are found among all later placed orders, including orders not ultimately delivered; follow-up ends at the latest purchase timestamp in the full order table.
- Adjusted estimates are observational associations. Causal interpretation requires assumptions that cannot be verified from these data.
- Text flags are keyword indicators, not a validated complaint or sentiment classifier. Rates use reviews with text.
- Models are selected on a chronological validation block (middle 15%); reported prediction metrics come from the untouched latest 25% holdout after refitting on the earliest 75%.
- Voucher results are scenarios under user-specified uplift, redemption, and margin assumptions. They are not measured intervention effects or evidence of actual profitability.
- A mediated share is not estimated because this design does not identify it.

## Reproduce

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py
```

The cached raw CSVs are described in `data/processed/data_manifest.json`. Pass `--force-download` to refresh them. Running the pipeline updates the processed data, report, LaTeX tables, and figures.

Compile the manuscript from `paper/` with `pdflatex` and `bibtex` (or use an equivalent LaTeX environment):

```text
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
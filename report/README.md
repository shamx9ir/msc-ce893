# Final report (CE893 LaTeX template)

| File | What it is |
|---|---|
| `main_outline.tex` → `main_outline.pdf` | **Final report** (submitted version, title page + 10 pages) |
| `main.tex` → `main.pdf` | **Full draft** of the report (title page + 10 pages) |
| `report_outline.tex` | the submitted report's text (edit this) |
| `report.tex` | the full draft text |
| `make_figures.py` | draws every figure in `figures/` from the stored runs in `../results/` |
| `analysis.py` | every number in the report (accuracy, McNemar, breakdowns, error categories, training logs) |
| `preamble.tex`, `ce893.bst`, `essex_logo.png`, `Archivio/` | from the module template (only change: `ce893.bst` prints "et al." with one full stop) |

Build (needs XeLaTeX for the template's Archivo font; pdfLaTeX also works and falls back to Helvetica):

```bash
python report/make_figures.py
cd report && latexmk -xelatex main_outline.tex && latexmk -xelatex main.tex
```

`main_outline.tex` and `main.tex` add float settings and `needspace` after the template preamble so that figures share
pages with text; the template's look is unchanged. Before submitting: check the PDF is at most 11 pages (title page + 10).

The runnable notebook that reproduces all numbers and figures is `../notebook/CE893_evaluation.ipynb`.

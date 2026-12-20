# Figures for Beyond Safety Scores

Install a TeX distribution with pdfLaTeX, TikZ, geometry, and newtx.
Run the following commands from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-figures.txt
make figures-v1 FIGURE_PYTHON=.venv/bin/python
```

The [schematic](protocol_overview.tex) and [plots](plots.py) use the summary
values reported in the paper. The PDFs are written to `outputs/figures-v1/`.
Run `make reproduce` to recompute the estimates from the aggregate data.

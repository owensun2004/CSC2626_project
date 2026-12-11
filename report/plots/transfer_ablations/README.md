Two CSV-driven TikZ/PGFPlots appendix figures, using the audited all-demo
action-distance matrix and corrected best-validation single-source Hammer runs.

```bash
.venv/bin/python report/plots/transfer_ablations/build.py
```

Outputs in `report/figs/`:

- `fig_transfer_action_coverage.pdf`: source rows, target columns; lower is better.
- `fig_transfer_hammer_source_only.pdf`: three source tasks, all 0% Hammer success.
- `transfer_appendix_preview.pdf`: compiled concise appendix with both figures.
- `transfer_appendix_source.zip`: LaTeX, CSV data, provenance and PDFs.

Insert `\input{sections/transfer_appendix}` after `\appendices` in the report.
The section defines `app:ablations`, matching the main-text reference.
It requires only `amsmath` and `graphicx`; the figures are already compiled PDFs.

To render the plot source directly instead, load `pgfplots` (compatibility 1.18)
and input `matrix_plot.tex` or `hammer_plot.tex`. When using a subfolder, set
`\def\transfermatrixdata{path/to/matrix.csv}` or
`\def\transferhammerdata{path/to/hammer.csv}` before the corresponding input.
Compile twice for cross-references.

Matrix cells display means to three decimals. `matrix.csv` includes full mean
and sample SD over source-reference subsampling, with the fixed diagonal marked
by the protocol in `provenance.json`. `hammer.csv` contains percentages; the
per-seed and learning CSVs preserve success as fractions in [0,1]. The all-zero
summary plot does not hide nonzero intermediate evaluations: every recorded
evaluation in these nine corrected runs is zero.

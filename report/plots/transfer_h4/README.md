This is the compact 2x2, CSV-driven TikZ/PGFPlots version of the four-task H=4 main plot.
The orange N=20 points use Owen's Pen/Door/Hammer results; Relocate is unchanged.

From the repository root:

```bash
.venv/bin/python report/plots/transfer_h4/build.py
```

Output: `report/figs/fig_transfer_h4.pdf` and a PNG preview.
The builder exports `results.csv` (percentages, full sample SD, and cohort labels),
`per_seed.csv` (156 individual policies; success values are fractions), and
`data.csv` (wide table read directly by PGFPlots).

For a standalone LaTeX build with an existing TeX installation:

```bash
cd report/plots/transfer_h4
pdflatex main.tex
pdflatex main.tex
```

Requires PGFPlots 1.18, TikZ, standalone, and standard Times fonts. The local
builder also supports the workspace-only TeX packages in `.tools/texlive-local/`.
The graphic is sized for one column of a two-column report and uses vector paths and embedded
fonts. To render the source in `report/main.tex`, load the packages listed in
`inline-example.tex` and use `\input{plots/transfer_h4/include}`.
The supplied caption explains the action interfaces, reference cohorts and seed
protocols without adding those details inside the graphic.

For direct source rendering from a subfolder, load the packages shown in
`inline-example.tex`, then use:

```latex
\begin{figure}[t]
  \centering
  \def\transferdatapath{figs/transfer_h4/data.csv}
  \resizebox{\columnwidth}{!}{\input{figs/transfer_h4/plot.tex}}
  \caption{Your caption.}
  \label{fig:transfer}
\end{figure}
```

LaTeX resolves the CSV relative to the document root, not the directory of the
included plot. The explicit data path fixes that. Compile twice for the legend.

# Camera-ready figures (ICLR 2027)

Each PDF here carries the file name the paper's LaTeX uses (`figures/PDFs/<name>`), so it can be dropped in as is.
They are drawn at their printed size, the text width (5.5 in), so include them with
`\includegraphics[width=\textwidth]{...}`: the type then prints at 7-9 pt.

Every file is a copy of the output of the script that makes it:

| paper file | page | made by | script output |
|---|---|---|---|
| `esn_convex.pdf` | 28 | `claude_plots/esn_convex_plot.py --pdf` | `figure_bin/esn_convex.pdf` |
| `param_control_c.pdf` | 26 | `claude_plots/plot_matched_params_joint.py` | `figure_bin/param_control_b.pdf` |

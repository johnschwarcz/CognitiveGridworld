# Camera-ready figures (ICLR 2027)

Each PDF here carries the file name the paper's LaTeX uses (`figures/PDFs/<name>`), so it can be dropped in as is.
They are drawn at their printed size, the text width (5.5 in), so include them with
`\includegraphics[width=\textwidth]{...}`: the type then prints at 7-9 pt.

Every file is a copy of the output of the script that makes it, rendered with matplotlib 3.10.0's stock rc settings
(a matplotlibrc that changes text hinting shifts the layout by fractions of a point):

| paper file | page | made by | script output |
|---|---|---|---|
| `esn_convex.pdf` | 28 | `claude_plots/esn_convex_plot.py --pdf` | `figure_bin/esn_convex.pdf` |
| `param_control_c.pdf` | 26 | `claude_plots/plot_matched_params_joint.py` | `figure_bin/param_control_b.pdf` |
| `bayes_gen_fr_div_band_e30k.pdf` | 30 | `claude_plots/bayes_gen_fr_div.py --tag _e30k --band 1 --fr-min .1 --fr-max 10 --pdf` | `figure_bin/bayes_gen_fr_div_band_e30k.pdf` |
| `fig12_default_rcc_paper_top.pdf` | 31 | `claude_plots/fig12_default_rcc.py --paper --top-only` | `figure_bin/fig12_default_rcc_paper_top.pdf` |
| `fig_fr_proxy_big3e_final2.pdf` | 35 | `claude_plots/fig_fr_proxy.py --paper` | `figure_bin/fig_fr_proxy_big3e_final.pdf` |
| `fig_fr_theory_all_4x4.pdf` | 40 | `claude_plots/fr_theory_figure.py 4x4` (`4x4 wide`: the submitted drawing) | `figure_bin/fig_fr_theory_all_4x4.pdf` |
| `zscale_theory.pdf` | 46 | `claude_plots/zscale_theory_fig.py --pdf --final-only` (`--submitted`: the published drawing) | `figure_bin/zscale_theory.pdf` |

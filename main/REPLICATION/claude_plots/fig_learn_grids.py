"""fig_learn_grids.png: the belief grids through training, for the paper (John 11-10: "let's move the grids into their
own figure, and start polishing it for the paper (no notes, consistency with existing paper figures, etc)"). Until 11-10
this was panel o of supp_learning_behaviour (fig_supp_learning.py).

Drawn at print size (the paper's text width, 396 pt; every size below in points on paper; Computer Modern). Each grid:
the 100 cells (r_0, r_1) of the two variables at the networks' posterior means at T = 30, averaged over the 50 test
environments (as paper Figure 16e), neighbouring cells joined by thin grey lines, the true lattice dashed behind; each
cell coloured by its Factorization Regret (FR_T = KL(Joint || Naive) of the marginal beliefs at T, mean of the two
variables, mean over the cell's episodes and the environments; the paper's grey-to-red map, plot_fig1c_mesh.FR_CMAP, on
a log scale fitted to the cells, .4-11 nats).
Columns: training episodes (MESH_X; no checkpoint at 600 or 1,000: 560 and 1,040); last column: the observer
each network approaches (Joint Bayes for the Trained RNN, Naive Bayes for the ESN). Number under each grid: the distinct
answers per environment were drawn under each grid until John 11-10: "for the learn_grids let's remove the numbers
under the grids, match other styling choices to attached figure (keep the grid plotting how it is, but like for each
the color of "Trained" and "Echo"" (the attached: paper Figure 16's manifolds, rows Joint / Trained / Naive / Echo in
their colours, colour bar 'factorization regret' with arrows): now only in RESULTS.

11-11: merged into supp_learning_behaviour as extra rows, then moved back here ("lets move the grid rows back into their
own figure again"); points enlarged to match.
12-25 (camera-ready; paper Figure 17), John: "could we put the Factorization Regret cbar below like we have in fig 21? Then
maybe we could also increase the size of the circles a bit so it is easier to see what is happening at a glance": the bar
lies below the grids, as wide as the figure, its label between its numbers; the grids are 15% larger, their points 3.5 pt
wide instead of 2.1. The points are drawn from the lowest regret to the highest, so that the high-FR corners that fold
inward stay visible (in the submitted figure low-FR points covered some of them). The plotted values are the submitted
figure's.
Caption draft (11-11, for the layout with Joint / Naive Bayes at the right of the rows):
  "The belief grid unfolds through training, last where Factorization Regret is high. Each point is one joint
  realization r = (r_1, r_2) of the two latent variables, placed at the network's posterior means of r_1 and r_2 at
  T = 30 (mean over 24 trajectories per realization, then over 50 pairs of testing variables) and colored by its
  Factorization Regret (log scale); grey lines join neighbouring realizations and the dashed lattice marks their true
  values. Columns: training episodes. The Fully Trained RNN (top) unfolds the grid toward Joint Bayes (top right), and
  the high-FR realizations along its border are the last to separate. The ESN's grid (bottom) instead stays folded
  where Factorization Regret is high, like Naive Bayes's (bottom right)."
RESULTS (distinct answers): Trained RNN 11.4 / 21.6 / 22.6 / 27.9 / 36.1 / 48.0 / 57.5 / 76.8 / 85.5 (Joint Bayes 94.4);
ESN 3.0 / 7.8 / 9.9 / 13.5 / 13.6 / 16.4 / 20.4 / 27.1 / 36.5 (Naive Bayes 44.3).
Data: fig_supp_learning.mesh_grids (fig_learn_fr's grid cache + td_grids_fwd's extra checkpoints): 50 test environments
x 100 cells x 24 trajectories per checkpoint. Without these files: the submitted figure's own values (VALUES, in the light
bundle), read off its vector PDF; they redraw it, but hold no single environments and no answers.
usage:  python fig_learn_grids.py [OUTDIR]"""
import os
import sys
import numpy as np

ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))   # this checkout (12-17: was the desktop's)
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), os.path.join(ROOT, "main", "REPLICATION", "claude_plots")]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import matplotlib.pyplot as plt                                                   # noqa: E402
import matplotlib.ticker as mticker                                               # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection                 # noqa: E402
from matplotlib.colors import LogNorm                                             # noqa: E402
from main.utils import fig_path, apply_fig_style                                  # noqa: E402

FS = dict(tick=7.5, label=8.5, title=9, row=9)                                    # points at print size
W, DPI = 396., 400                                                                # the text width, points
DOT = 3.5                                                                         # the points' width
VALUES = os.path.join(ROOT, "main", "DATA", "cache", "fig_learn_grids_paper_values.npz")
R = 10
ROWS = (("trained", "Trained", "#1f77b4", "bayes", "Joint", "k"), ("echo", "Echo", "#ff7f0e", "naive", "Naive", "0.5"))


def data():
    """grids {run / observer: positions (50, 100, 2), modal answers (50, 100)} and the cells' FR_T (100,); from VALUES:
    positions (1, 100, 2), already averaged over the environments, and None for the answers"""
    import fig_supp_learning as fsl
    import fig_learn_fr as flf
    try:
        return fsl.mesh_grids(), fsl.MESH_X, flf.load("grids")["pair_env_fr"].mean(0)
    except FileNotFoundError:
        if not os.path.exists(VALUES):
            raise
    V = np.load(VALUES)
    x = tuple(int(e) for e in V["episodes"])
    MG = {run: {e: (V["pos"][i, j][None], None) for j, e in enumerate(x)} for i, (run, *_) in enumerate(ROWS)}
    MG.update({ref: (V["pos"][i, -1][None], None) for i, (_, _, _, ref, *_) in enumerate(ROWS)})
    return MG, x, V["fr"]


def answers(modal):
    return np.mean([len(np.unique(m)) for m in modal])


def figure(path=None):
    import plot_fig1c_mesh as pm
    MG, stages, fr = data()
    plt.rcdefaults()                                                              # (not left to a computer's matplotlibrc)
    apply_fig_style()
    plt.rcParams.update({"mathtext.fontset": "cm", "axes.linewidth": .5, "path.simplify": False, "text.hinting": "no_hinting"})
    # John 11-10: "let's maybe put the cbar horizontally on the bottom, the figure is a bit too wide ... Maybe network
    # name can go above, training episodes can go below. I like where the Joint and Naive are though"; then (11-10)
    # "remove episodes 200 and 400"; then (11-11) "put the Joint and Naive grid's back on the right as they were before":
    # names above the rows, the reference observer at the right of each row (Joint Bayes beside the Trained RNN, Naive
    # Bayes beside the ESN), training episodes below; the colour bar beside them until 12-25, now below, as in Figure 21
    stages = tuple(x for x in stages if x not in (200, 400))
    m, gap, gref, up, down, bar = .55, 3.6, 11., 11., 6., 8.                      # margin, gaps, a row's name, below a row, bar
    n = len(stages)
    cell = (W - 2 * m - (n - 1) * gap - gref) / (n + 1)
    top = up, 2 * up + cell + down - 1
    y_num = top[1] + cell + 8.2
    y_lab = y_num + 10.2
    y_bar = y_lab + 7.6
    H = round(y_bar + bar + 12.4, 1)
    fig = plt.figure(figsize=(W / 72, H / 72))
    norm = LogNorm(np.floor(fr.min() * 10) / 10, np.ceil(fr.max()))
    cmap = pm.FR_CMAP
    idx = np.arange(R * R).reshape(R, R)
    edges = np.array([(idx[g, c], idx[g + dg, c + dc]) for g in range(R) for c in range(R) for dg, dc in ((1, 0), (0, 1))
                      if g + dg < R and c + dc < R])
    cells = np.array([(g, c) for g in range(R) for c in range(R)], float)
    low_to_high = np.argsort(fr, kind="stable")

    def text(x, y, s, size, **k):
        return fig.text(x / W, 1 - y / H, s, fontsize=FS[size], ha="center", va="baseline", **k)

    def grid(x0, y0, pos):
        ax = fig.add_axes([x0 / W, 1 - (y0 + cell) / H, cell / W, cell / H])
        ax.add_collection(LineCollection(cells[edges], colors="0.84", linewidths=.35, linestyles=(0, (3, 2))))
        P = pos.mean(0)                                                           # mean over the 50 environments
        ax.add_collection(LineCollection(P[edges], colors="0.62", linewidths=.45, zorder=2))
        o = low_to_high
        ax.scatter(P[o, 0], P[o, 1], c=fr[o], cmap=cmap, norm=norm, s=DOT ** 2, lw=.25, edgecolors="0.25", zorder=3)
        ax.set(xlim=(-.75, 9.75), ylim=(-.75, 9.75), xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set(color="0.7", linewidth=.5)

    xs = [m + j * (cell + gap) for j in range(n)]
    x_ref = xs[-1] + cell + gref
    xc = (xs[0] + xs[-1] + cell) / 2                                              # the centre of the training columns
    for i, (run, row, rcol, ref, ref_name, refcol) in enumerate(ROWS):
        for x0, xv in zip(xs, stages):
            grid(x0, top[i], MG[run][xv][0])
        grid(x_ref, top[i], MG[ref][0])                                           # the observer, at the row's right
        text(xc, top[i] - 3.6, row, "row", color=rcol)
        text(x_ref + cell / 2, top[i] - 3.6, ref_name, "row", color=refcol)
    for x0, xv in zip(xs, stages):                                                # training episodes, below
        text(x0 + cell / 2, y_num, f"{xv:,}", "tick")
    text(xc, y_lab, "Training episodes", "label")
    cax = fig.add_axes([m / W, 1 - (y_bar + bar) / H, 1 - 2 * m / W, bar / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), cax=cax, ticks=(1, 10), extend="both", extendfrac=9 / (W - 2 * m),
                      orientation="horizontal")
    cb.ax.xaxis.set_major_formatter(mticker.LogFormatterMathtext())
    minor = [v for v in (*np.arange(1, 10) / 10, *range(2, 10)) if norm.vmin <= v <= norm.vmax]
    cb.ax.xaxis.set_minor_locator(mticker.FixedLocator(minor))
    cb.ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which="major", labelsize=FS["tick"], length=2.4, width=.55, pad=2.2)
    cb.ax.tick_params(which="minor", length=1.5, width=.45)
    cb.outline.set_linewidth(.5)
    cb.solids.remove()                                                            # its fill as shapes, not as a picture
    lo, hi = norm.vmin, norm.vmax
    cb.ax.add_collection(PolyCollection([[(u, 0), (hi, 0), (hi, 1), (u, 1)] for u in lo * (hi / lo) ** (np.arange(256) / 256)],
                                        facecolors=cmap(np.arange(256)), edgecolors="none"), autolim=False)
    text(W / 2, y_bar + bar + 10.4, "Factorization Regret", "title")
    fig.canvas.draw()                                                             # every text inside the figure
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    for t in fig.texts + cb.ax.get_xticklabels():
        e = t.get_window_extent(r)
        if t.get_text() and (e.x0 < fb.x0 - .5 or e.x1 > fb.x1 + .5 or e.y0 < fb.y0 - .5 or e.y1 > fb.y1 + .5):
            print(f"  WARNING: text {t.get_text()!r} leaves the figure")
    path = path or fig_path("fig_learn_grids.png")
    fig.savefig(path, dpi=DPI)
    fig.savefig(path[:-4] + ".svg")                                               # John 11-11: SVGs of this figure
    with plt.rc_context({"pdf.fonttype": 42}):                                    # and a PDF (TrueType fonts embedded)
        fig.savefig(path[:-4] + ".pdf")
    plt.close(fig)
    print("saved", path, f"({W:.0f} x {H} pt)")
    for run, row, _, ref, ref_name, _ in ROWS:
        if MG[ref][1] is not None:
            print(f"{row}: " + " / ".join(f"{answers(MG[run][xv][1]):.1f}" for xv in stages)
                  + f"  ({ref_name} {answers(MG[ref][1]):.1f})")


if __name__ == "__main__":
    figure(os.path.join(sys.argv[1], "fig_learn_grids.png") if len(sys.argv) > 1 else None)

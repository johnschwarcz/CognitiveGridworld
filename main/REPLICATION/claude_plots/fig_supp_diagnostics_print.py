"""The two figures of fig_supp_diagnostics.py that involve Factorization Regret, camera-ready at the paper's text width (December 2026):

  calibration_by_tier.pdf   Fig. 12, confidence-accuracy calibration
  learning_dynamics.pdf     Fig. 19, learning dynamics

The panels are the submission's. What differs: the text prints at 7 pt or more, and 12 (b) and 19 (e), (f) use the paper's regret,
KL(Joint || Naive), exact. The submission had the older one there: the mean of the two KL directions, probabilities clipped at 1e-15
(fr_definition_check.py compares them).
19's panels are in another order: the submission's (d) and (e) are (b) and (c) here, its (b) and (c) are (d) and (e). (e) and (f)
correlate the regret with mistakes, the submission with correct answers: the same numbers with the other sign. Every curve is a
running average over the tests, each test faint behind it; one key serves all panels; the y axes have numbers at their ends only and
the label between them. The two observers are dashed lines in (a) and dots in (e) and (f), with their names next to them. The
dotted line, where Fully Trained passes Naive, is at episode 800 in (b)-(e), the first checkpoint above Naive on the 40,000 fresh
trajectories that give (a) its Naive line (the submission's 880, `cross` in learning_dynamics.npz, is from the 10,000 of the probe
set), and at Naive's accuracy in (f); (a) has none, because its curves show the crossing themselves.

Data
  12 (a)  LINES below: the submission's twelve regression lines, accuracy on confidence by least squares over all trajectories
          (supplementary_plotter2._ols_calibration; they do not involve the regret), by the two ends it printed: the lowest and the
          highest confidence that occurred. Here every line crosses the whole panel, from chance (.1) to 1. The identity line is
          the panel's diagonal.
  12 (b)  RATIO below: accuracy / confidence in 256ths, read from the heat map in figure_bin/calibration_by_tier.svg (harvests of
          2026-11-10: 250,000 trajectories per network at C = 2, 40,000 at C = 3). The C = 3 rows equal what
          cache/calibration_ctx3.npz gives, cell by cell (check12).
  19      learning_dynamics.npz (light: in git, restored by light-restore). collect() makes it from the two standard runs (archive):
          accuracy and PR at each of the 9,999 tests, Naive errors at the 114 checkpoints. (e) and (f) are
          fr_definition/fr_correct_fresh.npz: each checkpoint's r and accuracy on the same 40,000 fresh trajectories (fr_correct_fresh.py).
          (c) comes from griddim_full (td_tt_griddim.py full; hours on a CPU) if it is there, else from the curves in
          figure_bin/diagnostics_panel_log_forward.svg, which were drawn from it (their vertices are the 114 checkpoints).

usage:  python fig_supp_diagnostics_print.py [OUTDIR] [12|19]      both figures into OUTDIR (default: figure_bin), a few seconds
        python fig_supp_diagnostics_print.py --collect             learning_dynamics.npz again, from the archive's data
        python fig_supp_diagnostics_print.py --check               RATIO's C = 3 rows against the stored harvest"""
import logging
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                              # noqa: E402
from matplotlib.colors import to_rgb                                         # noqa: E402
from matplotlib.legend_handler import HandlerLine2D                          # noqa: E402
from matplotlib.lines import Line2D                                          # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea           # noqa: E402

ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
EXP = os.path.join(ROOT, "main", "DATA", "experimental")
BIN = os.path.join(ROOT, "main", "REPLICATION", "figure_bin")
VALUES = os.path.join(EXP, "fig_supp_diagnostics", "learning_dynamics.npz")
FRESH = os.path.join(EXP, "fr_definition", "fr_correct_fresh.npz")

logging.getLogger("fontTools").setLevel(logging.ERROR)                       # (it remarks on the time stamps of matplotlib's own fonts)
W = 396.                                                                     # the paper's text width, points
PT = dict(tick=7, key=7, label=8, title=9, letter=9)                         # type sizes as printed, points
TRAINED, ECHO, NAIVE = "#1f77b4", "#ff7f0e", "0.55"                          # the submission's colours (Joint: black)
matplotlib.rcdefaults()                                                      # nothing is left to a computer's matplotlibrc
plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
    "pdf.fonttype": 42, "text.hinting": "no_hinting", "figure.dpi": 200, "font.size": PT["label"],
    "axes.linewidth": .6, "axes.spines.top": False, "axes.spines.right": False, "axes.labelsize": PT["label"], "axes.labelpad": 2,
    "xtick.labelsize": PT["tick"], "ytick.labelsize": PT["tick"], "xtick.major.size": 2.4, "ytick.major.size": 2.4,
    "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.pad": 2, "ytick.major.pad": 2,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "0.87", "grid.linewidth": .45, "grid.linestyle": (0, (3.7, 1.6)),
    "legend.frameon": False, "legend.fontsize": PT["key"], "legend.borderaxespad": 0, "legend.borderpad": 0,
    "legend.handletextpad": .45, "legend.labelspacing": .3})


class Page:
    """a figure whose axes and text are placed in points from its top left corner"""
    def __init__(self, H):
        self.H, self.fig = H, plt.figure(figsize=(W / 72, H / 72))

    def axes(self, x, y, w, h):
        return self.fig.add_axes((x / W, 1 - (y + h) / self.H, w / W, h / self.H))

    def text(self, x, y, s, size="label", **kw):
        kw = {"ha": "center", "va": "baseline", "fontsize": PT[size], **kw}
        return self.fig.text(x / W, 1 - y / self.H, s, **kw)

    def letter(self, x, y, s):                                               # the paper's panel letters: below, sans-serif
        return self.text(x, y, f"({s})", "letter", family="DejaVu Sans")

    def save(self, path):
        self.fig.savefig(path)
        plt.close(self.fig)
        print(f"{os.path.basename(path)}: {W:.0f} x {self.H:.0f} pt, {os.path.getsize(path) / 1e3:.0f} KB")


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 12
# (confidence, accuracy) at both ends of each fitted line: {tier: {C: (exact observer, network)}}
LINES = {"Experts": {1: ((.2161, .2180, 1, .9988), (.2102, .2111, 1, .9992)),              # Joint, Fully Trained
                     2: ((.1399, .1375, 1, .9999), (.1641, .1428, 1, .9941)),
                     3: ((.1348, .1302, 1, 1.0001), (.1236, .0998, 1, .9739))},
         "Baselines": {1: ((.2161, .2180, 1, .9988), (.2200, .2077, 1, .9947)),            # Naive, Echo State
                       2: ((.1475, .1291, 1, .6483), (.1645, .0766, 1, .6029)),
                       3: ((.1617, .0738, 1, .3640), (.1506, .0745, 1, .4296))}}
NAMES = {"Experts": ("Joint", "Fully Trained"), "Baselines": ("Naive", "Echo State")}
EDGES = np.array([0, .5, 1, 2, 4, 8, 16, 32, 64])                            # regret bins, nats; the last one also takes what is above
RATIO = {("Joint", 2): (255, 255, 255, 255, 255, 253, 252, 255), ("Joint", 3): (254, 255, 255, 255, 255, 253, 255, 255),
         ("Trained", 2): (253, 253, 252, 251, 250, 248, 247, 253), ("Trained", 3): (250, 247, 247, 243, 247, 241, 243, 250),
         ("Naive", 2): (255, 171, 58, 26, 13, 9, 7, 4), ("Naive", 3): (245, 161, 91, 59, 33, 16, 9, 5),
         ("Echo", 2): (212, 153, 112, 73, 44, 26, 15, 4), ("Echo", 3): (196, 156, 134, 112, 76, 45, 23, 13)}


def fig12(path):
    page = Page(157)
    top, h, x0, w, gap = 27, 95, 25, 99.5, 8                                 # (a): two panels, points
    cols = dict(zip((1, 2, 3), plt.cm.viridis([.15, .5, .85])[:, :3]))       # one colour per C:
    light = {c: 1 - .62 * (1 - v) for c, v in cols.items()}                  # light for the exact observer,
    dark = {c: v * k for (c, v), k in zip(cols.items(), (1, .82, .64))}      # dark for the network and for the labels
    lw, x = 3.5, np.array([0, 1.1])                                          # the panel cuts the lines off at both ends
    for j, tier in enumerate(LINES):
        ax = page.axes(x0 + j * (w + gap), top, w, h)
        for c in LINES[tier]:                                                # observers on top: where the two agree, the network shows at the edge
            for (xa, ya, xb, yb), col, z in zip(LINES[tier][c], (light, dark), (3, 2)):
                ax.plot(x, ya + (yb - ya) * (x - xa) / (xb - xa), color=col[c], lw=lw, zorder=z - c / 10)
        ax.set(xlim=(.1, 1.002), ylim=(.1, 1.002), xticks=np.arange(2, 11, 2) / 10, yticks=np.arange(2, 11, 2) / 10)   # (.2 pt for the grid at 1)
        ax.spines[:].set_zorder(5)
        ax.tick_params(labelleft=j == 0)
        page.text(x0 + j * (w + gap) + w / 2, top - 4.5, tier)
        page.text(x0 + j * (w + gap) + w / 2, top + h + 19.5, "Confidence")
        ax.legend([Line2D([], [], color=g, lw=lw, solid_capstyle="butt") for g in ("0.68", "0.2")], NAMES[tier],
                  loc="upper left", bbox_to_anchor=(.035, .972), handlelength=1.9)
        kw = dict(fontsize=PT["key"])
        if j == 0:                                                           # C next to the lines
            ax.set_ylabel("Accuracy")
            row = [TextArea(t, textprops=dict(color=dark[c], **kw)) for c, t in ((1, "$C = 1,$"), (2, "$2,$"), (3, "$3$"))]
            ax.add_artist(AnnotationBbox(HPacker(children=row, align="baseline", pad=0, sep=1.3), (.985, .463),
                                         box_alignment=(1, 0), frameon=False, pad=0))
        else:
            for c, u, v in ((1, .86, .93), (2, .985, .7), (3, .985, .219)):
                ax.text(u, v, f"$C = {c}$", color=dark[c], ha="right", va="baseline", **kw)
    mid = x0 + w + gap / 2
    page.text(mid, 10, "Confidence-accuracy calibration", "title")
    page.letter(mid, top + h + 31.5, "a")

    # (b): one row per agent and C, one column per regret bin; every cell is a vector rectangle
    xh, wh = 261.5, 99
    xm = xh + (wh + 11) / 2                                                  # the middle of heat map and colour bar
    ax = page.axes(xh, top, wh, h)
    rows = list(RATIO)
    cells = (np.array([RATIO[r] for r in rows]) + .5) / 256
    kw = dict(cmap="magma", vmin=0, vmax=1, edgecolors="face", linewidth=.2)
    ax.pcolormesh(np.arange(len(EDGES)), np.arange(len(rows) + 1), cells, **kw)
    ax.set(xlim=(0, len(EDGES) - 1), ylim=(len(rows), 0), yticks=[])
    for y in (2, 4, 6):
        ax.axhline(y, color="w", lw=1.6)
    ax.set_xticks(np.arange(1, len(EDGES) - 1), [f"{v:g}" for v in EDGES[1:-1]])                         # the columns' borders
    ax.grid(False)
    ax.spines[:].set_visible(False)
    cell = h / len(rows)
    for i, (agent, c) in enumerate(rows):
        page.text(xh - 6.5, top + (i + .5) * cell, f"{c}", "tick", va="center_baseline", color=dark[c])   # C in its colour from (a)
        if i % 2 == 0:                                                       # an agent's name, and a box as high as its two rows
            page.text(xh - 17.5, top + (i + 1) * cell, agent, "tick", rotation=90, va="center")
            y0, y1 = top + i * cell + (1.1 if i else .3), top + (i + 2) * cell - (1.1 if i + 2 < len(rows) else .3)
            page.fig.add_artist(plt.Rectangle(((xh - 11.5) / W, 1 - y1 / page.H), 10 / W, (y1 - y0) / page.H, fill=False,
                                              ec="0.55", lw=.6, transform=page.fig.transFigure))
    page.text(xh - 6.5, top - 4.5, "$C$")
    page.text(xm, top + h + 19.5, "Factorization Regret (nats)")
    page.text(xm, 10, "Dependence on", "title")                              # its second line is level with "Experts" and "Baselines"
    page.text(xm, top - 4.5, "Factorization Regret", "title")
    page.letter(xm, top + h + 31.5, "b")
    cb = page.axes(xh + wh + 5, top, 6, h)
    cb.pcolormesh([0, 1], np.linspace(0, 1, 257), np.arange(256)[:, None] / 255, **kw)
    cb.yaxis.tick_right()
    cb.yaxis.set_label_position("right")
    cb.set(xticks=[], yticks=np.arange(0, 11, 2) / 10, ylabel="Accuracy / confidence")
    cb.grid(False)
    cb.spines[:].set_visible(True)
    page.save(path)


def check12():
    """RATIO's C = 3 rows from the stored harvest: accuracy / confidence per bin, as supplementary_plotter2._fr_absolute_bins"""
    z = np.load(os.path.join(ROOT, "main", "DATA", "cache", "calibration_ctx3.npz"))
    for agent, tag, who in (("Joint", "tr", "joint"), ("Trained", "tr", "net"), ("Naive", "tr", "naive"), ("Echo", "ec", "net")):
        i = np.clip(np.digitize(z[f"{tag}_fr"].astype(float), EDGES) - 1, 0, len(EDGES) - 2)
        acc, conf = (np.bincount(i, z[f"{tag}_{who}_{k}"].astype(float), len(EDGES) - 1) for k in ("acc", "conf"))
        got = np.minimum((acc / conf * 256).astype(int), 255)
        print(f"{agent:8s}", np.round(acc / conf, 3), "same" if np.array_equal(got, RATIO[agent, 3]) else f"DIFFERS {got}")


# ---------------------------------------------------------------------------------------------------------------------
# Fig. 19
def smooth(x, *ys, sd=.06, n=260):
    """the ys, one value per test at episodes x, as smooth curves -> (x, *ys) at n points: at each a straight line fitted to the tests
    around it, Gaussian weights in log10 episodes (s.d. sd, more where the tests are sparser); the initial network keeps its own value"""
    t = np.log10(x)
    at = np.linspace(t[0], t[-1], n)
    d = t - at[:, None]
    k = np.exp(-.5 * (d / np.maximum(sd, .6 * np.interp(at, (t[1:] + t[:-1]) / 2, np.diff(t)))[:, None]) ** 2)
    s0, s1, s2 = ((k * d ** p).sum(1, keepdims=True) for p in range(3))
    out = (k * (s2 - s1 * d) / (s0 * s2 - s1 ** 2)) @ np.stack(ys, 1).astype(float)
    out[0] = [y[0] for y in ys]
    return (10 ** at, *out.T)


class Upright(HandlerLine2D):
    """the sample of a vertical line in a key: upright, next to its text"""
    def create_artists(self, legend, handle, x0, y0, width, height, fontsize, trans):
        sample = Line2D([width - 1.5] * 2, [-.22 * fontsize, .93 * fontsize])
        sample.update_from(handle)
        sample.set_transform(trans)
        return [sample]


@plt.rc_context({"axes.grid": False, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2.2,
                 "ytick.major.size": 2.2, "axes.edgecolor": "0.15", "xtick.color": "0.15", "ytick.color": "0.15",
                 "xtick.labelcolor": "k", "ytick.labelcolor": "k"})
def fig19(path):
    Z, F = np.load(VALUES), np.load(FRESH)
    ep = lambda x: np.maximum(np.asarray(x, float), Z["x0"])                 # the initial network stands at x0 = 10, labelled 0
    corr = lambda who: -F[f"{who}_fwd"]                                      # stored: the regret with being right; here with mistakes
    w, h, X, Y = 107, 74, (14, 150.4, 286.9), (31, 168)                      # panels: size, left and top edges, points
    page = Page(276)
    A = [[page.axes(x, y, w, h) for x in X] for y in Y]
    (acc, prr, grd), (nai, cor, cva) = A                                     # accuracy and dimensionality; below: the mistakes
    dash = (0, (3.2, 1.7))
    passes = dict(color=TRAINED, lw=.8, ls=(0, (1, 1.6)), zorder=1)          # dotted: Fully Trained passes Naive

    def curve(ax, x, y, c, t=None, faint=.32, **kw):
        """every panel alike: the single tests, faint, and their running average (over the episodes t, if x is not the episodes)"""
        pale = 1 - faint * (1 - np.array(to_rgb(c)))
        ax.plot(x, y, color=pale, zorder=1.2, **(dict(lw=.5) if len(x) > 200 else dict(ls="none", marker="o", ms=1.4, mew=0)))
        t, x, y = smooth(x if t is None else t, x, y)
        ax.plot(t if ax is not cva else x, y, **{"color": c, "lw": 1.4, "zorder": 3, **kw})
        return x, y

    def note(ax, s, xy, off, c, xycoords="data", **kw):
        """an observer's name, next to its line or dot"""
        ax.annotate(s, xy, off, xycoords=xycoords, textcoords="offset points", fontsize=PT["key"], color=c if c == "k" else "0.42", **kw)

    span, way = (-.015, .355), {}                                            # the correlation's axis, in (e) and (f)
    for run, c in (("trained", TRAINED), ("echo", ECHO)):
        curve(acc, ep(Z["x"]), Z[f"{run}_acc"], c)
        curve(prr, ep(Z["x"]), Z[f"{run}_pr"], c)
        curve(nai, ep(Z["ckpt"]), 100 * Z[f"{run}_naive"], c)
        curve(grd, ep(Z["ckpt"]), Z[f"{run}_pr_all"], c)
        curve(grd, ep(Z["ckpt"]), Z[f"{run}_pr_rest"], c, color=.62 * np.array(to_rgb(c)), ls=dash, zorder=4)   # (darker: the Echo
        curve(cor, ep(F[f"{run}_x"]), corr(run), c)                                                              # State's two coincide)
        way[run] = curve(cva, F[f"{run}_acc"], corr(run), c, t=ep(F[f"{run}_x"]))

    cross, same = F["trained_x"][np.argmax(F["trained_acc"] > F["acc_naive"])], F["acc_naive"]   # where Fully Trained passes Naive
    a, r = way["trained"]
    i = np.argmax(a >= same)
    lo, hi = np.interp(same, a[i - 1:i + 1], r[i - 1:i + 1]), way["echo"][1][-1]   # (f): there, and the Echo State's last tests (.43)
    for y in ((span[0], lo), (hi, span[1])):                                 # the dotted line, with an arrow in place of its middle
        cva.plot([same, same], y, **passes)
    cva.annotate("", (same, hi), (same, lo), zorder=5, arrowprops=dict(
        arrowstyle="<->,head_length=.16,head_width=.09", mutation_scale=10, lw=.7, color="0.3", shrinkA=1.6, shrinkB=0))
    # its notes: the Echo State's at the end of its curve (equally many mistakes, but more of them at high FR: that is what the
    # higher correlation says), and what the arrow compares
    for s, y, dy, c in (("worse when\nFR is high", hi, .6, tuple(.74 * v for v in to_rgb(ECHO))),
                        ("same accuracy,\ndifferent mistakes", (lo + hi) / 2, -2.6, "0.3")):
        cva.annotate(s, (same, y), (3.4, dy), textcoords="offset points", fontsize=PT["key"], color=c, va="center", linespacing=1.12)

    for c, who, name in (("k", "bayes", "Joint"), (NAIVE, "naive", "Naive")):   # the two observers, named: lines in (a),
        a, r, joint = F[f"acc_{who}"], corr(who), name == "Joint"               # dots in (e), at the end of training, and in (f)
        acc.axhline(a, color=c, lw=.9, ls=dash, zorder=2)
        note(acc, name, (1, a), (-1, 2.4), c, ("axes fraction", "data"), ha="right")
        for ax, x in ((cor, 4e4), (cva, a)):
            ax.plot(x, r, "o", color=c, ms=5, mew=0, zorder=6, clip_on=False)
        note(cor, name, (4e4, r), (2.5, 4.6) if joint else (-4.6, -2.3), c, ha="right")
        note(cva, name, (a, r), (-2.5, 4.6) if joint else (-4.6, -2.3), c, ha="left" if joint else "right")
    prr.axhline(0, color="0.85", lw=.5, zorder=1)
    for ax in (acc, nai, cor, prr, grd):                                     # log training episodes
        ax.set_xscale("log")
        ax.set_xlim(10, 4e4)
        ax.set_xticks([10, 100, 1000, 10000], ["0", "100", "1k", "10k"])
        ax.minorticks_off()
        if ax is not acc:                                                    # (in (a) the curves show it)
            ax.axvline(cross, **passes)

    # the y axes: numbers at the ends of the range only, the label next to the axis between the last two
    for ax, label, lim, ticks in ((acc, "Accuracy", (.07, .84), (.1, .8)), (nai, "%", (0, 52), (0, 50)),
                                  (cor, "Correlation", span, (0, .3)), (cva, "Correlation", span, (0, .3)),
                                  (prr, r"$\Delta$PR", (-15, 50), (-15, 0, 50)), (grd, "PR", (0, 110), (0, 100))):
        ax.set(ylim=lim, ylabel=label)
        ax.set_yticks(ticks, [f"{v:g}".replace("-", "$-$") for v in ticks])
        ax.yaxis.set_label_coords(-(4.4 if label == "%" else 3.4) / w, (sum(ticks[-2:]) / 2 - lim[0]) / (lim[1] - lim[0]))
    nai.yaxis.label.set(rotation=0, ha="right", va="center")
    cva.set(xlim=(.08, .89), xticks=(.2, .4, .6, .8))
    line = lambda c, ls="-", lw=.8: Line2D([], [], color=c, ls=ls, lw=lw, solid_capstyle="butt")
    crossing = line(TRAINED, (0, (1, 1.6)))                                  # one key for all panels
    page.fig.legend([line(TRAINED, lw=1.4), line(ECHO, lw=1.4), crossing], ["Fully Trained", "Echo State", "Fully Trained exceeds Naive"],
                    handler_map={crossing: Upright()}, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1 - 2 / page.H),
                    fontsize=PT["label"], handlelength=1.79, handletextpad=.5, columnspacing=3)
    grd.legend([line("0.2", dash, 1.4), line("0.45", lw=1.4)], [r"$u_T-\mathrm{\mathbb{E}}[u_T|\mathbf{r}]$", "$u_T$"],
               loc="upper left", bbox_to_anchor=(2 / w, .97), handlelength=1.62, handletextpad=.25)   # (it ends before the dotted line)
    titles = (("Final step accuracy", r"PR(RNN)$\,-\,$PR(read-in)", "Removing the shared grid"),
              ("Naive mistakes repeated", "FR predicts mistakes", "Corr. in (e) vs. performance"))
    for i, row in enumerate(A):
        for j, ax in enumerate(row):
            x, y = X[j] + w / 2, Y[i]
            page.text(x, y - 5, titles[i][j], "title")
            page.text(x, y + h + 19, "Episode accuracy" if ax is cva else "Training episodes")
            page.letter(x, y + h + 31, "abcdef"[3 * i + j])
    page.save(path)


def drawn_grid(x):
    """(c)'s curves as drawn in figure_bin/diagnostics_panel_log_forward.svg: {run_pr_all, run_pr_rest: PR at each checkpoint of x}"""
    s = open(os.path.join(BIN, "diagnostics_panel_log_forward.svg")).read()
    s = s[s.index('<g id="axes_5">'):s.index('<g id="axes_6">')]
    ticks = {k: [float(v) for v in re.findall(rf'<g id="{k}tick_\d+">.*?<use [^>]*? {k}="([\d.]+)"', s, re.S)] for k in "xy"}
    px, py = np.polyfit(ticks["x"], [1, 2, 3, 4], 1), np.polyfit(ticks["y"], [0, 50, 100], 1)
    out = {}
    for d, st in re.findall(r'<path d="([^"]*)"[^>]*?style="([^"]*)"', s, re.S):
        q = np.array(re.findall(r"[ML] (-?[\d.]+) (-?[\d.]+)", d), float)
        run = next((r for r, c in (("trained", TRAINED), ("echo", ECHO)) if f"stroke: {c}" in st), None)
        if run and len(q) == len(x):
            assert np.abs(np.polyval(px, q[:, 0]) - np.log10(np.maximum(x, 10))).max() < 1e-4, "not at the checkpoints"
            out[f"{run}_pr_{'rest' if 'dasharray' in st else 'all'}"] = np.polyval(py, q[:, 1]).astype(np.float32)
    assert len(out) == 4, "the drawing in figure_bin is not the one with all checkpoints: git checkout it"
    return out


def collect():
    """learning_dynamics.npz from the two standard runs: their test logs (accuracy, PR), the probe set's Naive errors, the grid's PR"""
    sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), os.path.join(ROOT, "main", "REPLICATION", "claude_plots")]
    import fig_supp_diagnostics as fs
    import supplementary_plotter2 as sp
    import plot_training_dynamics as ptd
    import fig_entanglement_driver as fd
    import td_tt_griddim as tg
    P, ept = ptd.probes(), fs.test_episodes()
    x = ept - ept // 5                                                       # training episodes at each test
    keep = (x == 0) | (x >= 10)
    err = fs.naive_errors(P, ept, ptd)
    out = dict(x=x[keep].astype(np.int32), ckpt=np.asarray(err["trained"][1]).astype(np.int32), x0=10, cross=fd.passes_naive(P))
    for run, agent in zip(("trained", "echo"), sp.diagnostics_runs()):
        out[f"{run}_acc"] = agent.test_acc_through_training[keep, -1].astype(np.float32)
        out[f"{run}_pr"] = sp.pr_gain(agent)[keep].astype(np.float32)
        out[f"{run}_naive"] = err[run][2].astype(np.float32)
    full = [os.path.join(tg.OUT_FULL, f"{run}.npz") for run in ("trained", "echo")]
    if all(os.path.exists(p) and len(np.load(p)["x"]) == len(out["ckpt"]) for p in full):
        for run, p in zip(("trained", "echo"), full):
            out[f"{run}_pr_all"], out[f"{run}_pr_rest"] = (np.load(p)[k].astype(np.float32) for k in ("t30_pr_total", "t30_loo_cell"))
    else:
        out.update(drawn_grid(out["ckpt"]))
    os.makedirs(os.path.dirname(VALUES), exist_ok=True)
    np.savez_compressed(VALUES, **out)
    print(VALUES, f"{os.path.getsize(VALUES) / 1e3:.0f} KB", {k: np.shape(v) for k, v in out.items()})


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--collect" in args:
        collect()
    elif "--check" in args:
        check12()
    else:
        which = [a for a in args if a in ("12", "19")] or ["12", "19"]
        dest = next((a for a in args if a not in ("12", "19")), BIN)
        os.makedirs(dest, exist_ok=True)
        if "12" in which:
            fig12(os.path.join(dest, "calibration_by_tier.pdf"))
        if "19" in which:
            fig19(os.path.join(dest, "learning_dynamics.pdf"))

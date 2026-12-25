"""fig_learn_holdout_heat.png / .pdf: after learning from one FR range only, when does each FR range leave chance?
The FR hold-out runs (fig_learn_holdout.py) as heat maps (John 11-15; redrawn for the camera-ready version 12-24).

Columns: trained on high FR (left), trained on low FR (right); rows: the 2-decade gap (the networks learned only from
updates with FR > 3, or only from FR < .03) and the 1-decade gap (> 1 or < .1). The two networks of a row learn from
the same number of updates at every step of every batch (train_learn_masks.py band modes with their own counts: n(t) =
min(#FR < lo, #FR > hi) of the batch's 8,000 updates at step t, picked at random within the trained range): 7.80% of all
updates for the 2-decade gap, 20.44% for the 1-decade gap (per-batch SD <= .0023). Time-balanced (checked 11-15 from the
sel*.npz 'steps' logs): the two runs of a row saw the same batches (same episode stream) and learned identical counts
at every inference step t of all 53,400 (2-decade) / 30,000 (1-decade) batches, so their learned updates have the same
distribution over t (almost none before t = 3 / t = 2, then ~3-4.5% of them per step). One batch (8,000 trajectories x 30
steps) is one optimizer step; the x axis counts the updates (trajectory x step) whose loss term reached the weights,
summed exactly from the runs' per-batch selection logs (sel_to*.npz, sel.npz), log scale, the four runs' common range.
Heat: accuracy at the last step (T = 30) on the probe set (analysis/probes.npz: 50 test environments x 100 cells x 2
trajectories = 10,000 episodes x 2 variables = 20,000 answers) in bins of the answer's FR at T (forward KL, nats; edges
1e-3, 3e-3, ..., 1e2; 228-4,626 answers per bin; 312 answers below 1e-3 are not drawn, none lie above 1e2), every
checkpoint replayed (fig_learn_holdout.harvest). Drawn smooth: along the updates a running average over the checkpoints
(interpolated in log updates, Gaussian of SD .055 decades), along FR linear between the bins' centres under a Gaussian
of SD .15 decades. Averaged back over the submitted figure's cells (log_cells: 6 per decade of updates, each the mean
over its checkpoints; --numbers uses them) this moves the accuracies by .009 (rms), .05 at most. White: chance (.1) or
below (about a fifth of the cells); darkest blue: .9 (the largest cell is .898).
Red: the trained FR range, on the y axis (numbers, ticks and the frame's line) and shaded over the map (John 12-24;
TINT: the blues inside are a little more purple than the colour bar's). Its name stands above the shading, in white (red
letters are as bright as the blue behind them, bold ones too), a little bolder than the font (thin white strokes look
grey on dark) and on two lines (on one, "Trained on" would stand on light blue). Black, "Leaves chance": the contour at
accuracy .2 = 2 x chance (10 answer options), also marked in the colour bar. Strips: Joint Bayes (left) and Naive Bayes
(right), smoothed along FR in the same way. No panel letters.
NUMBERS (--numbers, 11-15; where the line crosses each bin's centre row, i.e. accuracy first passes .2, interpolated in
log updates between two cell centres; common range 9.8e5-1.0e9 updates):
  trained on high FR, every bin leaves chance within a factor of 2.5: 2-decade 1.3e7 (FR 10-30) to 3.1e7 (FR < .003),
    the trained bins (FR > 3) first (1.3e7) and FR < .03 last (2.7-3.1e7); 1-decade 2.4e7 (FR 3-10) to 4.2e7 (FR < .003).
  trained on low FR, the line climbs one range at a time: 2-decade FR < .03 above chance from the first cell, .03-.1 at
    2.8e6, .1-.3 5.1e6, .3-1 1.2e7, 1-3 3.0e7, 3-10 5.5e8, never above 10 (FR 10-30 ends at .125, 30-100 at .022);
    1-decade FR < .01 from the first cell, .01-.03 2.0e6, .03-.1 4.5e6, .1-.3 7.4e6, .3-1 1.7e7, 1-3 3.4e7, 3-10 1.3e8,
    10-30 4.1e8, never above 30 (ends at .089).
  end accuracy (last cell) on the other side: trained high -> FR < .03 .865 / .780 / .757 (2-decade; Joint .890 / .868 /
    .808), trained low -> FR > 3 .280 / .125 / .022 (Naive .029 / .015 / .019).
Layout (John 12-24): 396 x 233 pt, the paper's text width, no scaling; ticks and keys 7 pt, labels 8, titles 9, Computer
Modern; "FR" stands in place of the middle tick numbers; no "2-decade gap" / "1-decade gap" (the caption names the rows);
x label "Training steps" (John 11-15, after "Weight updates" and "Trained trajectory steps": the simplest; the caption
defines them as the trajectory steps trained on, one optimizer step per batch of 8,000 x 30, so they are not read as
optimizer steps). PDF: shapes and embedded fonts (Type 42) only, sharp at every zoom.
usage: python fig_learn_holdout_heat.py [--recompute] [--numbers]"""
import os
import sys
import glob
import numpy as np

ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))   # this checkout (12-17: was the desktop's)
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), os.path.join(ROOT, "main", "REPLICATION", "claude_plots")]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import matplotlib.pyplot as plt                                                   # noqa: E402
import contourpy                                                                  # noqa: E402
from matplotlib.collections import PolyCollection                                 # noqa: E402
from matplotlib.colors import LinearSegmentedColormap                             # noqa: E402
from matplotlib.patches import PathPatch, Rectangle                               # noqa: E402
from matplotlib.path import Path                                                  # noqa: E402
from matplotlib.patheffects import withStroke                                       # noqa: E402
from main.utils import fig_path                                                   # noqa: E402
import fig_learn_holdout as h                                                     # noqa: E402

PRIM = os.path.join(h.OUT, "heat_primitives.npz")
EDGES = np.array([1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100])        # FR_T bins (nats)
BANDS = ((.03, 3), (.1, 1))                                                       # (lo, hi): the 2- and 1-decade gaps
COLT = ["2-decade gap", "1-decade gap"]
SIDES = ("hi", "lo")                                                              # trained on high / low FR
UPD = 8000 * h.T                                                                  # updates per batch (8,000 x 30)
CHANCE = .1                                                                       # 10 answer options
LEVEL = 2 * CHANCE                                                                # "Leaves chance"
PER = 6                                                                           # cells per decade of updates (--numbers)
SD_U, SD_FR = .055, .15                                                           # smoothing (SD, decades of updates / FR)
DARK = .9                                                                         # accuracy of the darkest blue
BLUES = LinearSegmentedColormap.from_list("white_blue", ["#ffffff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6", "#4292c6",
                                                         "#2171b5", "#08519c", "#08306b"])
RED = "#d62728"
TINT = .15                                                                        # how strongly the red shades the trained range
NAMES = {"hi": ("Trained on high FR", "Slow to learn, quick to generalize", "jb", "Joint"),
         "lo": ("Trained on low FR", "Quick to learn, slow to generalize", "nb", "Naive")}
W, DPI = 396., 400                                                                # page width (pt); the png's resolution
FS = dict(title=9, label=8, tick=7, key=7)                                        # type sizes (pt)


def run_dir(run):
    return os.path.join(h.TD, f"learnmask_{run}_s20261029")


def learned_share(run):
    """the learned share of every training batch, in order: the continuation segments (sel_to<raw>.npz, oldest first)
    then sel.npz; column 0 of a row is the blocked share of that batch"""
    segs = sorted(glob.glob(os.path.join(run_dir(run), "sel_to*.npz")),
                  key=lambda f: int(os.path.basename(f)[6:-4])) + [os.path.join(run_dir(run), "sel.npz")]
    return np.concatenate([1 - np.load(f)["sel"][:, 0] for f in segs])


def primitives(recompute=False):
    """per run: the replayed checkpoints' training episodes t, the updates learned from u (exact cumulative count), the
    accuracy at T in every FR bin (bins, checkpoints); Joint / Naive Bayes per bin; answers per bin (cached in PRIM)"""
    if os.path.exists(PRIM) and not recompute:
        z = np.load(PRIM)
        return {k: z[k] for k in z.files}
    pr = np.load(os.path.join(h.AN, "probes.npz"))
    lj, ln, r = pr["log_jb"], pr["log_nb"], pr["r"]
    fr = h.flp.forward_fr(lj, ln)[:, -1].ravel()                                  # (n x 2,): FR at T, both variables
    okb, okn = (lj[:, -1].argmax(-1) == r).ravel(), (ln[:, -1].argmax(-1) == r).ravel()
    inb = [(fr >= a) & (fr < b) for a, b in zip(EDGES[:-1], EDGES[1:])]
    P = dict(edges=EDGES, bands=np.array(BANDS), n=np.array([b.sum() for b in inb]),
             jb=np.array([okb[b].mean() for b in inb]), nb=np.array([okn[b].mean() for b in inb]),
             n_below=np.array((fr < EDGES[0]).sum()), n_above=np.array((fr >= EDGES[-1]).sum()))
    for bi, (lo, hi) in enumerate(BANDS):
        for side in SIDES:
            run = h.band_name(side, lo, hi)
            raws = sorted(int(os.path.basename(f)[len(run) + 1:-4]) for f in glob.glob(os.path.join(h.OUT, f"{run}_*.npz"))
                          if os.path.basename(f)[len(run) + 1:-4].isdigit())
            sh = learned_share(run)
            cum = np.concatenate([[0.], np.cumsum(sh)])
            t = np.array([h.train_x(raw) for raw in raws])
            assert t[-1] <= len(sh), f"{run}: selection log shorter than the checkpoints"
            P[f"t_{bi}_{side}"], P[f"u_{bi}_{side}"] = t, cum[t] * UPD
            P[f"share_{bi}_{side}"] = np.array([sh.mean(), sh.std()])
            P[f"acc_{bi}_{side}"] = np.array([[(np.load(h.cache(run, raw))["ans"][:, -1] == r).ravel()[b].mean()
                                               for b in inb] for raw in raws]).T
    np.savez(PRIM[:-4] + ".tmp.npz", **P)
    os.replace(PRIM[:-4] + ".tmp.npz", PRIM)
    return P


def x_range(P):
    """the four runs' common range of updates: the latest first nonzero checkpoint, the earliest last one"""
    xs = max(P[f"u_{b}_{s}"][P[f"u_{b}_{s}"] > 0][0] for b in range(len(BANDS)) for s in SIDES)
    xe = min(P[f"u_{b}_{s}"][-1] for b in range(len(BANDS)) for s in SIDES)
    return xs, xe


def log_cells(X, acc, xs, xe):
    """cells of PER per decade on the lattice 10^(k / PER); a lattice bin without a checkpoint merges into the next one;
    the first / last cell stretched to the common range; a cell = the mean of its checkpoints"""
    keep = (X >= xs * (1 - 1e-9)) & (X <= xe * (1 + 1e-9))
    X, acc = X[keep], acc[:, keep]
    e = 10 ** np.arange(np.floor(np.log10(X[0]) * PER) / PER, np.log10(X[-1]) + 1 / PER + 1e-9, 1 / PER)
    k = np.clip(np.searchsorted(e, X, side="right") - 1, 0, len(e) - 2)
    K = np.unique(k)
    edges = np.concatenate([[e[K[0]]], e[K + 1]])
    edges[0], edges[-1] = xs, xe
    return edges, np.array([[row[k == kk].mean() for kk in K] for row in acc])


def crossings(xe, cell):
    """per FR bin: where accuracy first passes LEVEL going up, interpolated in log updates between cell centres (the
    contour's crossing of the bin's centre row); 0 = above from the first cell, nan = never"""
    lx = np.log10(np.sqrt(xe[:-1] * xe[1:]))
    out = []
    for v in cell:
        if v[0] >= LEVEL:
            out.append(0.)
            continue
        k = np.flatnonzero((v[:-1] < LEVEL) & (v[1:] >= LEVEL))
        out.append(np.nan if not len(k) else 10 ** (lx[k[0]] + (LEVEL - v[k[0]]) / (v[k[0] + 1] - v[k[0]])
                                                     * (lx[k[0] + 1] - lx[k[0]])))
    return np.array(out)


def numbers(P):
    xs, xe_ = x_range(P)
    print(f"common range of updates learned from: {xs:.4g} .. {xe_:.4g}; answers per bin {P['n'].tolist()}, "
          f"below 1e-3 {int(P['n_below'])}, above 1e2 {int(P['n_above'])}")
    print("Joint per bin", np.round(P["jb"], 3).tolist(), "\nNaive per bin", np.round(P["nb"], 3).tolist())
    for bi in range(len(BANDS)):
        for side in SIDES:
            m, sd = P[f"share_{bi}_{side}"]
            xe, cell = log_cells(P[f"u_{bi}_{side}"], P[f"acc_{bi}_{side}"], xs, xe_)
            c = crossings(xe, cell)
            print(f"{COLT[bi]}, trained {side} (learned share {m:.4f}, per-batch SD {sd:.4f}; {cell.shape[1]} cells): "
                  "accuracy passes .2 at (updates; 0 = from the first cell, nan = never), end accuracy:")
            for k in range(len(c)):
                print(f"   FR [{EDGES[k]:g}, {EDGES[k + 1]:g}): {c[k]:9.3g}   end {cell[k, -1]:.3f}")


def color(acc):
    """white at chance or below, darkest at DARK"""
    return BLUES(np.clip((np.asarray(acc) - CHANCE) / (DARK - CHANCE), 0, 1))


def gauss(v, step, sd):
    """the rows of v, a value every step, under a Gaussian of SD sd; their ends continued"""
    n = int(np.ceil(4 * sd / step - 1e-9))
    k = np.exp(-.5 * (np.arange(-n, n + 1) * step / sd) ** 2)
    return np.array([np.convolve(np.pad(q, n, mode="edge"), k / k.sum(), "valid") for q in v])


def along_updates(u, acc, a=6., b=9., n=160, step=.005):
    """accuracy (bins, checkpoints) -> the edges of n columns from 10^a to 10^b (log10) and the running average there"""
    g = np.arange(a - 4 * SD_U, b + 4 * SD_U + step / 2, step)
    v = gauss([np.interp(g, np.log10(u[u > 0]), q[u > 0]) for q in acc], step, SD_U)
    e = np.linspace(a, b, n + 1)
    return e, np.array([np.interp((e[1:] + e[:-1]) / 2, g, q) for q in v])


def along_fr(acc, n=60):
    """accuracy (bins, columns) -> the edges of n rows (log10 FR) and the accuracy there"""
    b = np.log10(EDGES)
    e = np.linspace(b[0], b[-1], n + 1)
    v = [np.interp((e[1:] + e[:-1]) / 2, (b[1:] + b[:-1]) / 2, q) for q in acc.T]
    return e, gauss(v, (b[-1] - b[0]) / n, SD_FR).T


def contours(ex, ey, v):
    """contours through the cells' centres, the grid padded to the frame with the edge cells"""
    x, y = (np.r_[e[0], (e[1:] + e[:-1]) / 2, e[-1]] for e in (ex, ey))
    return contourpy.contour_generator(x, y, np.pad(v, 1, mode="edge"), fill_type="OuterCode")


def figure(P, path=None):
    plt.rcdefaults()                                                              # (not left to matplotlibrc)
    plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.linewidth": .6, "pdf.fonttype": 42, "path.simplify": False, "text.hinting": "no_hinting"})
    X0, XE, SG, SW, CG = 20., W - .6, 3.5, 10., 18.       # pt: the maps' left end, the strips' right end; a strip's gap and
    Y0, HM, RG, BAR, HB = 27., 70., 13., 33., 8.          # width; between the columns | the first map's top, a map's height;
    WM = (XE - X0 - 2 * (SG + SW) - CG) / 2               # between the rows; from the last map down to the bar, its height
    low = Y0 + 2 * HM + RG
    H = low + BAR + HB + 12
    fig = plt.figure(figsize=(W / 72, H / 72))

    def axes(x, y, w, h_):
        ax = fig.add_axes([x / W, 1 - (y + h_) / H, w / W, h_ / H])
        ax.tick_params(length=2.6, width=.6, pad=2, labelsize=FS["tick"])
        return ax

    def text(x, y, s, size, ha="center", va="baseline", **k):
        fig.text(x / W, 1 - y / H, s, fontsize=FS[size], ha=ha, va=va, **k)

    for c, side in enumerate(SIDES):
        x = X0 + c * (WM + SG + SW + CG)
        title, message, bayes, name = NAMES[side]
        text(x + WM / 2, 8.5, title, "title", color=RED)
        text(x + WM / 2, 19.2, message, "label", color="0.25")
        text(x + WM + SG + SW + .3, 19.2, name, "key", ha="right")
        text(x + WM / 2, low + 19, "Training steps", "label")
        for r, (lo, hi) in enumerate(BANDS):
            y = Y0 + r * (HM + RG)
            ax = axes(x, y, WM, HM)                                               # in decades: log10 updates, log10 FR
            ax.set(xlim=(6, 9), ylim=(-3, 2), xticks=range(6, 10), yticks=range(-3, 3))
            ax.set_xticklabels([f"$10^{k}$" if r else "" for k in range(6, 10)])
            ax.set_yticklabels(["" if c or k in (-1, 0) else f"$10^{{{k}}}$" for k in range(-3, 3)])
            if c == 0:
                text(X0 - 11.2, y + HM / 2, "FR", "label", va="center", rotation=90)
            ex, v = along_updates(P[f"u_{r}_{side}"], P[f"acc_{r}_{side}"])
            ey, v = along_fr(v)
            C = contours(ex, ey, v)
            lev = np.r_[-1, np.linspace(CHANCE, DARK, 161), 1]                    # filled every .005; each band reaches up to
            for k, (a, b) in enumerate(zip(lev[:-1], lev[1:])):                   # the top, the next is painted over it: no seams
                for p, q in zip(*C.filled(a, 9)):
                    ax.add_patch(PathPatch(Path(p, q), fc=color((a + b) / 2), ec="none", lw=0, zorder=1 + k / 1e4))
            line = C.lines(LEVEL)
            for q in line:
                ax.plot(*q.T, color="k", lw=1.7, solid_capstyle="round", zorder=5)
            a, b = (np.log10(hi), 2) if side == "hi" else (-3, np.log10(lo))
            ax.add_patch(Rectangle((6, a), 3, b - a, fc=RED, alpha=TINT, lw=0, zorder=2))
            for k, t in zip(ax.get_yticks(), ax.yaxis.get_major_ticks()):         # in red on the y axis: numbers, ticks
                if a <= k <= b:                                                   # and, up to the corner, the frame's line
                    t.tick1line.set_markeredgecolor(RED)
                    t.label1.set_color(RED)
            ax.spines["left"].set_bounds(*((-3, a) if side == "hi" else (b, 2)))
            ax.plot([6, 6], (a, b + .3 / HM * 5) if side == "hi" else (a - .3 / HM * 5, b), color=RED, lw=.6,
                    solid_capstyle="butt", clip_on=False, zorder=6)
            limit = rf"FR$\,{{>}}\,{hi:g}$" if side == "hi" else rf"FR$\,{{<}}\,{lo:g}$"
            for s, up in (("Trained on", 1.5), (limit, -7)):                      # pt above the range's middle
                ax.text(9 - 5.1 / WM * 3, (a + b) / 2 + up / HM * 5, s, color="w", fontsize=FS["label"], ha="right",
                        va="baseline", zorder=7, path_effects=[withStroke(linewidth=.2, foreground="w")])
            if r == c == 0:                                                       # the line's name, 4.5 pt left of it
                q = max(line, key=len)
                q = q[np.argsort(q[:, 1])]
                ax.text(np.interp(-1.42, q[:, 1], q[:, 0]) - 4.5 / WM * 3, -1.55, "Leaves chance", fontsize=FS["key"],
                        ha="right", va="baseline", zorder=7)
            sx = axes(x + WM + SG, y, SW, HM)
            e, v = along_fr(P[bayes][:, None], 240)
            sx.add_collection(PolyCollection([[(0, k), (1, k), (1, 2), (0, 2)] for k in e[:-1]], facecolors=color(v[:, 0]),
                                             edgecolors="none"), autolim=False)
            sx.set(xlim=(0, 1), ylim=(-3, 2), xticks=[], yticks=[])
    bx = axes(X0, low + BAR, XE - X0, HB)
    v = np.linspace(CHANCE, DARK, 321)
    bx.add_collection(PolyCollection([[(k, 0), (DARK, 0), (DARK, 1), (k, 1)] for k in v[:-1]],
                                     facecolors=color((v[1:] + v[:-1]) / 2), edgecolors="none"), autolim=False)
    bx.set(xlim=(CHANCE, DARK), ylim=(0, 1), yticks=[], xticks=[.1, .2, .4, .6, .8, .9], xticklabels=[])
    bx.plot([LEVEL] * 2, [-1.8 / HB, 1 + 1.8 / HB], color="k", lw=1.7, solid_capstyle="butt", clip_on=False, zorder=8)
    at = lambda q: X0 + (q - CHANCE) / (DARK - CHANCE) * (XE - X0)                # noqa: E731
    text(at(LEVEL) + 1, low + BAR - 3.8, "Leaves chance", "key", ha="right")
    for q in (.1, .2, .4, .6, .8):
        text(at(q), low + BAR + HB + 10.2, f"{q:g}", "tick")
    text(at(.9) + .3, low + BAR + HB + 10.2, "0.9", "tick", ha="right")
    text(at(.5), low + BAR + HB + 10.2, "Accuracy", "label")
    path = path or fig_path("fig_learn_holdout_heat.png")
    fig.savefig(path, dpi=DPI)
    fig.savefig(path[:-4] + ".pdf")
    print("saved", path, "and .pdf", "(%.0f x %.0f pt)" % (W, H))
    return fig


if __name__ == "__main__":
    P = primitives(recompute="--recompute" in sys.argv)
    if "--numbers" in sys.argv:
        numbers(P)
    plt.close(figure(P))

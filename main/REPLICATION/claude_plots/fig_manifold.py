"""The paper's Figure 21 on two pages, "Compositionality of a representation is trivial where Factorization Regret is low", drawn from data
at its print size: 396 pt (5.5 in) wide, every size below in points on paper.
  page 1: (a) schematic, (b) evolution of the marginal beliefs, (c) the belief manifolds of five example environments
  page 2: (d) the belief manifolds of the 50 probe environments overlaid, (e) their average
Data: fig21_data.npz, next to this script or, in the repository, where fig_manifold_data.py leaves it (main/DATA/experimental/fig_manifold,
or $FIG_MANIFOLD_CACHE); that script computes everything in it from the probe set and the two networks, and says how the submitted figure was
made. Places are in the submitted drawing's points (y up).
  (b) particles: random episodes; curves: each realization's belief averaged over 2,000 observation sequences (not single trials)
  (c)-(e) T = 30: vertices = posterior means averaged over the 24 streams of a joint realization; colour = Factorization Regret
      KL(Joint || Naive), the paper's forward form (the submitted panels still had an older symmetric one), summed over the two variables
      (John 11-10: "keep the sum of both, just note in the code that we are doing this"), an edge's = the mean of its two vertices; red in
      (e): the share of the 50 environments whose grid is folded over there (each grid cell as two triangles; opacity .85 x share)
John 12-22: "lets try making panel a a full row again. Panel b a full row (and maybe slightly thicker scatter points?)"; "make sure to use the
same environments as the submitted version. I meant to borrow the style and polish"; "make the factorization regret calculation the same as
the rest of the places, but i dont like how the gray at the center looks. Can you please adjust the vmin/vmax so we can get as close to the
colors seen in the submitted version?" (NORM, manifold); "the original order of c,d,e so that the environment specific grids stay on the first
page?"; "more spacing between the rows, especially to give the (a), (b), (c) etc some room to breathe", (c)'s title and key back on top; (a) beside
(b) again, as submitted: "I think I like this version the most, although i dont like all of the empty space in between the rows of b, and how
the trajecotries in a is taking up so much more space then the grid"; "We can have the caption fully start on the next page"; "Maybe we put
the T = 1, 30 below the grids in panel b?"; "make sure that everything is high quality". Everything is drawn as shapes: the files hold no
picture, so they are sharp at every zoom. Both pages share frames, colour bar, type and notation; the agents keep the paper's names.
John 12-24: "we have some extra space below to fill, I'd like to avoid having text between the 2 parts of the figure. Maybe we can move panel
c's Factorization regret Cbar to underneath it? That way we can also make the grids of panel c bigger"; "write "at T = 30" in the title";
"have the cbar span the full width of the figure, and push the cbar title up into the cbar ticks"; "in panel b, add the T = 1, T = 30 to the
top row as well"; "move some of the space in between the columns of panel b, into the space in between panel a and panel b"; "Belief
geometry"; "sets of Z"; "remove the t = 1 and t = 30 from panel a and just write "Time""; "add a bit more space between panels a and b". 12-25: "maybe for the
hollow scatters we could try a light gray (instead of black) or a version with no marker?": (a)'s zeros are small light grey dots. (c) is as wide as the page, and page 1 is high enough to stand alone on its page: with [!t] LaTeX puts no line of text below a
figure of 612 to 628 pt (tested; a higher one it moves to the end of the paper, unless the placement is [!tp]: then up to 648 pt, the
text's height).
usage: python fig_manifold.py [OUTDIR] [1|2|12: the page(s) to draw]
  -> supp_manifold_light_p1.pdf, supp_manifold_light_p2.pdf (numpy, matplotlib 3.10; about 40 s). OUTDIR: the data's folder if that is this
     script's own, else main/REPLICATION/figure_bin"""
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import PathPatch
from matplotlib.path import Path

logging.getLogger("fontTools").setLevel(logging.ERROR)         # (it remarks on the time stamps of matplotlib's own fonts)
HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.dirname(os.path.dirname(HERE))                   # in the repository: main/
DATA = next((p for p in (os.path.join(d, "fig21_data.npz") for d in (HERE, os.environ.get("FIG_MANIFOLD_CACHE") or
                         os.path.join(MAIN, "DATA", "experimental", "fig_manifold"))) if os.path.exists(p)), None)
if DATA is None:
    sys.exit("fig21_data.npz not found: run fig_manifold_data.py first")
D = np.load(DATA)
W = 396.                                                      # the text width, points
FS = dict(title=9, name=9, env=8.6, key=8.3, label=8, letter=9.8)   # type sizes, points
AGENTS = (("J", "Joint", "k"), ("T", "Trained", "#1f77b4"), ("N", "Naive", "0.5"), ("E", "Echo", "#ff7f0e"))
SHAPES = dict(circle="o", square="s", triangle="^", star="*")
REALIZED = dict(circle=(0, 1), square=(9, 5), triangle=(0, 9), star=(9, 0))   # (a)'s four worlds (r_g, r_c)
FR_CMAP = LinearSegmentedColormap.from_list("fr", ["#bdbdbd", "#fdbb84", "#e34a33", "#7f0000"])
NORM = LogNorm(.35, 17.5)                                     # the submitted panels' .5 to 25, x .7: it gives the forward regret the colours the
#                                                               symmetric one had there (found by comparing edges and rendered panels)
RED = (196 / 255, 0, 26 / 255)
R = 10
EXAMPLES = (10, 23, 43, 45, 48)                               # (c)'s Env A to E: the submitted figure's five, in its order
DOT = .3                                                      # (b)'s particles: width, points (.125 as submitted and printed; John 12-22:
#                                                               "maybe slightly thicker scatter points?")
DA, DB = round(DOT / 2, 2), round(DOT / 2 * .39, 2)           # each drawn as an octagon with corners at (DA, DB), (DB, DA), ...
MARK, STAR = 7.8, 1.35                                        # (b)'s white markers, points; a star relative to the others
DROP, ROW = 14.2, 19.                                         # from a panel down to its letter's line; from there to the next panel
TIME = dict(t1="$t = 1$", T30=r"$T\,=30$")                    # (mathtext sets the = against the T without the thin space)
PALETTE = D["palette"]                                        # the 100 joint realizations' colours (fig1.py's bivariate), 10 r_g + r_c
LATTICE = dict(color="0.75", lw=.57, ls=(0, (1, 1.6)), dash_capstyle="butt", zorder=0)
plt.rcParams.update({"font.family": "cmr10", "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
                     "pdf.fonttype": 42, "path.simplify": False, "pdf.compression": 9, "axes.linewidth": .6,
                     "figure.dpi": 200, "text.hinting": "no_hinting"})      # (text is measured with these: not left to matplotlibrc)


class Page:
    """a page of the figure: axes and text placed in points from its top left corner"""
    def __init__(self, H):
        self.H, self.fig = H, plt.figure(figsize=(W / 72, H / 72))

    def ax(self, x, y, w, h, **k):
        return self.fig.add_axes([x / W, 1 - (y + h) / self.H, w / W, h / self.H], **k)

    def sheet(self):
        """an axis over the whole page, in points from its top left corner"""
        if not hasattr(self, "_sheet"):
            self._sheet = self.ax(0, 0, W, self.H, zorder=3)
            self._sheet.set(xlim=(0, W), ylim=(self.H, 0))
            self._sheet.axis("off")
        return self._sheet

    def ground(self):
        """the same, below everything else"""
        if not hasattr(self, "_ground"):
            self._ground = self.ax(0, 0, W, self.H, zorder=-1)
            self._ground.set(xlim=(0, W), ylim=(self.H, 0))
            self._ground.axis("off")
        return self._ground

    def text(self, x, y, s, size="label", va="baseline", ha="center", **k):
        size = FS.get(size, size)
        if "$" in s and va == "baseline":                      # matplotlib rounds a formula's height up to whole points and draws it that
            y += MathTextParser("path").parse(s, 72, FontProperties(size=size)).glyphs[0][4]        # much too high (up to 1 pt)
        return self.fig.text(x / W, 1 - y / self.H, s, fontsize=size, ha=ha, va=va, **k)


def edges():
    idx = np.arange(R * R).reshape(R, R)
    return np.array([(idx[a, b], idx[a + da, b + db]) for a in range(R) for b in range(R) for da, db in ((1, 0), (0, 1))
                     if a + da < R and b + db < R])


ED = edges()


def edge_fr(f):
    return (f[..., ED[:, 0]] + f[..., ED[:, 1]]) / 2


def frame(ax, lattice=True, lw=1.05):
    """a manifold's cell: light frame, dotted true lattice"""
    if lattice:
        for v in range(R):
            ax.plot([v, v], [0, R - 1], **LATTICE)
            ax.plot([0, R - 1], [v, v], **LATTICE)
    ax.set(xlim=(-.75, R - .25), ylim=(-.75, R - .25), xticks=[], yticks=[])
    for sp in ax.spines.values():
        sp.set(edgecolor="0.75", linewidth=lw)


def colorbar(page, x, y, w, h):
    """the regret's colour bar as in John's panel: pointed ends, short ticks. Under (c) it lies, its ticks below it; beside (d) it stands, its
    ticks on the right, its label read downwards. The label stands between the tick labels, as submitted"""
    flat = w > h
    cb = page.fig.colorbar(plt.cm.ScalarMappable(NORM, FR_CMAP), cax=page.ax(x, y, w, h), ticks=(1, 10), extend="both", extendfrac=9 / w if flat else .05,
                           orientation="horizontal" if flat else "vertical")
    axis = cb.ax.xaxis if flat else cb.ax.yaxis
    axis.set_major_formatter(mticker.LogFormatterMathtext())
    axis.set_minor_locator(mticker.FixedLocator([.4, .5, .6, .7, .8, .9, *range(2, 10)]))
    axis.set_minor_formatter(mticker.NullFormatter())
    cb.ax.tick_params(which="major", labelsize=FS["key"], length=2.4, width=.55, pad=2.2 if flat else 3.3)
    cb.ax.tick_params(which="minor", length=1.5, width=.45)
    cb.outline.set_linewidth(.5)
    cb.solids.remove()                                         # its fill, a picture in matplotlib: 256 shapes instead, each from where its
    v = NORM.vmax                                              # colour begins to the bar's end, under all later ones (no seams)
    cb.ax.add_collection(PolyCollection([[(u, 0), (v, 0), (v, 1), (u, 1)] if flat else [(0, u), (1, u), (1, v), (0, v)] for u in
                                         NORM.vmin * (v / NORM.vmin) ** (np.arange(256) / 256)], facecolors=FR_CMAP(np.arange(256)),
                                        edgecolors="none"), autolim=False)
    if flat:
        page.text(x + w / 2, y + h + 11.1, "Factorization Regret", "title")
        return
    u = (.05 + float(NORM(10 ** .5))) / 1.1                    # from its bottom, as a part of its height (each pointed end: .05 of the scale)
    page.text(x + w + 8.6, y + (1 - u) * h, "Factorization Regret", "title", va="center", rotation=270)


def manifold(ax, pos, fr, lw, **k):
    """a manifold's edges coloured by the regret, drawn from the lowest to the highest, as in the submitted figure"""
    o = np.argsort(fr, kind="stable")
    ax.add_collection(LineCollection(pos[o], colors=FR_CMAP(NORM(fr[o])), linewidths=lw, capstyle="round", zorder=3, **k))


# ---------------------------------------------------------------- (a)
def realizations(page, x, y, G, ms=7.4):
    """the 100 joint realizations, G points wide, the four example worlds marked; returns the line of its axis labels"""
    page.text(x + G / 2, y + 8, r"Realizations $\mathbf{r} = (r_g, r_c)$", "title")
    y += 15
    ax = page.ax(x, y, G, G)
    cells = [(g, c, min(g + .8, 9.5), min(c + .8, 9.5)) for c in range(R) for g in range(R)]     # (each reaches under the next: no seams)
    ax.add_collection(PolyCollection([[(g - .5, c - .5), (u, c - .5), (u, v), (g - .5, v)] for g, c, u, v in cells], edgecolors="none",
                                     facecolors=[PALETTE[R * g + c] for g, c, *_ in cells], zorder=0))
    ax.set(xlim=(-.5, 9.5), ylim=(-.5, 9.5), xticks=[0, 9], yticks=[0, 9], xticklabels=[], yticklabels=[])
    ax.tick_params(length=2.2, width=.6)
    for k, v in SHAPES.items():
        ax.plot(*REALIZED[k], v, ms=ms * (STAR if k == "star" else 1), mfc="w", mec="k", mew=.8, clip_on=False, zorder=5)
    y += G + 10.2
    for v in (0, 9):
        page.text(x + G * (v + .5) / 10, y, str(v), "label")
        page.text(x - 4, y - 7.6 - G * (v + .5) / 10, str(v), "label", ha="right")
    page.text(x + G / 2, y, "$r_g$", "title")
    page.text(x - 3.2, y - 8.6 - G / 2, "$r_c$", "title", ha="right")
    return y


def observations(page, k, xm, xs, xe, y, dy, d, d0, ms):
    """what world k generates: a row per observable (dy apart, the first centred on y), a column per step t = 1 to 30 (xs to xe); its marker at xm.
    Black dots: 1, smaller light grey ones: 0"""
    o, on = page.sheet(), D["obs"][list(D["obs_order"]).index(k)]   # the submitted figure's sequences
    X, Y = np.meshgrid(np.linspace(xs, xe, 30), y + np.arange(5) * dy)
    for sel, size, c in ((on, d, "k"), (~on, d0, "0.75")):
        o.plot(X[sel], Y[sel], "o", ms=size, mfc=c, mew=0, clip_on=False)
    o.plot(xm, y + 2 * dy, SHAPES[k], ms=ms * (STAR if k == "star" else 1), mfc="w", mec="k", mew=.8, clip_on=False)


def panel_a(page, y, x=13., G=74., dy=2.15, d=1.8, d0=1.2, gap=4.6):
    """the realizations above the observations, as submitted; the observations as wide as the grid and lower than it. Returns the line of
    "Time" and its centre"""
    line = realizations(page, x, y, G) + 13.2
    page.text(x + G / 2, line, r"Observations $\mathbf{o}_{1\!:\!T}$", "title")
    y = line + 6.6
    for k in ("triangle", "square", "circle", "star"):         # (the caption's order)
        observations(page, k, 4.8, x + d / 2, x + G - d / 2, y + d / 2, dy, d, d0, 6.6)
        y += 4 * dy + d + gap
    y += 13.2 - gap
    time_arrow(page, x + .5, x + G - 1, y)
    return y, x + G / 2


def time_arrow(page, x0, x1, y):
    """a line along the observations that grows thicker and darker as (b)'s trajectories do, "Time" below it"""
    page.text((x0 + x1) / 2, y, "Time", "label", color="0.3")
    ax = page.ax(0, y - 12.9, W, 8)
    ax.set(xlim=(0, W), ylim=(-4, 4))
    ax.axis("off")
    x, u = np.linspace(x0, x1, 121), np.linspace(0, 1, 121)
    h, c = (.7 + 1.3 * u) / 2, .55 * (1 - u)                   # half width, grey: filled pieces, so no viewer rounds the width
    for i in (0, 120):
        ax.plot(x[i], 0, "o", ms=2 * h[i], mfc=str(c[i]), mew=0)
    ax.add_collection(PolyCollection([[(x[i], -h[i]), (x[j], -h[j]), (x[j], h[j]), (x[i], h[i])] for i in range(120) for j in (min(i + 2, 120),)],
                                     facecolors=[str(v) for v in c[:-1]], edgecolors="none"))   # each reaches under the next: no seams


# ---------------------------------------------------------------- (b)
def panel_b(page, x, line, times, scale=.702):
    """the four agents' beliefs at t = 1 and T = 30 (particles) and four realizations' mean beliefs between them, from x to the page's right edge: the upper
    row's names on line, the two times below each row, the lower ones on the line times, (a)'s. All blocks at one scale (1: 1.506 x the
    submitted print); what the width leaves is the space between the two columns"""
    cloud = {(g, t): D[f"{g}_{t}_xy"] for g, *_ in AGENTS for t in TIME}
    left = [min(cloud[g, "t1"][:, 0].min() for g in col) for col in ("JN", "TE")]             # where the two columns start (submitted points)
    wide = max(cloud[g, "T30"][:, 0].max() for g in "JN") - left[0]
    star = max(D[g + "_true"][3, 0] for g in "TE") - left[1]   # to the star's centre; its tip is .4755 of its size further right
    s = scale * .4771                                          # printed points per submitted-figure point
    x0 = (x, W - (.4755 * STAR + .07) * MARK - star * s)
    for r, row in enumerate(("JT", "NE")):
        top, bot = (f(f(cloud[g, "T30"][:, 1]) for g in row) for f in (max, min))
        y = times - 9. - (top - bot) * s if r else line + 7.4
        for c, g in enumerate(row):
            name, col = next((n, k) for a, n, k in AGENTS if a == g)
            ax = page.ax(x0[c], y, wide * s, (top - bot) * s)
            ax.set(xlim=(left[c], left[c] + wide), ylim=(bot, top))
            ax.axis("off")
            for t in TIME:
                q = cloud[g, t]
                particles(page.ground(), np.c_[x0[c] + (q[:, 0] - left[c]) * s, y + (top - q[:, 1]) * s], D[f"{g}_{t}_cell"])
            block(ax, g, s)
            mid = [x0[c] + ((q.min() + q.max()) / 2 - left[c]) * s for q in (cloud[g, t][:, 0] for t in TIME)]       # the two clouds' middles
            page.text(sum(mid) / 2, y - 7.4, name, "name", color=col)
            for m, t in zip(mid, TIME.values()):
                page.text(m, y + (top - bot) * s + 9., t, "label", color="0.3")


class Canvas:
    """a grid of squares, unit points wide, on which dots are painted over each other: octagons |x|, |y| < a, |x| + |y| < c about their centres"""
    def __init__(self, xy, unit, a, c):
        q, m = np.rint((xy - xy.min(0)) / unit).astype(int) + 25, np.arange(-20, 20)
        u, v = (k.ravel() for k in np.meshgrid(m, m))
        r, t = abs(u + .5) * unit, abs(v + .5) * unit           # a square belongs to a dot if its middle does
        on, wide = (r < a) & (t < a) & (r + t < c), q[:, 0].max() + 25
        self.at, self.dot = q[:, 1] * wide + q[:, 0], (v * wide + u)[on]
        self.top = np.empty((q[:, 1].max() + 25) * wide, np.int32)

    def paint(self, dots):                                     # each square keeps the last dot painted on it
        for i in np.array_split(dots, len(dots) // 4000 + 1):
            self.top[(self.at[i, None] + self.dot).ravel()] = np.repeat(i, len(self.dot))

    def shows(self, dots, how):                                # how = np.any: is anything of a dot to be seen?  np.all: all of it?
        return np.concatenate([how(self.top[self.at[i, None] + self.dot] == i[:, None], axis=1)
                               for i in np.array_split(dots, len(dots) // 4000 + 1)])


def layers(xy):
    """dots (places in points, rounded to .01, from the lowest to the uppermost) sorted into layers whose dots do not touch, so that each layer
    can be drawn colour by colour and every dot still lies above those before it; dots that later ones hide completely are left out"""
    left = np.arange(len(xy))
    fine = Canvas(xy, .01, DA, DA + DB)                        # the places' own precision
    fine.paint(left)
    left = left[fine.shows(left, np.any)]
    rough = Canvas(xy, .025, DA + .026, DA + DB + .051)        # (larger by what this grid rounds away: dots that touch always share a square)
    while len(left):
        rough.paint(left[::-1])
        low = rough.shows(left, np.all)                        # nothing of those left lies below it
        yield left[low]
        left = left[~low]


def particles(ax, xy, cell):
    """filled dots, colour by colour. Each is an octagon of a circle's size: at .3 pt they look alike, and several viewers draw curves as small
    as this too pale. Rounded to .01 pt and sorted, which keeps the file small"""
    ring = np.array([(DA, DB), (DB, DA), (-DB, DA), (-DA, DB), (-DA, -DB), (-DB, -DA), (DB, -DA), (DA, -DB)])
    code = [Path.MOVETO] + [Path.LINETO] * 7
    xy = np.round(xy.astype(float), 2)                         # (in single precision .58 would be written .579999)
    for i in layers(xy):
        i = i[np.lexsort(xy[i].T)]
        for c in np.unique(cell[i]):
            p = xy[i[cell[i] == c]]
            ax.add_artist(PathPatch(Path((p[:, None] + ring).reshape(-1, 2), code * len(p)), fc=PALETTE[c], ec="none", lw=0, clip_on=False))


def block(ax, g, s):
    """on one agent's particles: the four realizations' places on the T = 30 manifold (white), their mean beliefs from t = 1 to T"""
    mk = dict(ls="", clip_on=False)
    for k, xy in zip(SHAPES, D[g + "_true"]):                  # the realizations' places on the T = 30 manifold
        m = MARK * (STAR if k == "star" else 1)
        ax.plot(*xy, SHAPES[k], ms=m, mfc="w", mec="w", mew=2.2, zorder=2, **mk)
        ax.plot(*xy, SHAPES[k], ms=m, mfc="w", mec="k", mew=.8, zorder=2.1, **mk)
    for tr, w, c in zip(D[g + "_traj"], D[g + "_traj_w"], D[g + "_traj_grey"]):
        seg = np.stack([tr[:-1], tr[1:]], 1)
        ax.add_collection(LineCollection(seg, linewidths=w * s + .7, colors="w", capstyle="round", zorder=3, clip_on=False))
        ax.add_collection(LineCollection(seg, linewidths=w * s, colors=[str(v) for v in c], capstyle="round", zorder=3.1, clip_on=False))
    names = list(SHAPES)
    for i in D[g + "_end_order"]:                              # where the mean beliefs end
        m = .57 * MARK * (STAR if names[i] == "star" else 1)
        ax.plot(*D[g + "_end"][i], SHAPES[names[i]], ms=m, mfc=D["end_rgb"][i], mec="k", mew=.5, zorder=4, **mk)


# ---------------------------------------------------------------- (d), (e)
def panels_de(page, y, x0=.55, gap=5.5, row=14.2, lw=.00325, alpha=.5, lw_d=.9):
    """side by side as in the submitted figure, each 2 x 2 agents. (d): the 50 environments' manifolds overlaid, coloured by the regret (line
    width / cell, opacity and drawing order as submitted), its colour bar with the label between the tick labels, as submitted; (e): their
    average, red where environments' manifolds are folded over"""
    x1, bar, lab, sep = W - .55, 8.5, 30., 22.5               # right edge; the bar's distance from (d), its width with tick labels, the space to (e)
    cell = (x1 - x0 - 2 * gap - bar - lab - sep) / 4
    wide = 2 * cell + gap
    xc, xb, xd = x0, x0 + wide + bar, x1 - wide
    page.text(xc + wide / 2, y + 7.6, "Manifolds of 50 environments, overlaid", "title")
    page.text(xd + wide / 2, y + 7.6, "Average over the 50 environments", "title")
    y += 24
    fr, T = edge_fr(D["fr"]).ravel(), triangles()
    for k, (g, name, col) in enumerate(AGENTS):
        p = D["pos"][k]                                        # (50, 100, 2)
        yk = y + (k // 2) * (cell + row)
        for x in (xc, xd):
            page.text(x + (k % 2) * (cell + gap) + cell / 2, yk - 3.2, name, "name", color=col)
        ax = page.ax(xc + (k % 2) * (cell + gap), yk, cell, cell)
        frame(ax, lattice=False)
        manifold(ax, p[:, ED].reshape(-1, 2, 2), fr, lw * cell, alpha=alpha)
        ax = page.ax(xd + (k % 2) * (cell + gap), yk, cell, cell)
        frame(ax)
        q = p[:, T]                                            # (50, 162, 3, 2)
        area = (q[..., 1, 0] - q[..., 0, 0]) * (q[..., 2, 1] - q[..., 0, 1]) - (q[..., 1, 1] - q[..., 0, 1]) * (q[..., 2, 0] - q[..., 0, 0])
        share, m = (area < 0).mean(0), p.mean(0)
        ax.add_collection(PolyCollection(m[T], facecolors=[(*RED, .85 * v) for v in share], edgecolors="none", zorder=1))
        ax.add_collection(LineCollection(m[ED], colors=col, linewidths=lw_d, capstyle="round", zorder=3))
    tall = 2 * cell + row
    colorbar(page, xb, y + 1, 10.2, tall - 2)
    return y + tall, xc + wide / 2, xd + wide / 2


def triangles():
    i = np.arange(R * R).reshape(R, R)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


# ---------------------------------------------------------------- (c)
def icon(page, x, y, size):
    """axes for a key's picture: the unit square, size points wide, centred on y"""
    ax = page.ax(x - 2, y - size / 2 - 2, size + 4, size + 4)
    ax.set(xlim=(-2 / size, 1 + 2 / size), ylim=(-2 / size, 1 + 2 / size))
    ax.axis("off")
    return ax


def key_c(page, cx, y, size=12.6, pad=5.2, sep=18.8):
    """the one-row key: a manifold (its vertices = expected posterior means) and the true lattice"""
    P = [[(.06, .08), (.04, .49), (.05, .97)], [(.50, .04), (.56, .45), (.47, .925)], [(.92, .03), (.97, .52), (.91, .955)]]   # [col][row]
    e = [((0, 1), (1, 1), .35), ((1, 1), (2, 1), .35), ((0, 0), (1, 0), 6), ((1, 0), (2, 0), 2.5), ((0, 2), (1, 2), 2.5), ((1, 2), (2, 2), 6.3),
         ((0, 0), (0, 1), 17.5), ((0, 1), (0, 2), 2.5), ((2, 0), (2, 1), 5.2), ((2, 1), (2, 2), 6.3), ((1, 0), (1, 1), .35), ((1, 1), (1, 2), .35)]
    t = [page.text(0, y + 2.2, s, "key", ha="left") for s in
         (r"$\mathrm{\mathbb{E}}_{\mathbf{o}_{1\!:\!T}\mid\mathbf{r},\,Z}\,\mathrm{\mathbb{E}}_{B_T}[(r_g, r_c)]$", r"True position $\mathbf{r} = (r_g, r_c)$")]
    w = [v.get_window_extent(page.fig.canvas.get_renderer()).width * 72 / page.fig.dpi for v in t]
    x = cx - (2 * (size + pad) + sum(w) + sep) / 2, cx + (2 * (size + pad) + sum(w) + sep) / 2 - w[1] - pad - size    # the two icons
    icon(page, x[0], y, size).add_collection(LineCollection([(P[a[0]][a[1]], P[b[0]][b[1]]) for a, b, _ in e], linewidths=1.3, capstyle="round",
                                                            colors=[FR_CMAP(NORM(v)) for *_, v in e]))
    ax = icon(page, x[1], y, size)
    for v in (0, .5, 1):
        ax.plot([v, v], [0, 1], **LATTICE)
        ax.plot([0, 1], [v, v], **LATTICE)
    for u, v in zip(x, t):
        v.set_x((u + size + pad) / W)


def panel_c(page, y, gap=4.6, lw=.0163, bar=10.):
    """five example environments (columns) for the four agents (rows), coloured by the regret, over the true lattice: John's polished panel
    with the submitted figure's five environments (lw: line width / cell, as in his), as wide as the page (73 pt cells), the colour bar under
    them, as wide as they are. Returns the line of the bar's label and the grids' centre"""
    x0, x1 = 11.6, W - 1.1                                     # the grids' left and right edge
    cell = (x1 - x0 - 4 * gap) / 5
    cx = (x0 + x1) / 2
    page.text(cx, y + 7.6, r"Belief geometry at $T\,=30$ in five example environments (sets of $Z$)", "title")
    key_c(page, cx, y + 21.4)
    y += 42.2
    for c, e in enumerate(EXAMPLES):
        x = x0 + c * (cell + gap)
        page.text(x + cell / 2, y - 3.2, "Env " + "ABCDE"[c], "env")
        for r in range(4):
            ax = page.ax(x, y + r * (cell + gap), cell, cell)
            frame(ax)
            manifold(ax, D["pos"][r][e][ED], edge_fr(D["fr"][e]), lw * cell)
    for r, (g, name, col) in enumerate(AGENTS):
        page.text(x0 - 4.1, y + r * (cell + gap) + cell / 2, name, "name", rotation=90, rotation_mode="anchor", color=col)
    y += 4 * cell + 3 * gap + 10
    colorbar(page, x0, y, x1 - x0, bar)
    return y + bar + 11.1, cx


def letter(page, y, s, cx):
    page.text(cx, y + DROP, f"({s})", "letter")
    return y + DROP + 2.4


def page1(path):
    page = Page(760)
    y, cx = panel_a(page, 0)
    x = 121.5                                                  # where (b) starts
    panel_b(page, x, 8., y)
    letter(page, y + 1.5, "a", cx)
    y, cx = panel_c(page, letter(page, y + 1.5, "b", (x + W) / 2) + ROW)
    finish(page, letter(page, y + 1.5, "c", cx), path)


def page2(path):
    page = Page(700)
    y, *cx = panels_de(page, 0)
    for s, c in zip("de", cx):
        b = letter(page, y, s, c)
    finish(page, b, path)


def finish(page, y, path):
    """cut the page at its content's end and save"""
    H = round(y + 1, 1)                                        # (a round height keeps the dots' coordinates short)
    f = page.fig
    for ax in f.axes:
        b = ax.get_position()
        ax.set_position([b.x0, 1 - (1 - b.y0) * page.H / H, b.width, b.height * page.H / H])
    for t in f.texts:
        t.set_y(1 - (1 - t.get_position()[1]) * page.H / H)
    f.set_size_inches(W / 72, H / 72)
    f.savefig(path)
    plt.close(f)
    print(os.path.basename(path), "%.1f x %.1f pt, %.1f MB" % (W, H, os.path.getsize(path) / 1e6))


if __name__ == "__main__":
    out, which = (sys.argv[1:] + [HERE if os.path.dirname(DATA) == HERE else os.path.join(MAIN, "REPLICATION", "figure_bin"), "12"][len(sys.argv) - 1:])[:2]
    if which not in ("1", "2", "12"):
        sys.exit("usage: python fig_manifold.py [OUTDIR] [1|2|12]")
    os.makedirs(out, exist_ok=True)
    if "1" in which:
        page1(os.path.join(out, "supp_manifold_light_p1.pdf"))
    if "2" in which:
        page2(os.path.join(out, "supp_manifold_light_p2.pdf"))

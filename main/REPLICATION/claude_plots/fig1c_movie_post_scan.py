"""The post (LinkedIn) version of the corner-unfolding movie, drawn from the scan itself rather than from the old movie's
pixels (17 Dec 2026; John: "there is a lot of thickness that is hiding the fact that most of the grid structure has
been recovered"). Layout, words, title, clock and colour bar are fig1c_movie_post's.

Data: the scan of fig1c_build_scan.py (main/DATA/experimental/fig1c_compression/scan_<Agent>.npz, scan_meta.npz). In
each panel, every environment's grid of cell means is drawn as in fig1c_crossings.movie(combined=True):
- each node is the agent's posterior mean of the two latents (goal latent on x, the other on y), averaged over the
  cell's 50 streams;
- each edge joins grid neighbours and is coloured by the share of its two cells' streams that have made any crossing
  so far. A crossing is a marginal moving >= CYCLE of its mass between the two ends of its range in one step
  (plot_fig1c_figure8_traj.flow). The colour runs viridis from 0 to VMAX: the 98th percentile of the final shares over
  the agents, 2 significant digits, clipped above.
As in the movie, the edges are crisp, opaque, 1 px, and drawn in order of value, highest on top, so the corners light
up as they unfold. The difference: only the scan's first N_ENVS (20) environments are drawn, half the movie's 39, so
each grid line is a thinner bundle and the lattice shows (John: "the original edges were great, they just needed to
be a bit thinner"). ALPHA and ALPHA_TOP can instead make the edges see-through, more opaque the higher their value. Behind the data is the true latent space, a dotted lattice at the integer values 0 - 9, which shows only on white.
Timing is the movie's (Catmull-Rom between steps, 0.5 s a step), every other frame as in fig1c_movie_post. For the GIF
the frames share one palette of COLOURS: GREYS greys for the text, the colour bar's CB_LEVELS viridis steps, and the
rest median cut from the panels' pixels (no dithering).

    python main/REPLICATION/claude_plots/fig1c_movie_post_scan.py [out.gif] [jumps | fr | position | position_fr |
                                                                            position_frsplit[_nodes]]
"""
import os
import sys
import numpy as np
from scipy.special import ndtri
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection                # noqa: E402
from PIL import Image                                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path.insert(0, HERE)
import fig1c_movie_post as fp                                                    # noqa: E402

SCAN = os.path.join(ROOT, "main", "DATA", "experimental", "fig1c_compression")
DST = os.path.join(fp.FIG, "fig1c_movie_grids_post_scan.gif")
AGENTS = ("Joint", "Trained", "Naive", "Echo")    # the panels, in fp.AGENTS' order
R, T, M = 10, 30, 50
CYCLE = .25                                       # a crossing: >= this much of a marginal's mass between its ends
LIM = (-.6, 9.6)                                  # the movie's axis limits (both axes)
LW, ALPHA, ALPHA_TOP = 1., 1., 1.                # an edge: width (px), opacity at 0 and at the colour bar's top
AA = False                                        # crisp (aliased) lines: anti-aliased ones moving every frame make
                                                  # the GIF ~2.5x larger (47 vs 18 MB) for a similar picture
N_ENVS = 20                                       # the scan's first N_ENVS environments are drawn
STYLE = "jumps"                                   # the edges' colour: "jumps" (their jump share), "fr" (their
                                                  # factorization regret now), "position" (where they belong),
                                                  # "position_fr" (that, opacity by FR at the last step),
                                                  # "position_frsplit" (opacity by FR above the diagonal, by its
                                                  # inverse below), "position_frsplit_nodes" (that, with dots),
                                                  # "runs_frsplit" (single runs as dots: below the diagonal those
                                                  # with low FR now, above it those with high FR), "runs_frsplit_rel"
                                                  # (low / high relative to the other runs at the same step);
                                                  # pooled over every environment's runs (POOL), each location's
                                                  # lowest / highest POOL_Q of FR now: "runs_pooled" (one grid of
                                                  # their means), "runs_pooled_env" (one grid per environment, of
                                                  # its runs among them), "runs_pooled_dots" (the runs themselves);
                                                  # "runs_pooled_weighted" (one grid, every run weighted by its FR
                                                  # rank) and "runs_pooled_weighted_env" (that, per environment)
COLOURS, GREYS, CB_LEVELS = 96, 16, 32           # the GIF's palette (one more index: transparency): greys for the
                                                  # text, the colour bar's even viridis steps, the rest the panels'
FPS, STEP_S = 25, .5                              # the movie's timing: frames per second, seconds per step


def flow(b):
    """plot_fig1c_figure8_traj.flow: mass moved between a marginal's two ends from each step to the next (..., T - 1):
    + low {0, 1} -> high {8, 9}, - high -> low; the mass that left one end and arrived at the other"""
    lo, hi = b[..., :2].sum(-1), b[..., -2:].sum(-1)
    dlo, dhi = np.diff(lo, axis=-1), np.diff(hi, axis=-1)
    up, dn = np.minimum(-dlo, dhi), np.minimum(dlo, -dhi)
    return np.where(up > 0, up, 0) - np.where(dn > 0, dn, 0)


def edges():
    """the lattice's neighbour pairs, cell k = 10 r_g + r_c (plot_fig1c_measures_movie._grid)"""
    return np.array([(R * a + b, R * (a + da) + b + db) for a in range(R) for b in range(R)
                     for da, db in ((1, 0), (0, 1)) if a + da < R and b + db < R])


def load():
    """per agent: cell means Xc (E, 100, T, 2) and the share of each cell's streams with a crossing so far (E, 100, T)"""
    r = np.arange(R, dtype=np.float32)
    data = {}
    for a in AGENTS:
        B = np.load(os.path.join(SCAN, f"scan_{a}.npz"))["beliefs"][:N_ENVS].astype(np.float32)   # (E, 5000, T, 20)
        E = len(B)
        bg = B[..., :R] / B[..., :R].sum(-1, keepdims=True)
        bc = B[..., R:] / B[..., R:].sum(-1, keepdims=True)
        del B
        X = np.stack([bg @ r, bc @ r], -1)
        K = np.zeros(X.shape[:3], bool)
        K[..., 1:] = (np.abs(np.stack([flow(bg), flow(bc)], -1)) >= CYCLE).any(-1)   # any crossing, either latent
        del bg, bc
        data[a] = dict(Xc=X.reshape(E, R * R, M, T, 2).mean(2),
                       cum=np.maximum.accumulate(K, axis=2).reshape(E, R * R, M, T).mean(2))
        print(a, "ready", flush=True)
    return data


def blend(X, tau, axis):
    """plot_fig1c_measures_movie._blend: Catmull-Rom between the steps (along axis) of X at tau (0 .. T - 1)"""
    s = int(np.clip(np.floor(tau), 0, T - 2))
    f = tau - s
    p = [np.take(X, int(np.clip(s + d, 0, T - 1)), axis=axis).astype(np.float32, copy=False) for d in (-1, 0, 1, 2)]
    return .5 * ((2 * p[1]) + (-p[0] + p[2]) * f + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * f ** 2
                 + (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * f ** 3)


def lin(V, tau):
    """plot_fig1c_measures_movie._lin: linear between the steps of V (..., T) at tau"""
    s = int(np.floor(tau))
    if s >= T - 1:
        return V[..., T - 1]
    f = tau - s
    return (1 - f) * V[..., s] + f * V[..., s + 1]


FRAME_EVERY = 4                                   # every this many of the movie's frames (2 until 18 Dec: John, "we
                                                  # want gifs to be faster, right now they take too long to loop")


def taus():
    """the movie's clock (plot_fig1c_measures_movie._taus without the final hold), every FRAME_EVERY-th frame"""
    return np.linspace(0, T - 1, int((T - 1) * STEP_S * FPS) + 1)[::FRAME_EVERY]


def lattice():
    """(SO, SO) bool: the dotted lattice of the true latent space, at the integers' exact pixels for LIM"""
    px = np.floor((np.arange(R) - LIM[0]) / (LIM[1] - LIM[0]) * fp.SO).astype(int)        # x: column of value k
    py = np.floor((LIM[1] - np.arange(R)) / (LIM[1] - LIM[0]) * fp.SO).astype(int)        # y: row of value k
    m = np.zeros((fp.SO, fp.SO), bool)
    ys, xs = np.arange(py[-1], py[0] + 1), np.arange(px[0], px[-1] + 1)
    for x in px:
        m[ys[(ys - ys[0]) % fp.DOT == 0], x] = True
    for y in py:
        m[y, xs[(xs - xs[0]) % fp.DOT == 0]] = True
    return m


CORNERS = {(0, 0): "#2c7bb6", (9, 0): "#d7191c", (0, 9): "#1a9641", (9, 9): "#fdae61"}   # STYLE "position"
POS_ALPHA = .6                                    # its edges' opacity
KEY = "Color shows where each estimate belongs"   # its legend, beside a key square of KEY_PX
KEY_PX, KEY_N = 40, 4                             # the key square: KEY_N x KEY_N swatches, colours kept exactly
FR_RANGE, FR_ALPHA = (.1, 10.), (.08, .9)         # STYLE "position_fr": opacity from FR_ALPHA[0] at <= 0.1 nats to
                                                  # FR_ALPHA[1] at >= 10 nats, log scale (the edge's cells' FR at T)
LEG_COLOR, LEG_FR = "Color: where each estimate belongs", "Opacity: factorization regret"
FR_BAR = "Factorization regret (nats)"            # STYLE "fr": the colour bar's label; viridis over log10 FR_RANGE
LEG_SPLIT = "Opacity: factorization regret above the diagonal, its inverse below"
DOT_PX = 3.5                                      # "..._nodes": a cell mean's dot (diameter, px)
RUN_LOW, RUN_HIGH = (.1, .2), (1.5, 3.)           # "runs_frsplit": a run shows fully at FR <= .1 nats (below the
RUN_ALPHA, RUN_PX = .5, 2.                        # diagonal) or >= 3 (above), fading out by .2 / 1.5 (log scale)
LEG_RUNS = "Shown: runs with low factorization regret below the diagonal, high above"
RUN_PCT_LOW, RUN_PCT_HIGH = (.10, .15), (.85, .90)   # "runs_frsplit_rel": by FR's rank among the runs at the same step
POOL = None                                       # "runs_pooled...": pool_runs()' (X, FR, cell, environment), set by
                                                  # render()
FR_PER_STEP = True                                # FR's colour / opacity by its percentile among the edges (cells) at
                                                  # the same moment, of FR then: FR grows with the steps (John, 17 Dec:
                                                  # "accounting for the fact that average FR grows through time");
                                                  # False: a fixed log scale over FR_RANGE (and FR at T for opacity)
FR_BINARY, FR_Q = True, .25                      # FR as two classes per step (John, 17 Dec: "binary as high or low
                                                  # per step ... right now the effect is just too subtle"): high, the
                                                  # top FR_Q of the edges / cells / runs at the moment; low, the bottom
                                                  # FR_Q; the middle drawn as background (or hidden)
FR_HIGH, FR_LOW, FR_REST = (214, 80, 29), (34, 113, 179), (217, 217, 217)   # style A's three classes (blue / orange)
A_ON, A_GHOST = .9, .06                           # the C styles: opacity of the class shown, and of the rest
LEG_A_BIN = ("Factorization regret at each step:", "highest quarter", "lowest quarter", "middle half")
LEG_ON_BIN = "Shown: each step's highest-regret quarter"
LEG_SPLIT_BIN = "Shown: each step's lowest-regret quarter below the diagonal, highest above"
FR_BAR_REL = "Factorization regret, percentile at each step"
A_RATIO = (.5, 15.)                               # style A ("fr"): colour by FR / the moment's median FR, viridis over
                                                  # this range on a log scale, so most of the grid is blue and only the
                                                  # top of FR turns yellow (John: "have the yellow be only the top bit
                                                  # ... the color be a gradient and not binary")
FR_BAR_RATIO = "Factorization regret, relative to each step's median"
FR_BY_LOCATION = True                             # the other FR styles: high / low within each location (the same edge
                                                  # or cell across environments; a run among its cell's runs) and step
                                                  # (John: "normalize by each location in latent space, so that we're
                                                  # not just seeing the corner, the edges versus the center effect")
LEG_ON_LOC = "Shown: the highest-regret quarter at each location and step"
LEG_SPLIT_LOC = "Shown: each location's lowest-regret quarter below the diagonal, highest above"
ESN_10K = False                                   # "runs_pooled...": the ESN panel shows the N = 10,000 ESN
                                                  # (fig1c_esn10k_runs.py; John, 18 Dec: "our best performing marginal
                                                  # output ESN should be much closer to Naive"), on the runs it has
                                                  # been replayed on so far; the other agents keep every run
LSTM_200 = False                                  # "runs_pooled...": the RNN panel shows the 200-unit trained LSTM
                                                  # (fig1c_esn10k_runs.py lstm200): with ESN_10K the Supplement's
                                                  # parameter-matched pair, 329,220 trainable weights against 380,020
                                                  # (John, 18 Dec: "with the 10K ESN gifs let's use the 200-unit LSTMs")
POOL_AVAIL = {}                                   # pool_runs' {agent: (N,) bool}: the runs an agent's panel may use
ESN_10K_ONLY = False                              # with ESN_10K / LSTM_200: every agent only on the runs the swapped
                                                  # networks have all been replayed on (all panels from the same runs)
POOL_MAX_ROUND = None                             # "runs_pooled...": only fig1c_more_runs.py's rounds up to this one
                                                  # (4: the first collection, 10,000 runs per location)
POOL_MORE = True                                  # "runs_pooled": also pool the runs fig1c_more_runs.py has collected
                                                  # so far (SCAN/more/r*_e*.npz)
POOL_STAT, POOL_WHERE = "mean", True             # "runs_pooled": a node is the plain mean (or median) of its runs
                                                  # (John, 17 Dec: "good old fashion means, no complications"); with
                                                  # POOL_WHERE each half's grid uses only the runs whose estimate falls
                                                  # in that half (John: "include / exclude data ... based on its FR and
                                                  # where it *would* fall. (So we dont get a high FR data point in the
                                                  # low FR region)"). Weighting every run by FR instead, FR standardized
                                                  # within each location and moment, was no better than this hard cut
                                                  # at equal noise (17 Dec tests at step 30)
POOL_Q, POOL_LW, POOL_NODE = .05, 2.2, 5.         # "runs_pooled": the share of each location's runs pooled (by FR now,
                                                  # over all the scan's environments); grid line width, node size (px)
LEG_POOLED = "Grid: the mean estimate of each location's {q} lowest-regret runs {lo}, {q} highest {hi}"
LEG_POOLED_ENV = ("One grid per environment: its mean estimate of each location's {q} lowest-regret runs {lo}, "
                  "{q} highest {hi}")
LEG_POOLED_DOTS = "Dots, one per run: each location's {q} lowest-regret runs {lo}, {q} highest {hi}"
SPLIT = ("diag", 1)                               # the pooled styles' split: the line ("diag" y = x, "anti" x + y = 9,
                                                  # "vertical" x = 4.5, "horizontal" y = 4.5) and the low-regret grid's
                                                  # side, +1: below the diagonal / lower left / left / bottom, -1: the
                                                  # other (John, 18 Dec: "all 4 ways of splitting into triangles and
                                                  # all 4 ways of splitting into half squares")
SPLIT_FACES = 0.                                  # the split's grids with their lattice squares filled at this
                                                  # opacity (0: not; John, 18 Dec: "with semi-transparent faces"); a
                                                  # square across the line belongs to neither
SPLIT_STACK = False                               # both ways round at once: in each half, its low-regret grid without
                                                  # colour (STACK_INK) and its high-regret grid in colour, each from the
                                                  # runs that land in that half (John, 18 Dec: "stack these last 2 on top
                                                  # of eachother and have the low FR be colorless, to make the high FR
                                                  # region of each stand out")
STACK_INK, STACK_LW = (.5, .5, .5), 1.            # the colourless low-regret grid's grey and line width (px)
LOW_PLAIN = False                                 # the split's low-regret grid colourless (STACK_INK, STACK_LW, no
                                                  # faces), so the high-regret half stands out (John, 18 Dec: "have the
                                                  # low FR be colorless, to make the high FR region of each stand out")
MIDLINE_BOTH = False                              # a location on the split line counts for both halves, wherever its
                                                  # runs land (John, 18 Dec: tried, "the midline inclusion looks bad")
ENV_Q, ENV_LW, ENV_ALPHA = .20, .9, .3             # "runs_pooled_env": the share of each location's runs (an
                                                  # environment's node is the mean of its few among them: 20% of
                                                  # 10,000 runs is ~50 per node; 5% of 3,800 was ~5, too noisy to
                                                  # read as a grid); the 40 grids' line width (px), opacity
DOT_COLOR = "position"                            # "runs_pooled_dots": a run's dot coloured by where it belongs, or
                                                  # ("distance"; John, 18 Dec: "we could also try coloring by distance
                                                  # to correct") by how far from there it landed: DIST_CMAP from blue
                                                  # DIST_MAX or more steps off to yellow on target ("I would do the
                                                  # blue (far) to yellow (close) ramp") on a log scale ("such that only
                                                  # points exactly on the grid are yellow"; on a log scale squared
                                                  # distance, "You may want to use squared distance", colours the same)
DIST_SCALE = "log"                                # the ramp's scale: "log", "linear" or "squared" (distance squared)
DIST_RANGE = (.2, 2.)                             # yellow at or below, blue at or above (steps; "linear" and
                                                  # "squared" from 0)
DIST_CMAP, DIST_SPAN = "cividis", (0., 1.)        # a matplotlib colormap (or hex stops), and its positions for far and
                                                  # for on target
DIST_KEY_W, DIST_KEY_H = 120, 14                  # the distance legend's ramp (px)
DOT_SHOW = "both"                                 # GRAY_LOW dots: both classes, or only the "low" or the "high" one
DOT_SORT = False                                  # DOT_COLOR "distance": draw the far dots first, the on-target ones on
                                                  # top (else in run order)
SPLIT_LINE = True                                 # the split's thin grey line (the particles show the split anyway)
DOT_RENDER = "scatter"                            # "runs_pooled_dots": dots (matplotlib), or "glow" (John, 18 Dec:
                                                  # "experiment much more with the esthetics for the single run
                                                  # options"): every run splatted onto a dark panel, blurred, its
                                                  # brightness 1 - exp(-GLOW_GAIN density), its colour the mean of
                                                  # the runs' colours there
GLOW_BG, GLOW_SIGMA, GLOW_WHITE = (12, 14, 28), 1.3, .2   # the panel's colour, the blur (px), how white the densest
                                                  # spots run
GLOW_GAIN = None                                  # one gain for every panel and frame (None: from Optimal Bayes's
                                                  # last frame, its 99th percentile of density at 92% brightness)
GLOW_TRAIL = 0.                                   # "glow": each frame keeps this share of the last one's light (motion
                                                  # trails; 0: none)
PLACE_GREY = .42                                  # DOT_COLOR "place": where the run belongs (position_rgb), toward this
                                                  # grey on the distance's scale (DIST_SCALE, DIST_RANGE)
DOT_RUN_PX, DOT_RUN_ALPHA = 2., .12               # "runs_pooled_dots": a run's dot (px), opacity (for all 10,000 runs
                                                  # per location: ~48,000 dots a panel; .25 suited 3,800)
WEIGHT_B = 1.                                     # "runs_pooled_weighted": every run counts, weighted by exp(-b z)
                                                  # below the diagonal and exp(b z) above, z its FR's rank within its
                                                  # location now as a normal score (John, 17 Dec: "use all data but
                                                  # weight each point by FR?", "standardize FR properly before the
                                                  # weighting"); at b = 1 the high grids contract instead of turning
                                                  # to mush ("i really like how the weighting ... came out")
LEG_POOLED_W = "Grid: the mean estimate of every run at each location, weighted toward low regret {lo}, high regret {hi}"
LEG_POOLED_W_ENV = ("One grid per environment: its mean estimate of every run at each location, weighted toward low "
                    "regret {lo}, high {hi}")
GRAY_LOW = False                                  # the pooled styles without the diagonal split: both FR classes
                                                  # everywhere, every run in its location's class wherever it lands,
                                                  # the low-FR grid (or runs) in GRAY_INK, the high-FR one in colour
                                                  # on top (John, 18 Dec: "instead of splitting corners ... show all
                                                  # data in all regions, but low FR in gray and high FR in color")
GRAY_INK, GRAY_WIDE = (.7, .7, .7), 1.6           # its grey; its lines this much wider than the colour grid's, so
                                                  # a grey rim shows wherever the two agree (no grey nodes: the
                                                  # colour grid's are the only dots)
GRAY_AS, COLOR_AS = "edges", "edges"             # GRAY_LOW: how each class is drawn: "edges", "nodes" (vertices)
                                                  # or "faces" (each lattice square filled; John, 18 Dec: "filling
                                                  # the grid faces", "have the high FR points be vertices", "the high
                                                  # FR has semitransparent faces")
GRAY_ON_TOP = False                               # GRAY_LOW: the low-FR (grey) class over the high-FR one
HIGH_NODE_INK = None                              # vertices: the high class in one colour (e.g. the dotted line's
                                                  # grey, or black) instead of the position colours (John, 18 Dec: "high
                                                  # FR outlines have the same color as the dotted line", "high FR
                                                  # estimates are filled black dots")
RING_FILL = 0.                                    # vertices: rings filled in their own colour at this opacity (0:
                                                  # hollow; John, 18 Dec: "the low FR markers also having a
                                                  # semi-transparent fill")
LOW_COLORED, LOW_RING, HIGH_RING, RING_LW = False, False, False, 1.5   # vertices: the low class in the position
                                                  # colours too (not GRAY_INK); either class as rings (a coloured
                                                  # outline, no fill; John, 18 Dec: "both circles ... colored, but
                                                  # low / high FR be a colored outline and the other be a colored
                                                  # fill"); the rings' line width (px)
LOW_LINK = None                                   # vertices: the low class's points joined the same way (John, 18 Dec:
                                                  # "explore ... which set of vertices are connected by the dotted line")
HIGH_LINK, LINK_INK, LINK_LW = None, (175 / 255,) * 3, 1.   # vertices: the high class's points joined by its grid's
                                                  # edges in this line style (None: not joined), grey, width (px):
                                                  # the true lattice's dotted look (John, 18 Dec: "use that dotted line
                                                  # style to connect the high FR points")
GRAY_DASH = "solid"                               # GRAY_LOW: the low class's line style ("solid", "dashed",
                                                  # "dotted" or a matplotlib dash tuple; John, 18 Dec: "thin dashed or
                                                  # dotted lines as the style for the low FR grids")
LATTICE = True                                    # the true latents' dotted lattice behind the data (John, 18 Dec:
                                                  # "maybe ... remove the dotted lines denoting the 'true' latents")
FR_WINDOW = 1                                     # the pooled styles rank a run by its FR averaged over its last
                                                  # FR_WINDOW steps (1: FR now). 3 steadies the ranks, and the grids'
                                                  # flicker, without blurring the selection (18 Dec tests)
LOW_STAT, HIGH_STAT = "mean", "mean"              # "runs_pooled_weighted...": each class's node, the weighted mean or
                                                  # the weighted median (coordinate-wise). At the ESN's corners ~60% of
                                                  # the low-regret runs are exactly right and ~40% confidently elsewhere:
                                                  # the mean lands between (1.2 steps in) and wobbles; the median sits
                                                  # with the majority (0.17), 3x steadier (18 Dec tests, step 30)
WEIGHT_LOW_POW = None                             # "runs_pooled_weighted...": the low class's weights (1 - u)^k, u the
                                                  # run's FR percentile at its location, instead of exp(-b z): bounded,
                                                  # so the few lowest runs never dominate (k = 60: cleaner corners, and
                                                  # half the flicker of exp(-2 z); 18 Dec tests)
GRAY_NODE, FACE_ALPHA, GRAY_FACE_ALPHA = 7., .35, .35   # grey vertices (px); the faces' opacity (colour, grey)
ENV_NODE_PX, ENV_FACE_ALPHA = 2.5, .06            # one grid per environment: vertices (px), faces' opacity
LEG_GRAY = {"runs_pooled": "Gray: the mean estimate of each location's {q} lowest-regret runs. Color: its {q} highest",
            "runs_pooled_weighted": ("Gray: each location's mean estimate, weighted toward low regret. Color: weighted "
                                     "toward high regret"),
            "runs_pooled_env": ("One grid per environment. Gray: its mean estimate of each location's {q} "
                                "lowest-regret runs. Color: its {q} highest"),
            "runs_pooled_dots": "Dots, one per run. Gray: each location's {q} lowest-regret runs. Color: its {q} highest",
            "runs_pooled_weighted_env": ("One grid per environment. Gray: its mean estimate, weighted toward low "
                                         "regret. Color: weighted toward high regret")}
CELLS_MORE = True                                 # the cell-mean FR styles ("fr", "position_fr", "position_frsplit",
                                                  # "..._nodes"): each environment's cell means and cell FR over the
                                                  # scan's runs and every run fig1c_more_runs.py collected for it
LEG_FR_REL = "Opacity: factorization regret, percentile at each step"
LEG_SPLIT_REL = "Opacity: factorization regret percentile above the diagonal, inverse below"
LEG_RUNS_REL = "Shown: each step's lowest-regret runs below the diagonal, highest above"
RAMP_W, RAMP_H, RAMP_INK = 120, 14, 60            # its legend's ramp: size (px), the grey it runs to


def position_rgb(p):
    """STYLE "position": the colour of true position p (..., 2) = (r_g, r_c), 0 - 9: the bilinear blend of the four
    corners' colours"""
    from matplotlib.colors import to_rgb
    u, v = p[..., :1] / (R - 1), p[..., 1:2] / (R - 1)
    c = {k: np.array(to_rgb(h)) for k, h in CORNERS.items()}
    return (1 - u) * (1 - v) * c[0, 0] + u * (1 - v) * c[9, 0] + (1 - u) * v * c[0, 9] + u * v * c[9, 9]


def dist_rgb(d):
    """DOT_COLOR "distance": the colour of an estimate d steps from where it belongs, (..., 3): DIST_CMAP at
    DIST_SPAN[1] on target, DIST_SPAN[0] DIST_MAX or more steps off"""
    from matplotlib.colors import LinearSegmentedColormap
    cm = (matplotlib.colormaps[DIST_CMAP] if isinstance(DIST_CMAP, str) else
          LinearSegmentedColormap.from_list("dist", DIST_CMAP))
    t = dist_t(d)
    return cm(DIST_SPAN[1] + (DIST_SPAN[0] - DIST_SPAN[1]) * t)[..., :3]


def dist_t(d):
    """a distance on the ramp's scale, 0 (on target) - 1 (far)"""
    d = np.asarray(d, float)
    lo, hi = DIST_RANGE
    if DIST_SCALE == "log":
        t = np.log(np.maximum(d, lo) / lo) / np.log(hi / lo)
    else:
        t = d ** 2 / hi ** 2 if DIST_SCALE == "squared" else d / hi
    return np.clip(t, 0, 1)


def glow_density(xy):
    """the runs' blurred count per pixel, and the flat pixel of each run inside the panel"""
    from scipy.ndimage import gaussian_filter
    s = fp.SO / (LIM[1] - LIM[0])
    x, y = (xy[:, 0] - LIM[0]) * s, (LIM[1] - xy[:, 1]) * s
    ok = (x >= 0) & (x < fp.SO) & (y >= 0) & (y < fp.SO)
    f = y[ok].astype(int) * fp.SO + x[ok].astype(int)
    cnt = gaussian_filter(np.bincount(f, minlength=fp.SO ** 2).reshape(fp.SO, fp.SO).astype(float), GLOW_SIGMA)
    return cnt, f, ok


def glow(xy, col, gain, trail=None):
    """DOT_RENDER "glow": the panel (SO, SO, 3) uint8; trail: a dict keeping the last frame's light (GLOW_TRAIL)"""
    from scipy.ndimage import gaussian_filter
    cnt, f, ok = glow_density(xy)
    acc = np.stack([gaussian_filter(np.bincount(f, col[ok, c], fp.SO ** 2).reshape(fp.SO, fp.SO), GLOW_SIGMA)
                    for c in range(3)], -1)
    if GLOW_TRAIL and trail is not None:                                        # the last frame's light, fading
        if "cnt" in trail:
            cnt, acc = cnt + GLOW_TRAIL * trail["cnt"], acc + GLOW_TRAIL * trail["acc"]
        trail["cnt"], trail["acc"] = cnt, acc
    mean = acc / np.maximum(cnt, 1e-9)[..., None]
    I = (1 - np.exp(-gain * cnt))[..., None]
    mean = np.clip(mean * (1 - GLOW_WHITE * I ** 3) + GLOW_WHITE * I ** 3, 0, 1)
    return np.round(np.clip(np.array(GLOW_BG) * (1 - I) + 255 * mean * I, 0, 255)).astype(np.uint8)


def dist_steps(n):
    """n distances evenly spaced in the ramp's scale, its near end to its far end"""
    lo, hi = DIST_RANGE
    return (np.geomspace(lo, hi, n) if DIST_SCALE == "log" else
            np.sqrt(np.linspace(0, hi ** 2, n)) if DIST_SCALE == "squared" else np.linspace(0, hi, n))


def dist_key():
    """the distance legend's ramp, (DIST_KEY_H, DIST_KEY_W, 3) uint8, even in the scale's own terms"""
    c = (255 * dist_rgb(dist_steps(DIST_KEY_W))).round().astype(np.uint8)
    return np.repeat(c[None], DIST_KEY_H, 0)


def dist_levels(n=24):
    """the ramp at n even steps, (n, 3) int32: kept exactly in the GIF's palette (else its yellow end, rare among the
    pixels, snaps to whatever is nearest)"""
    return (255 * dist_rgb(dist_steps(n))).round().astype(np.int32)


def dist_words():
    """the distance legend's words before and after its ramp"""
    lo, hi = DIST_RANGE
    if DIST_SCALE == "squared":
        return "Color: squared distance from the correct location   0", f"{hi ** 2:g}+"
    if DIST_SCALE == "log":
        return f"Color: distance from the correct location, log scale   {lo:g}", f"{hi:g}+ steps"
    return "Color: distance from the correct location   0", f"{hi:g}+ steps"


def key_swatches():
    """the colour key: (KEY_N, KEY_N, 3) uint8 swatch colours, row 0 at the top (latent B high), and the square
    (KEY_PX, KEY_PX, 3) they tile"""
    g = np.linspace(0, R - 1, KEY_N)
    sw = (255 * position_rgb(np.stack(np.meshgrid(g, g[::-1]), -1))).round().astype(np.uint8)
    return sw, np.kron(sw, np.ones((KEY_PX // KEY_N, KEY_PX // KEY_N, 1), np.uint8))


def fr_runs():
    """each run's factorization regret at every step, (E, 5000, T) float32, nats ([FR_g + FR_c] / 2, exact, as
    fr_cells but without averaging over a cell's runs); cached in SCAN/fr_streams.npz"""
    path = os.path.join(SCAN, "fr_streams.npz")
    if not os.path.exists(path):
        sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION")]
        import plot_fig1c_all as fa
        meta = np.load(os.path.join(SCAN, "scan_meta.npz"))
        np.savez(path, fr=np.stack([fa.fr_streams(meta["obs"][e], meta["L"][e]).mean(-1)
                                    for e in range(len(meta["L"]))]).astype(np.float32))
    return np.load(path)["fr"]


def load_runs():
    """per agent: every run's posterior means of the two latents, (E, 5000, T, 2) float32 (no averaging)"""
    r = np.arange(R, dtype=np.float32)
    out = {}
    for a in AGENTS:
        B = np.load(os.path.join(SCAN, f"scan_{a}.npz"))["beliefs"][:N_ENVS].astype(np.float32)
        out[a] = np.stack([B[..., :R] @ r / B[..., :R].sum(-1), B[..., R:] @ r / B[..., R:].sum(-1)], -1)
    return out


def run_alpha(f, up, below):
    """STYLE "runs_frsplit": a run's opacity for its FR f (nats) now: RUN_ALPHA below the diagonal at FR <= RUN_LOW[0],
    above it at FR >= RUN_HIGH[1], fading out (log scale) by RUN_LOW[1] / RUN_HIGH[0]; 0 elsewhere and on it"""
    lf = np.log10(np.maximum(f, 1e-12))
    w_low = np.clip((np.log10(RUN_LOW[1]) - lf) / np.log10(RUN_LOW[1] / RUN_LOW[0]), 0, 1)
    w_high = np.clip((lf - np.log10(RUN_HIGH[0])) / np.log10(RUN_HIGH[1] / RUN_HIGH[0]), 0, 1)
    return RUN_ALPHA * np.where(below, w_low, np.where(up, w_high, 0.))


def pct(x):
    """each value's percentile among all of x, 0 - 1 (ties in a fixed order)"""
    u = np.empty(len(x))
    u[np.argsort(x, kind="stable")] = (np.arange(len(x)) + .5) / len(x)
    return u


def pct_grouped(x, g):
    """each value's percentile among the values of its group g (integer labels), 0 - 1"""
    order = np.lexsort((x, g))
    gs = g[order]
    rank = np.arange(len(x)) - np.searchsorted(gs, gs, side="left")
    u = np.empty(len(x))
    u[order] = (rank + .5) / np.bincount(g)[gs]
    return u


def fr_classes(f, groups=None):
    """(high, low) bool for FR values f of one moment: the top and the bottom FR_Q of them, within each location
    (groups) if FR_BY_LOCATION"""
    u = pct_grouped(f, groups) if FR_BY_LOCATION and groups is not None else pct(f)
    return u >= 1 - FR_Q, u <= FR_Q


def binary_legend(put, fig):
    """fp.LEGEND for STYLE "fr" with FR_BINARY: one row centred under the panels, the label then three swatches with
    their words -> the swatches' left edges (px)"""
    y = fp.CB_Y + fp.CB_H / 2
    t = [put(0, y, w, fp.SIZE["cbar"], color=fp.INK[1], va="center") for w in LEG_A_BIN]
    fig.canvas.draw()
    w = [a.get_window_extent().width for a in t]
    sw, gap = 18, 8
    total = w[0] + sum(24 + sw + gap + x for x in w[1:])
    x = (fp.X0 + fp.X1) / 2 - total / 2
    t[0].set_x(x / fp.W)
    x += w[0]
    boxes = []
    for a, wi in zip(t[1:], w[1:]):
        x += 24
        boxes.append(int(round(x)))
        a.set_x((x + sw + gap) / fp.W)
        x += sw + gap + wi
    return {"swatches": boxes, "size": sw}


def run_alpha_rel(f, up, below):
    """STYLE "runs_frsplit_rel": as run_alpha, but by the run's FR rank among all runs at this time (FR grows with
    the steps): RUN_ALPHA below the diagonal for the lowest RUN_PCT_LOW[0] (fading out by RUN_PCT_LOW[1]), above it
    for the highest 1 - RUN_PCT_HIGH[1] (fading in from RUN_PCT_HIGH[0])"""
    u = np.empty(len(f))
    u[np.argsort(f, kind="stable")] = (np.arange(len(f)) + .5) / len(f)
    w_low = np.clip((RUN_PCT_LOW[1] - u) / (RUN_PCT_LOW[1] - RUN_PCT_LOW[0]), 0, 1)
    w_high = np.clip((u - RUN_PCT_HIGH[0]) / (RUN_PCT_HIGH[1] - RUN_PCT_HIGH[0]), 0, 1)
    return RUN_ALPHA * np.where(below, w_low, np.where(up, w_high, 0.))


def fr_cells():
    """each cell's factorization regret at every step, (E, 100, T) float32, nats: the mean over its streams of
    [FR_g + FR_c] / 2, FR_v = KL(the Optimal's marginal of v || the Naive's), the paper's forward KL, exact from the
    scan's observations and tables (plot_fig1c_all.fr_streams, as plot_fig1c_measures_movie.fr_both); cached in
    SCAN/fr_cells.npz"""
    path = os.path.join(SCAN, "fr_cells.npz")
    if not os.path.exists(path):
        sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION")]
        import plot_fig1c_all as fa
        meta = np.load(os.path.join(SCAN, "scan_meta.npz"))
        fr = np.stack([fa.fr_streams(meta["obs"][e], meta["L"][e]).mean(-1).reshape(R * R, M, T).mean(1)
                       for e in range(len(meta["L"]))]).astype(np.float32)
        np.savez(path, fr=fr)
    return np.load(path)["fr"]


def fr_alpha(fr):
    """opacity for factorization regret fr (nats): FR_ALPHA's range over FR_RANGE, log scale"""
    u = (np.log10(np.maximum(fr, 1e-12)) - np.log10(FR_RANGE[0])) / np.log10(FR_RANGE[1] / FR_RANGE[0])
    return FR_ALPHA[0] + (FR_ALPHA[1] - FR_ALPHA[0]) * np.clip(u, 0, 1)


def fr_split_alpha(fr, x, y):
    """opacity for factorization regret fr (nats) at true positions (x, y): fr_alpha above the diagonal (y > x),
    reversed below it (high opacity for low regret), FR_ALPHA's midpoint on it"""
    a = fr_alpha(fr)
    out = np.where(y > x, a, FR_ALPHA[0] + FR_ALPHA[1] - a)
    return np.where(y == x, np.mean(FR_ALPHA), out)


def pool_nodes(X, f, loc):
    """STYLE "runs_pooled": the two grids' nodes (100, 2) each, NaN where no run qualifies. Runs X (n, 2) with FR f now
    and cell loc are ranked by FR within their location; the lowest POOL_Q make the low grid (with POOL_WHERE only
    those whose estimate falls below the diagonal), the highest POOL_Q the high grid (only those above it); a node is
    their POOL_STAT"""
    u = pct_grouped(f, loc)
    return pool_from(X, u <= POOL_Q, u >= 1 - POOL_Q, loc)


def pool_runs():
    """every run for the pooled grids, flat: ({agent: X (N, T, 2) float16}, FR (N, T) float32, cell (N,), environment
    (N,)): the scan's runs of all its environments, then (POOL_MORE) every chunk fig1c_more_runs.py has written so far"""
    import glob
    cell = np.arange(R * R * M) // M
    meta_E = len(np.load(os.path.join(SCAN, "scan_meta.npz"))["eps"])
    X = {a: [] for a in AGENTS}
    r = np.arange(R, dtype=np.float32)
    for a in AGENTS:
        B = np.load(os.path.join(SCAN, f"scan_{a}.npz"))["beliefs"].astype(np.float32)          # (E, 5000, T, 20)
        X[a].append(np.stack([B[..., :R] @ r / B[..., :R].sum(-1), B[..., R:] @ r / B[..., R:].sum(-1)], -1)
                    .reshape(-1, T, 2).astype(np.float16))                      # float16, as the chunks keep them
        del B
    F, loc, env = [fr_runs().reshape(-1, T)], [np.tile(cell, meta_E)], [np.repeat(np.arange(meta_E), R * R * M)]
    chunks = sorted(glob.glob(os.path.join(SCAN, "more", "r*_e*.npz"))) if POOL_MORE else []
    if POOL_MAX_ROUND:                                                          # only the first rounds' chunks
        chunks = [c for c in chunks if int(os.path.basename(c)[1:3]) <= POOL_MAX_ROUND]
    segs = [(0, e) for e in range(meta_E)]                                      # each 5000 runs' round, environment
    for c in chunks:
        if c.endswith(".tmp.npz"):
            continue
        with np.load(c) as z:
            for a in AGENTS:
                X[a].append(z[f"X_{a}"].astype(np.float16))
            F.append(z["fr"])
            loc.append(cell)
            env.append(np.full(len(cell), int(z["env"])))
            segs.append((int(os.path.basename(c)[1:3]), int(z["env"])))
    print(f"pooled runs: {sum(len(v) for v in F)} ({len(chunks)} extra chunks), "
          f"{sum(len(v) for v in F) // (R * R)} per location", flush=True)
    X = {a: np.concatenate(v) for a, v in X.items()}
    POOL_AVAIL.clear()
    n = R * R * M
    for on, a, sub, key, name in ((ESN_10K, "Echo", "esn10k", "X_Echo10k", "the N = 10,000 ESN"),
                                  (LSTM_200, "Trained", "lstm200", "X_Trained200", "the 200-unit LSTM")):
        if not on:                                                              # a replayed network where it has
            continue                                                            # been replayed
        avail = np.zeros(len(segs) * n, bool)
        X[a][:] = 0
        for i, (rd, e) in enumerate(segs):
            path = os.path.join(SCAN, sub, f"r{rd:02d}_e{e:02d}.npz")
            if os.path.exists(path):
                with np.load(path) as z:
                    X[a][i * n:(i + 1) * n] = z[key]
                avail[i * n:(i + 1) * n] = True
        POOL_AVAIL[a] = avail
        print(f"{a} panel: {name} on {avail.sum() // (R * R)} runs per location", flush=True)
    if ESN_10K_ONLY and POOL_AVAIL:                                             # everyone on the runs all have
        avail = np.logical_and.reduce(list(POOL_AVAIL.values()))
        POOL_AVAIL.clear()
        F, loc, env = np.concatenate(F)[avail], np.concatenate(loc)[avail], np.concatenate(env)[avail]
        return {a: v[avail] for a, v in X.items()}, F, loc, env
    return X, np.concatenate(F), np.concatenate(loc), np.concatenate(env)


def wmedian(v, w, g, n_g):
    """per group g (0 .. n_g - 1): the weighted median of v (NaN for an empty group)"""
    o = np.lexsort((v, g))
    gs, vs, cw = g[o], v[o], np.cumsum(w[o], dtype=np.float64)
    start = np.searchsorted(gs, np.arange(n_g))
    end = np.searchsorted(gs, np.arange(n_g), side="right")
    base = np.where(start > 0, cw[np.maximum(start - 1, 0)], 0.)
    total = np.where(end > start, cw[np.maximum(end - 1, 0)] - base, 0.)
    at = np.minimum(np.searchsorted(cw, base + total / 2), len(vs) - 1)
    return np.where(end > start, vs[at], np.nan)


def pool_from(X, low, high, loc, n_loc=R * R, flip=1):
    """the two grids' nodes (n_loc, 2) each from runs X (n, 2) at one moment, the FR classes low / high (n,) bool (or
    the runs' weights, float) and the runs' groups loc (0 .. n_loc - 1: the location, or environment and location);
    flip = -1 swaps the halves the two grids come from"""
    out = []
    k_ = loc % (R * R)
    on = (side(np.stack([k_ // R, k_ % R], -1).astype(float)) == 0) & MIDLINE_BOTH   # a location on the line
    sd = side(X) * flip
    for stat, sel, half in ((LOW_STAT, low, (sd > 0) | on), (HIGH_STAT, high, (sd < 0) | on)):
        if sel.dtype != bool:                                                   # weights: their weighted mean
            w = sel * half if POOL_WHERE and not GRAY_LOW else sel
            if stat == "median":                                                # or median, each coordinate
                k = w > w.max() * 1e-6                                          # (the rest weigh nothing)
                out.append(np.stack([wmedian(X[k, i], w[k], loc[k], n_loc) for i in (0, 1)], -1))
                continue
            sw = np.bincount(loc, w, n_loc)
            out.append(np.stack([np.bincount(loc, w * X[:, i], n_loc) for i in (0, 1)], -1)
                       / np.where(sw > 0, sw, np.nan)[:, None])
            continue
        if POOL_WHERE and not GRAY_LOW:
            sel = sel & half
        if POOL_STAT == "mean":
            n = np.bincount(loc[sel], minlength=n_loc).astype(float)
            node = np.stack([np.bincount(loc[sel], X[sel, i], n_loc) for i in (0, 1)], -1) / np.where(n, n, np.nan)[:, None]
        else:
            node = np.array([np.median(X[sel & (loc == k)], 0) if (sel & (loc == k)).any() else [np.nan, np.nan]
                             for k in range(n_loc)])
        out.append(node)
    return out


def more_cells(Xc, fr):
    """the scan's cell means Xc ({agent: (E, 100, T, 2)}) and cell FR fr (E', 100, T), each over its M runs per cell,
    pooled with every run fig1c_more_runs.py has collected so far for those E environments -> (Xc, fr[:E]) over all"""
    import glob
    E = len(next(iter(Xc.values())))
    S = {a: v.astype(np.float64) * M for a, v in Xc.items()}
    F = fr[:E].astype(np.float64) * M
    n = np.full(E, M)
    for c in sorted(glob.glob(os.path.join(SCAN, "more", "r*_e*.npz"))):
        if c.endswith(".tmp.npz"):
            continue
        with np.load(c) as z:
            e = int(z["env"])
            if e >= E:
                continue
            for a in S:
                S[a][e] += z[f"X_{a}"].astype(np.float64).reshape(R * R, M, T, 2).sum(1)
            F[e] += z["fr"].astype(np.float64).reshape(R * R, M, T).sum(1)
            n[e] += M
    print(f"cell means over {n.min()} - {n.max()} runs per cell, {E} environments", flush=True)
    return ({a: (v / n[:, None, None, None]).astype(np.float32) for a, v in S.items()},
            (F / n[:, None, None]).astype(np.float32))


def side(p):
    """the side of SPLIT's line of points p (..., 2) = (latent A, latent B): > 0 on the low-regret grid's side, < 0 on
    the high's, 0 on the line"""
    x, y = p[..., 0], p[..., 1]
    line, sign = SPLIT
    return sign * {"diag": x - y, "anti": (R - 1) - x - y, "vertical": (R - 1) / 2 - x,
                   "horizontal": (R - 1) / 2 - y}[line]


def split_words():
    """where the low and the high grid are, for the legends"""
    line, sign = SPLIT
    w = {"diag": ("below the diagonal", "above", "above the diagonal", "below"),
         "anti": ("in the lower-left triangle", "upper right", "in the upper-right triangle", "lower left"),
         "vertical": ("on the left", "right", "on the right", "left"),
         "horizontal": ("in the bottom half", "top", "in the top half", "bottom")}[line]
    return w[:2] if sign > 0 else w[2:]


def pool_q():
    """the share of each location's runs at each end of FR for STYLE"""
    return ENV_Q if STYLE == "runs_pooled_env" else POOL_Q


def node_words():
    """GRAY_LOW with both classes as vertices, inked otherwise than grey low and colour high (LOW_COLORED,
    HIGH_NODE_INK): the legend's words, naming each class by its look ("Colored rings", "Black dots", ...)"""
    def name(ring, coloured, ink):
        return ("Colored " if coloured else "Black " if max(ink) < .2 else "Gray ") + ("rings" if ring else "dots")
    lo = name(LOW_RING, LOW_COLORED, GRAY_INK)
    hi = name(HIGH_RING, HIGH_NODE_INK is None, HIGH_NODE_INK or (0., 0., 0.))
    if "weighted" in STYLE:
        return f"{lo}: each location's mean estimate, weighted toward low regret. {hi}: weighted toward high regret"
    return f"{lo}: the mean estimate of each location's {{q}} lowest-regret runs. {hi}: its {{q}} highest"


def pooled_legend(put, fig):
    """fp.LEGEND for STYLE "runs_pooled": two lines centred under the panels, LEG_COLOR [key square], then LEG_POOLED
    -> the key's left edge (px)"""
    y = fp.CB_Y + fp.CB_H / 2
    t = put(0, y, LEG_COLOR, fp.SIZE["cbar"], color=fp.INK[1], va="center")
    words = LEG_GRAY[STYLE] if GRAY_LOW else {"runs_pooled": LEG_POOLED, "runs_pooled_env": LEG_POOLED_ENV,
                                              "runs_pooled_dots": LEG_POOLED_DOTS,
                                              "runs_pooled_weighted": LEG_POOLED_W,
                                              "runs_pooled_weighted_env": LEG_POOLED_W_ENV}[STYLE]
    if GRAY_LOW and GRAY_AS == COLOR_AS == "nodes" and (LOW_COLORED or HIGH_NODE_INK is not None):
        words = node_words()                                                    # the classes' own inks
    elif GRAY_LOW and words.startswith("Gray:") and (max(GRAY_INK) < .2 or GRAY_DASH != "solid"):
        ink = "Black" if max(GRAY_INK) < .2 else "Gray"                          # the low class as drawn
        words = (f"{ink} dashes" if GRAY_DASH != "solid" else ink) + words[4:]
    if GRAY_LOW and STYLE == "runs_pooled_dots" and DOT_COLOR == "distance":                # one ink for both
        words = {"both": "Dots, one per run: each location's {q} lowest- and {q} highest-regret runs",
                 "low": "Dots, one per run: each location's {q} lowest-regret runs",
                 "high": "Dots, one per run: each location's {q} highest-regret runs"}[DOT_SHOW]
    if STYLE == "runs_pooled_dots" and DOT_RENDER == "glow":                    # light, not dots
        words = words.replace("Dots, one per run: each location's", "Glow: every run, each location's")
    if STYLE == "runs_pooled_dots" and DOT_COLOR == "place":
        t.set_text(LEG_COLOR + ", grey as it misses")
    if SPLIT_STACK and not GRAY_LOW:
        words = LEG_GRAY["runs_pooled_weighted" if "weighted" in STYLE else "runs_pooled"]
    elif LOW_PLAIN and not GRAY_LOW:
        words = ("Gray: each location's mean estimate, weighted toward low regret, {lo}. Color: toward high regret, "
                 "{hi}")
    lo, hi = split_words()
    put((fp.X0 + fp.X1) / 2, y + 36, words.format(q=f"{pool_q():.0%}", lo=lo, hi=hi), fp.SIZE["cbar"],
        color=fp.INK[1], ha="center", va="center")
    if STYLE == "runs_pooled_dots" and DOT_COLOR == "distance":                 # words, ramp, its far end
        t.set_text(dist_words()[0])
        t2 = put(0, y, dist_words()[1], fp.SIZE["cbar"], color=fp.INK[1], va="center")
        fig.canvas.draw()
        w, w2 = t.get_window_extent().width, t2.get_window_extent().width
        x = (fp.X0 + fp.X1) / 2 - (w + 8 + DIST_KEY_W + 8 + w2) / 2
        t.set_x(x / fp.W)
        t2.set_x((x + w + 8 + DIST_KEY_W + 8) / fp.W)
        return {"key": int(round(x + w + 8))}
    fig.canvas.draw()
    w = t.get_window_extent().width
    x = (fp.X0 + fp.X1) / 2 - (w + 10 + KEY_PX) / 2
    t.set_x(x / fp.W)
    return {"key": int(round(x + w + 10))}


def legend_text():
    """the words beside the colour key, for STYLE and the FR settings"""
    if STYLE == "position_fr":
        return LEG_ON_LOC if FR_BY_LOCATION else LEG_ON_BIN
    if FR_BINARY:
        return LEG_SPLIT_LOC if FR_BY_LOCATION else LEG_SPLIT_BIN
    if STYLE.startswith("runs"):
        return LEG_RUNS_REL if STYLE.endswith("_rel") else LEG_RUNS
    return LEG_SPLIT_REL if FR_PER_STEP else LEG_SPLIT


def split_legend(put, fig):
    """fp.LEGEND for the "_frsplit" styles: one row centred under the panels, LEG_COLOR [key square]  LEG_SPLIT (or
    LEG_RUNS)"""
    y = fp.CB_Y + fp.CB_H / 2
    t = [put(0, y, LEG_COLOR, fp.SIZE["cbar"], color=fp.INK[1], va="center"),
         put(0, y, legend_text(), fp.SIZE["cbar"], color=fp.INK[1], va="center")]
    fig.canvas.draw()
    w = [a.get_window_extent().width for a in t]
    x = (fp.X0 + fp.X1) / 2 - (w[0] + 10 + KEY_PX + 48 + w[1]) / 2
    t[0].set_x(x / fp.W)
    t[1].set_x((x + w[0] + 10 + KEY_PX + 48) / fp.W)
    return {"key": int(round(x + w[0] + 10))}


def fr_legend(put, fig):
    """fp.LEGEND for STYLE "position_fr": one row centred under the panels, LEG_COLOR [key square]  LEG_FR low [ramp]
    high -> the key's and the ramp's left edges (px)"""
    y = fp.CB_Y + fp.CB_H / 2
    t = [put(0, y, LEG_COLOR, fp.SIZE["cbar"], color=fp.INK[1], va="center"),
         put(0, y, LEG_ON_BIN if FR_BINARY else LEG_FR_REL if FR_PER_STEP else LEG_FR, fp.SIZE["cbar"],
             color=fp.INK[1], va="center"),
         put(0, y, "low", fp.SIZE["cbtick"], color=fp.SOFT[1], va="center"),
         put(0, y, "high", fp.SIZE["cbtick"], color=fp.SOFT[1], va="center")]
    fig.canvas.draw()
    w = [a.get_window_extent().width for a in t]
    x = (fp.X0 + fp.X1) / 2 - (w[0] + 10 + KEY_PX + 56 + w[1] + 12 + w[2] + 6 + RAMP_W + 6 + w[3]) / 2
    t[0].set_x(x / fp.W)
    key = x + w[0] + 10
    t[1].set_x((key + KEY_PX + 56) / fp.W)
    t[2].set_x((key + KEY_PX + 56 + w[1] + 12) / fp.W)
    ramp = key + KEY_PX + 56 + w[1] + 12 + w[2] + 6
    t[3].set_x((ramp + RAMP_W + 6) / fp.W)
    return {"key": int(round(key)), "ramp": int(round(ramp))}


def panels(data, vmax, fr=None):
    """the four panels at every frame: (n_frames, 4, SO, SO, 3) uint8, the grids on white, the lattice behind. STYLE
    "jumps": an edge's colour is its jump share (viridis, 0 - vmax), drawn in order of value; "position": its colour is
    where it truly belongs (position_rgb of its two cells' true midpoint), drawn in a fixed random order"""
    E = len(next(iter(data.values()))["Xc"])
    ed = edges()
    cmap = matplotlib.colormaps["viridis"]
    truth = np.stack([np.repeat(np.arange(R), R), np.tile(np.arange(R), R)], -1).astype(float)
    pos = np.concatenate([np.tile(position_rgb(truth[ed].mean(1)), (E, 1)), np.full((E * len(ed), 1), POS_ALPHA)], 1)
    shuffle = np.random.default_rng(0).permutation(E * len(ed))
    mid = np.tile(truth[ed].mean(1), (E, 1))                                     # each edge's true midpoint
    if STYLE == "position_fr" and not FR_PER_STEP:                                # opacity: the edge's cells' FR at T
        pos[:, 3] = fr_alpha(fr[:E, :, -1][:, ed].mean(-1).ravel())
        shuffle = np.argsort(pos[:, 3], kind="stable")                           # the highest regret on top
    elif STYLE == "position_frsplit" and not FR_PER_STEP:                         # split at the diagonal
        pos[:, 3] = fr_split_alpha(fr[:E, :, -1][:, ed].mean(-1).ravel(), mid[:, 0], mid[:, 1])
        shuffle = np.argsort(pos[:, 3], kind="stable")                           # the most opaque on top
    pooled = STYLE.startswith("runs_pooled")
    runs = STYLE.startswith("runs") and not pooled
    if pooled:                                                                    # one grid per agent from the pool
        loc = np.tile(np.arange(R * R * M) // M, E)
        e_mid = truth[ed].mean(1)                                                # each edge's true midpoint (180)
        e_side = side(e_mid)
        e_up, e_on = e_side < 0, e_side == 0                                    # the high grid's; on the line
        n_side = side(truth)
        c_up_p = (n_side < 0) | ((n_side == 0) & MIDLINE_BOTH)                 # each grid's nodes (the line's:
        c_lo_p = (n_side > 0) | ((n_side == 0) & MIDLINE_BOTH)                 # neither, or both)
        sq = np.array([[R * i + j, R * (i + 1) + j, R * (i + 1) + j + 1, R * i + j + 1]
                       for i in range(R - 1) for j in range(R - 1)])                    # the lattice's squares
        sq_col = position_rgb(truth[sq].mean(1))
        sq_side = side(truth[sq].mean(1))
        sq_lo, sq_hi = sq_side > 0, sq_side < 0                                 # each grid's (across the line: no)
        pcol = position_rgb(truth[ed].mean(1))
    if runs:                                                                      # every run, its cell's truth
        cell = np.arange(R * R * M) // M
        tr = np.tile(np.stack([cell // R, cell % R], -1).astype(float), (E, 1))
        rcol = position_rgb(tr)
        r_up, r_below = tr[:, 1] > tr[:, 0], tr[:, 1] < tr[:, 0]
    nodes = STYLE.endswith("_nodes")
    if nodes:                                                                     # each cell mean, a dot
        cell = np.tile(truth, (E, 1))
        dots = np.concatenate([position_rgb(cell), fr_split_alpha(fr[:E, :, -1].ravel(), cell[:, 0], cell[:, 1])[:, None]],
                              1)
        dorder = np.argsort(dots[:, 3], kind="stable")
        c_up, c_diag = cell[:, 1] > cell[:, 0], cell[:, 1] == cell[:, 0]
    fig = plt.figure(figsize=(fp.SO / 100, fp.SO / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*LIM), ax.set_ylim(*LIM), ax.axis("off")
    lc = LineCollection([], linewidths=LW * .72, antialiased=AA, capstyle="round")
    ax.add_collection(lc)
    if nodes:
        sc = ax.scatter(np.zeros(len(dots)), np.zeros(len(dots)), s=(DOT_PX * .72) ** 2, c=dots[dorder], lw=0,
                        antialiased=AA)
        lc.set_visible(False)
    if runs:
        sc = ax.scatter([], [], s=(RUN_PX * .72) ** 2, lw=0, antialiased=AA)
        lc.set_visible(False)
    if pooled:
        env_ = STYLE in ("runs_pooled_env", "runs_pooled_weighted_env")
        lw_c = (ENV_LW if env_ else POOL_LW) * .72
        lc.set_linewidth(lw_c)
        lc.set_antialiased(True)
        dots_ = STYLE == "runs_pooled_dots"
        node_pt = (DOT_RUN_PX if dots_ else POOL_NODE) * .72
        sc = ax.scatter([], [], s=node_pt ** 2, lw=0, zorder=3, antialiased=not dots_)
        if GRAY_LOW:                                                            # the low-FR class in grey
            wide = 1. if dots_ else GRAY_WIDE
            z_g, z_c = (2.5, 1.5) if GRAY_ON_TOP and not dots_ else (1.5, 2.5)
            lc_g = LineCollection([], linewidths=lw_c * wide, colors=[GRAY_INK + ((ENV_ALPHA,) if env_ else (1.,))],
                                  linestyles=GRAY_DASH, antialiased=True, zorder=z_g)
            ax.add_collection(lc_g)
            sc_g = ax.scatter([], [], s=((ENV_NODE_PX if env_ else GRAY_NODE) * .72 if not dots_ else node_pt * wide) ** 2,
                              lw=0, zorder=z_g + .1, antialiased=not dots_)
            pc_g = PolyCollection([], edgecolors="none", antialiased=True, zorder=z_g - .2)
            pc = PolyCollection([], edgecolors="none", antialiased=True, zorder=z_c - .2)
            ax.add_collection(pc_g)
            ax.add_collection(pc)
            lc.set_zorder(z_c)
            sc.set_zorder(z_c + .1)
            if env_ and COLOR_AS == "nodes":
                sc.set_sizes([(ENV_NODE_PX * .72) ** 2])
            if COLOR_AS == "nodes" and HIGH_LINK:                               # the high points, joined
                lc.set_linestyle(HIGH_LINK)
                lc.set_linewidth(LINK_LW * .72)
            if GRAY_AS == "nodes" and LOW_LINK:                                 # the low points, joined
                lc_g.set_linestyle(LOW_LINK)
                lc_g.set_linewidth(LINK_LW * .72)
                lc_g.set_color([LINK_INK + ((ENV_ALPHA,) if env_ else (1.,))])
        else:                                                                   # the split's line
            c_ = (R - 1) / 2
            if SPLIT_LINE:
                ax.plot(*{"diag": (LIM, LIM), "anti": (LIM, (R - 1 - LIM[0], R - 1 - LIM[1])),
                          "vertical": ((c_, c_), LIM), "horizontal": (LIM, (c_, c_))}[SPLIT[0]], color=".82", lw=.6,
                        zorder=0)
            pc_s = PolyCollection([], edgecolors="none", antialiased=True, zorder=1.8)   # the grids' faces
            ax.add_collection(pc_s)
            f_col = np.concatenate([np.concatenate([sq_col[sq_lo], sq_col[sq_hi]]),
                                    np.full((sq_lo.sum() + sq_hi.sum(), 1), SPLIT_FACES)], 1)
            if SPLIT_STACK:                                                     # the low-regret grids, colourless
                lc_s = LineCollection([], linewidths=STACK_LW * .72, colors=[STACK_INK + (1.,)], antialiased=True,
                                      zorder=1.9)
                ax.add_collection(lc_s)
        if POOL is not None and (env_ or dots_):
            p_tr = np.stack([POOL[2] // R, POOL[2] % R], -1).astype(float)      # each run's true location
            p_side = side(p_tr)
            p_lo, p_up = p_side >= 0, p_side <= 0                               # its grid's side (the line: both)
            p_col = position_rgb(p_tr)
            n_env = int(POOL[3].max()) + 1
            g_env = POOL[3] * R * R + POOL[2]                                   # environment and location
            env_col = np.concatenate([np.tile(pcol, (n_env, 1)), np.full((n_env * len(ed), 1), ENV_ALPHA)], 1)
            env_on = np.tile(e_on, n_env)
    def layers(low, high, alpha, face_alpha):
        """GRAY_LOW: the grids low (grey) and high (colour), (n, 100, 2) nodes each (n = 1, or one per environment),
        each drawn as GRAY_AS / COLOR_AS on its own artists"""
        n = len(low)
        for nd, how, grey in ((low, GRAY_AS, True), (high, COLOR_AS, False)):
            l_, s_, p_ = (lc_g, sc_g, pc_g) if grey else (lc, sc, pc)
            l_.set_segments([])
            s_.set_offsets(np.empty((0, 2)))
            p_.set_verts([])
            if how in ("faces", "edges+faces"):                                # the lattice's squares, filled
                q = nd[:, sq].reshape(-1, 4, 2)
                ok = ~np.isnan(q).any((1, 2))
                p_.set_verts(q[ok])
                p_.set_facecolor([GRAY_INK + (GRAY_FACE_ALPHA if n == 1 else face_alpha,)] if grey else
                                 np.concatenate([np.tile(sq_col, (n, 1)), np.full((n * len(sq), 1), face_alpha)], 1)[ok])
            if how in ("edges", "edges+faces"):
                sg = nd[:, ed].reshape(-1, 2, 2)
                ok = ~np.isnan(sg).any((1, 2))
                l_.set_segments(sg[ok])
                if not grey:
                    l_.set_color(np.concatenate([np.tile(pcol, (n, 1)), np.full((n * len(ed), 1), alpha)], 1)[ok])
                    if n == 1:                                                  # the single grid's own nodes
                        s_.set_offsets(nd[0])
                        s_.set_facecolors(position_rgb(truth))
            elif how == "nodes":
                if (LOW_LINK if grey else HIGH_LINK):                           # joined by the grid's edges
                    sg = nd[:, ed].reshape(-1, 2, 2)
                    l_.set_segments(sg[~np.isnan(sg).any((1, 2))])
                    l_.set_color([LINK_INK + (alpha,)])
                pt = nd.reshape(-1, 2)
                ok = ~np.isnan(pt).any(1)
                s_.set_offsets(pt[ok])
                col = (np.tile([GRAY_INK + (alpha,)], (len(pt), 1)) if grey and not LOW_COLORED else
                       np.tile([tuple(HIGH_NODE_INK) + (alpha,)], (len(pt), 1)) if not grey and HIGH_NODE_INK else
                       np.concatenate([np.tile(position_rgb(truth), (n, 1)), np.full((n * R * R, 1), alpha)], 1))[ok]
                if (LOW_RING if grey else HIGH_RING):                           # a coloured outline, no fill
                    s_.set_facecolors(np.concatenate([col[:, :3], np.full((len(col), 1), RING_FILL)], 1)
                                      if RING_FILL else "none")
                    s_.set_edgecolors(col)
                    s_.set_linewidths(RING_LW * .72)
                else:
                    s_.set_facecolors(col)
                    s_.set_linewidths(0)

    if pooled and POOL is not None:                                             # the FR the runs are ranked by
        fr_pool = POOL[1]
        if FR_WINDOW > 1:                                                       # its mean over the last steps
            c = np.cumsum(POOL[1], 1, dtype=np.float64)
            w_ = c.copy()
            w_[:, FR_WINDOW:] -= c[:, :-FR_WINDOW]
            fr_pool = (w_ / np.minimum(np.arange(1, T + 1), FR_WINDOW)).astype(np.float32)
            del c, w_
    glow_gain, trails = [None], {}

    def calibrate_glow():
        """the gain: Optimal Bayes's last frame, its 99th percentile of density at 92% brightness"""
        t_ = taus()[-1]
        u_ = pct_grouped(lin(fr_pool, t_), POOL[2])
        lo_, hi_ = u_ <= pool_q(), u_ >= 1 - pool_q()
        Xj = blend(POOL[0]["Joint"], t_, 1)
        sd_ = side(Xj)
        cnt = glow_density(Xj[(lo_ & (sd_ > 0) & p_lo) | (hi_ & (sd_ < 0) & p_up)])[0]
        g = -np.log(.08) / np.percentile(cnt[cnt > 0], 99)
        print(f"glow gain {g:.4f}", flush=True)
        return g

    lat = lattice()
    pool_tau = [None, None, None]                                               # the frame's shared FR classes
    out = []
    for i, tau in enumerate(taus()):
        row = []
        for a in AGENTS:
            d = data[a]
            seg = blend(d["Xc"], tau, 2)[:, ed].reshape(-1, 2, 2)                 # (E * 180, 2, 2)
            if pooled:                                                          # each location's lowest / highest
                if POOL is not None:                                            # every run, ranked once per frame
                    if pool_tau[0] != tau:
                        u = pct_grouped(lin(fr_pool, tau), POOL[2])
                        if STYLE.startswith("runs_pooled_weighted"):            # every run, weighted by its rank
                            z = ndtri(u)
                            b_lo, b_hi = np.broadcast_to(WEIGHT_B, 2)
                            pool_tau[:] = [tau, (1 - u) ** WEIGHT_LOW_POW if WEIGHT_LOW_POW else np.exp(-b_lo * z),
                                           np.exp(b_hi * z)]
                        else:
                            pool_tau[:] = [tau, u <= pool_q(), u >= 1 - pool_q()]
                    Xa = blend(POOL[0][a], tau, 1)
                    lo_w, hi_w = pool_tau[1], pool_tau[2]
                    if a in POOL_AVAIL:                                         # only the runs this agent has
                        m_ = POOL_AVAIL[a]
                        lo_w = lo_w & m_ if lo_w.dtype == bool else lo_w * m_
                        hi_w = hi_w & m_ if hi_w.dtype == bool else hi_w * m_
                    if STYLE == "runs_pooled_dots":                             # the runs the grid averages
                        far = DOT_COLOR == "distance"
                        if GRAY_LOW:                                            # low grey, high in colour: all
                            low_ = np.nonzero(lo_w)[0] if DOT_SHOW != "high" else np.zeros(0, int)
                            sc_g.set_offsets(Xa[low_])
                            sc_g.set_facecolors(np.concatenate([dist_rgb(np.linalg.norm(Xa[low_] - p_tr[low_], axis=-1)),
                                                                np.full((len(low_), 1), DOT_RUN_ALPHA)], 1) if far else
                                                [GRAY_INK + (DOT_RUN_ALPHA,)])
                            show = np.nonzero(hi_w)[0] if DOT_SHOW != "low" else np.zeros(0, int)
                        else:
                            on = p_lo & p_up & MIDLINE_BOTH                     # a line location's runs: both
                            sd = side(Xa)
                            show = np.nonzero((lo_w & ((sd > 0) | on) & p_lo) | (hi_w & ((sd < 0) | on) & p_up))[0]
                        lc.set_segments([])
                        if DOT_RENDER == "glow" and GRAY_LOW:                   # both classes, as light
                            show = np.concatenate([low_, show])
                        if far or DOT_COLOR == "place":                         # by distance (far first)
                            dd = np.linalg.norm(Xa[show] - p_tr[show], axis=-1)
                            if DOT_SORT:
                                o = np.argsort(-dd, kind="stable")
                                show, dd = show[o], dd[o]
                            col = (dist_rgb(dd) if far else
                                   p_col[show] * (1 - dist_t(dd))[:, None] + PLACE_GREY * dist_t(dd)[:, None])
                        else:
                            col = p_col[show]
                        if DOT_RENDER == "glow":                                # splatted, not drawn
                            if glow_gain[0] is None:
                                glow_gain[0] = GLOW_GAIN or calibrate_glow()
                            row.append(glow(Xa[show], col, glow_gain[0], trails.setdefault(a, {})))
                            continue
                        sc.set_offsets(Xa[show])
                        sc.set_facecolors(np.concatenate([col, np.full((len(show), 1), DOT_RUN_ALPHA)], 1))
                        fig.canvas.draw()
                        p = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
                        p[lat & LATTICE & (p == 255).all(-1)] = fp.GRID[0]
                        row.append(p)
                        continue
                    if env_:                                                    # the same runs, by environment
                        low, high = pool_from(Xa, lo_w, hi_w, g_env, n_env * R * R)
                        low, high = low.reshape(n_env, R * R, 2), high.reshape(n_env, R * R, 2)
                        if GRAY_LOW:                                            # both, whole: low grey
                            layers(low, high, ENV_ALPHA, ENV_FACE_ALPHA)
                        else:
                            seg_e = np.where(e_up[None, :, None, None], high[:, ed], low[:, ed]).reshape(-1, 2, 2)
                            ok = ~np.isnan(seg_e).any((1, 2)) & ~env_on                 # not across the line
                            lc.set_segments(seg_e[ok])
                            lc.set_color(env_col[ok])
                            sc.set_offsets(np.empty((0, 2)))
                        fig.canvas.draw()
                        p = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
                        p[lat & LATTICE & (p == 255).all(-1)] = fp.GRID[0]
                        row.append(p)
                        continue
                    low, high = pool_from(Xa, lo_w, hi_w, POOL[2])
                else:
                    f = lin(fr[:E], tau).ravel()
                    low, high = pool_nodes(blend(d["X"], tau, 2).reshape(-1, 2), f, loc)    # (100, 2) each
                if GRAY_LOW:                                                    # both grids whole, low grey
                    layers(low[None], high[None], 1., FACE_ALPHA)
                elif SPLIT_STACK and POOL is not None:                          # each half: low grey, high colour
                    low_b, high_a = pool_from(Xa, lo_w, hi_w, POOL[2], flip=-1)
                    lc_s.set_segments(np.where(e_up[:, None, None], low_b[ed], low[ed])[~e_on])
                    lc.set_segments(np.where(e_up[:, None, None], high[ed], high_a[ed])[~e_on])
                    lc.set_color(pcol[~e_on])
                    sc.set_offsets(np.concatenate([high_a[c_lo_p], high[c_up_p]]))
                    sc.set_facecolors(position_rgb(np.concatenate([truth[c_lo_p], truth[c_up_p]])))
                    if SPLIT_FACES:
                        q = np.concatenate([high_a[sq[sq_lo]], high[sq[sq_hi]]])
                        ok = ~np.isnan(q).any((1, 2))
                        pc_s.set_verts(q[ok])
                        pc_s.set_facecolor(f_col[ok])
                else:
                    lc.set_segments(np.where(e_up[:, None, None], high[ed], low[ed])[~e_on])   # not across the
                    if LOW_PLAIN:                                               # line; low grey, thin, no nodes
                        sc.set_offsets(high[c_up_p])
                        sc.set_facecolors(position_rgb(truth[c_up_p]))
                        lc.set_color(np.where(e_up[:, None], pcol, np.array(STACK_INK))[~e_on])
                        lc.set_linewidth(np.where(e_up, POOL_LW, STACK_LW)[~e_on] * .72)
                    else:
                        sc.set_offsets(np.concatenate([low[c_lo_p], high[c_up_p]]))
                        sc.set_facecolors(position_rgb(np.concatenate([truth[c_lo_p], truth[c_up_p]])))
                        lc.set_color(pcol[~e_on])
                    if SPLIT_FACES:                                             # each grid's own squares, filled
                        q = np.concatenate([low[sq[sq_lo]][:0 if LOW_PLAIN else None], high[sq[sq_hi]]])
                        fc = f_col[sq_lo.sum():] if LOW_PLAIN else f_col
                        ok = ~np.isnan(q).any((1, 2))
                        pc_s.set_verts(q[ok])
                        pc_s.set_facecolor(fc[ok])
            elif runs:
                f = lin(fr[:E], tau).ravel()
                if FR_BINARY:                                                   # lowest quarter below, highest above
                    hi, lo = fr_classes(f, np.tile(np.arange(R * R * M) // M, E))
                    al = RUN_ALPHA * ((r_below & lo) | (r_up & hi))
                else:
                    al = (run_alpha_rel if STYLE.endswith("_rel") else run_alpha)(f, r_up, r_below)
                show = np.nonzero(al > .01)[0]
                sc.set_offsets(blend(d["X"], tau, 2).reshape(-1, 2)[show])
                sc.set_facecolors(np.concatenate([rcol[show], al[show, None]], 1))
            elif nodes and FR_PER_STEP:                                         # each cell's FR percentile now
                f = lin(fr[:E], tau).ravel()
                if FR_BINARY:
                    hi, lo = fr_classes(f, np.tile(np.arange(R * R), E))
                    al = np.where((c_up & hi) | (~c_up & ~c_diag & lo), A_ON, A_GHOST)
                else:
                    u = pct(f)
                    al = np.where(c_up, FR_ALPHA[0] + (FR_ALPHA[1] - FR_ALPHA[0]) * u,
                                  FR_ALPHA[1] - (FR_ALPHA[1] - FR_ALPHA[0]) * u)
                    al = np.where(c_diag, np.mean(FR_ALPHA), al)
                o = np.argsort(al, kind="stable")
                sc.set_offsets(blend(d["Xc"], tau, 2).reshape(-1, 2)[o])
                sc.set_facecolors(np.concatenate([dots[o, :3], al[o, None]], 1))
            elif nodes:
                sc.set_offsets(blend(d["Xc"], tau, 2).reshape(-1, 2)[dorder])
            elif STYLE in ("position_fr", "position_frsplit") and FR_PER_STEP:  # each edge's FR percentile now
                f = lin(fr[:E], tau)[:, ed].mean(-1).ravel()
                if FR_BINARY:
                    hi, lo = fr_classes(f, np.tile(np.arange(len(ed)), E))     # split: high above, low below
                    on = np.where(mid[:, 1] > mid[:, 0], hi, lo) if STYLE == "position_frsplit" else hi
                    al = np.where(on, A_ON, A_GHOST)
                else:
                    u = pct(f)
                    al = FR_ALPHA[0] + (FR_ALPHA[1] - FR_ALPHA[0]) * u
                    if STYLE == "position_frsplit":                             # its inverse below the diagonal
                        al = np.where(mid[:, 1] > mid[:, 0], al, FR_ALPHA[0] + FR_ALPHA[1] - al)
                o = np.argsort(al, kind="stable")
                lc.set_segments(seg[o])
                lc.set_color(np.concatenate([pos[o, :3], al[o, None]], 1))
            elif STYLE.startswith("position"):
                lc.set_segments(seg[shuffle])
                lc.set_color(pos[shuffle])
            elif STYLE == "fr":                                                 # FR now: percentile or log scale
                f = lin(fr[:E], tau)[:, ed].mean(-1).ravel()
                if A_RATIO:                                                     # FR / its median now, log scale
                    v = np.clip(np.log10(np.maximum(f, 1e-12) / np.median(f) / A_RATIO[0])
                                / np.log10(A_RATIO[1] / A_RATIO[0]), 0, 1)
                    o = np.argsort(v, kind="stable")
                    lc.set_segments(seg[o])
                    lc.set_color(cmap(v[o]))
                elif FR_BINARY:                                                 # the rest, then low, then high on top
                    hi, lo = fr_classes(f)
                    o = np.argsort(np.where(hi, 2, np.where(lo, 1, 0)), kind="stable")
                    col = np.where(hi[:, None], FR_HIGH, np.where(lo[:, None], FR_LOW, FR_REST)) / 255
                    lc.set_segments(seg[o])
                    lc.set_color(col[o])
                else:
                    v = pct(f) if FR_PER_STEP else np.clip(
                        np.log10(np.maximum(f, 1e-12) / FR_RANGE[0]) / np.log10(FR_RANGE[1] / FR_RANGE[0]), 0, 1)
                    o = np.argsort(v, kind="stable")
                    lc.set_segments(seg[o])
                    lc.set_color(cmap(v[o]))
            else:
                v = lin(d["cum"], tau)[:, ed].mean(-1).ravel()                  # (E * 180,)
                o = np.argsort(v, kind="stable")
                lc.set_segments(seg[o])
                col = cmap(np.clip(v[o] / vmax, 0, 1))
                col[:, 3] = ALPHA + (ALPHA_TOP - ALPHA) * np.clip(v[o] / vmax, 0, 1)
                lc.set_color(col)
            fig.canvas.draw()
            p = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            p[lat & LATTICE & (p == 255).all(-1)] = fp.GRID[0]                             # behind the data: white pixels only
            row.append(p)
        out.append(np.stack(row))
        if i % 40 == 0:
            print(f"frame {i + 1} of {len(taus())}", flush=True)
    plt.close(fig)
    assert out[0].shape[1:3] == (fp.SO, fp.SO), out[0].shape
    print(f"{E} environments per panel", flush=True)
    return out


def quantize(frames):
    """one palette for all frames: GREYS levels of grey for the text, the colour bar's CB_LEVELS viridis colours (STYLEs
    "jumps", "fr") or the key's swatches (the "position" STYLEs), the rest median cut from the panels' pixels; every
    pixel to its nearest palette colour (no dithering)"""
    G = np.round(np.linspace(0, 255, GREYS)).astype(np.int32)
    keep = (np.array([FR_HIGH, FR_LOW, FR_REST], np.int32) if STYLE == "fr" and FR_BINARY and not A_RATIO else
            fp.VIRIDIS.astype(np.int32) if STYLE in ("jumps", "fr") else                              # colour bar
            dist_levels() if STYLE == "runs_pooled_dots" and DOT_COLOR == "distance" else             # the ramp
            key_swatches()[0].reshape(-1, 3).astype(np.int32))                                          # or key
    k = COLOURS - GREYS - len(keep)
    rng = np.random.default_rng(0)
    sample = [np.concatenate([f[fp.PY + 1:fp.PY + 1 + fp.SO, x + 1:x + 1 + fp.SO].reshape(-1, 3)
                              for x in fp.PX])[rng.integers(0, 4 * fp.SO ** 2, 3000)] for f in frames]
    sample = np.concatenate(sample)
    pal = np.asarray(Image.fromarray(sample[None]).quantize(k, method=Image.Quantize.MEDIANCUT,
                                                           dither=Image.Dither.NONE).getpalette()[:3 * k])
    P = np.concatenate([np.repeat(G[:, None], 3, 1), keep, pal.reshape(-1, 3)]).astype(np.int32)
    P = np.unique(P, axis=0)
    out = []
    for f in frames:
        flat = f.reshape(-1, 3).astype(np.int32)
        u, inv = np.unique(flat, axis=0, return_inverse=True)
        near = np.concatenate([np.argmin(((u[j:j + 4096, None, :] - P[None]) ** 2).sum(-1), 1)
                               for j in range(0, len(u), 4096)])
        out.append(P[near][inv.ravel()].reshape(f.shape).astype(np.uint8))
    return out


def render():
    """the GIF's frames (H, W, 3) before quantizing, in STYLE"""
    global N_ENVS
    if STYLE.startswith("runs_pooled"):                                           # pool every environment's runs
        N_ENVS = 40
    data = load()
    vmax = float(f"{max(np.percentile(d['cum'][..., -1], 98) for d in data.values()):.2g}")
    fr = fr_cells() if STYLE in ("fr", "position_fr") or "_frsplit" in STYLE else None
    if CELLS_MORE and fr is not None and not STYLE.startswith("runs"):          # the cell means over more runs
        Xc, fr = more_cells({a: d["Xc"] for a, d in data.items()}, fr)
        for a in AGENTS:
            data[a]["Xc"] = Xc[a]
    global POOL
    POOL = pool_runs() if STYLE.startswith("runs_pooled") else None
    if STYLE.startswith("runs_pooled"):                                           # the legend: key and two lines,
        fp.LEGEND = pooled_legend                                                # the clock's row 26 px lower
        fp.Y_CLOCK, fp.H = fp.Y_CLOCK + 26, fp.H + 26
    if STYLE.startswith("runs"):                                                  # single runs: their own FR
        fr = fr_runs()
        for a, X in load_runs().items():
            data[a]["X"] = X
    if STYLE == "fr" and A_RATIO:                                                 # the colour bar: FR / median
        vmax, fp.VMAX, fp.CBAR = 1., 1., FR_BAR_RATIO
        ticks = (A_RATIO[0], 1, 4, A_RATIO[1])                                  # where 0.5x, 1x, 4x, 15x fall
        fp.CB_TICKS = tuple(np.log10(t / A_RATIO[0]) / np.log10(A_RATIO[1] / A_RATIO[0]) for t in ticks)
        fp.CB_LABELS = tuple(f"{t:g}\u00d7" for t in ticks)
    elif STYLE == "fr" and FR_BINARY:                                             # the legend: three swatches
        vmax, fp.LEGEND = 1., binary_legend
    elif STYLE == "fr":                                                           # the colour bar: FR
        vmax, fp.VMAX, fp.CBAR = 1., 1., FR_BAR_REL if FR_PER_STEP else FR_BAR
        fp.CB_TICKS, fp.CB_LABELS = (0, .5, 1), ("0", "50", "100") if FR_PER_STEP else ("0.1", "1", "10")
    elif STYLE == "position_fr":                                                  # the legend: key and ramp, or words
        fp.LEGEND = split_legend if FR_BINARY else fr_legend
    elif "_frsplit" in STYLE:                                                     # the legend: key square and words
        fp.LEGEND = split_legend
    elif STYLE == "position":                                                     # the legend: a key square
        fp.CBAR, fp.CB_TICKS, fp.CB_W = KEY, (), KEY_PX
    else:
        fp.VMAX = vmax                                                           # the colour bar's top, and ticks
        fp.CB_TICKS = tuple(np.arange(0, vmax + 1e-9, .2 if vmax >= .5 else .1))
        print(f"colour bar: 0 - {vmax:.0%}", flush=True)
    fp.LEVELS = CB_LEVELS                                                        # the bar in even steps, kept exactly
    fp.VIRIDIS = np.array([[int(round(255 * c)) for c in matplotlib.colormaps["viridis"](k / (CB_LEVELS - 1))[:3]]
                           for k in range(CB_LEVELS)], np.uint8)
    layers, bar, cb_x = fp.text_layers()
    static = {n: fp.furnish(a.copy(), bar, cb_x, 0.) for n, a in layers.items()}
    key = key_swatches()[1]
    if STYLE == "fr" and FR_BINARY and not A_RATIO:                               # the three classes' swatches
        n = cb_x["size"]
        y0 = fp.CB_Y + fp.CB_H // 2 - n // 2
        for a in static.values():
            for x, c in zip(cb_x["swatches"], (FR_HIGH, FR_LOW, FR_REST)):
                a[y0:y0 + n, x:x + n] = c
    if STYLE == "runs_pooled_dots" and DOT_COLOR == "distance":                  # the distance ramp
        key = dist_key()
    if "_frsplit" in STYLE or (STYLE == "position_fr" and FR_BINARY) or STYLE.startswith("runs_pooled"):
        y0 = fp.CB_Y + fp.CB_H // 2 - len(key) // 2
        for a in static.values():
            a[y0:y0 + len(key), cb_x["key"]:cb_x["key"] + key.shape[1]] = key
    if STYLE == "position_fr" and not FR_BINARY:
        y0, yr = fp.CB_Y + fp.CB_H // 2 - KEY_PX // 2, fp.CB_Y + fp.CB_H // 2 - RAMP_H // 2
        al = fr_alpha(np.geomspace(*FR_RANGE, RAMP_W))
        ramp = np.round(255 - al * (255 - RAMP_INK)).astype(np.uint8)
        for a in static.values():
            a[y0:y0 + KEY_PX, cb_x["key"]:cb_x["key"] + KEY_PX] = key
            a[yr:yr + RAMP_H, cb_x["ramp"]:cb_x["ramp"] + RAMP_W] = ramp[None, :, None]
    if STYLE == "position":
        y0 = fp.CB_Y + fp.CB_H // 2 - KEY_PX // 2
        for a in static.values():
            a[fp.CB_Y:fp.CB_Y + fp.CB_H + 4, cb_x:cb_x + KEY_PX + 12] = 255              # the bar furnish drew
            a[y0:y0 + KEY_PX, cb_x:cb_x + KEY_PX] = key
    frames = []
    for tau, ps in zip(taus(), panels(data, vmax, fr)):
        a = static[int(np.floor(tau + .5)) + 1].copy()
        for x, p in zip(fp.PX, ps):
            a[fp.PY + 1:fp.PY + 1 + fp.SO, x + 1:x + 1 + fp.SO] = p
        yb = fp.Y_CLOCK - fp.BAR_H // 2
        a[yb:yb + fp.BAR_H, bar[0]:bar[0] + int(round((tau + 1) / T * (bar[1] - bar[0])))] = fp.FILL[0]
        frames.append(a)
    return frames


def main(dst=DST, style=None):
    global STYLE
    STYLE = style or STYLE
    return fp.save_gif(quantize(render()), dst)


if __name__ == "__main__":
    main(*sys.argv[1:3])

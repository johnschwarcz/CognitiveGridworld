"""The ICLR acceptance post as turning landscapes (18 Dec 2026; John, of a post he liked: "a very cool aesthetic we could
borrow (the landscape is also rotating so we see both versions of the whole thing)"). Each agent's point estimates at
every location of the latent space, as a landscape: its height how many runs land there (blurred, one scale for every
panel and frame), its colour how far from the correct location they land (plasma: violet 2 or more steps off, orange
and yellow on target, a log scale from 0.2 steps). A fixed vertical line splits each panel: on its left the landscape of
each location's highest-regret runs, on its right that of the lowest-regret runs, as the 2D versions split at the
diagonal. The landscapes turn under the line, so every location passes through both. The inference steps play first,
turning; then the last step keeps turning to a full revolution, so the loop is seamless. Under the OpenReview
screenshots (fig1c_movie_announce.header); the stage is dark.

    python main/REPLICATION/claude_plots/fig1c_movie_3d.py header.png decision.png out.gif [NAME=VALUE ...]

NAME=VALUE sets one of this module's settings (a Python literal), or fig1c_movie_post_scan's as ps.NAME (ESN_10K=True,
LSTM_200=True: the parameter-matched pair), or fig1c_movie_post's as fp.NAME (fp.AGENTS: the panels' names). In
parallel, a part per process, then the parts joined:
    python main/REPLICATION/claude_plots/fig1c_movie_3d.py header.png - part0.npz "FRAMES=(0, 35)" [NAME=VALUE ...]
    ...
    python main/REPLICATION/claude_plots/fig1c_movie_3d.py assemble header.png - out.gif part0.npz part1.npz ...
("-": no decision box). The second post (18 Dec 2026), iclr_post2_3d_1k.*: MODE="closeness" with the header cut to
the paper's title and TL;DR, fp.AGENTS with "Recurrent Network"; four parts of 35 frames. Then (John, 18 Dec: "slow down
how quickly the panels rotate. Give labels to the x and y axes ... a gif for the distance based accuracy measure and a
gif for the true actual accuracy measure ... removed the minimum across all panels, maybe we should standardize them
(together)?"), iclr_post2_3d_1k_distance.* (MODE="closeness") and iclr_post2_3d_1k_accuracy.* (MODE="accuracy"): one
turn in 280 frames (half the speed), "Latent variable A / B" on the floor along the front edges, every panel's height
on one scale (the minimum and maximum over all panels at the last step: SCALE), and the floor, the scale's minimum,
the stage's own colour; drawn by the renderer's own projection (FAST: plot_surface's polygons, projected and sorted
in numpy, the same pixels ten times faster).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib                                                                # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                  # noqa: E402
from matplotlib.colors import LightSource                                        # noqa: E402
from matplotlib.collections import PolyCollection                               # noqa: E402
from scipy.ndimage import gaussian_filter                                        # noqa: E402
from PIL import Image, ImageDraw, ImageFilter, ImageFont                         # noqa: E402
import fig1c_movie_post as fp                                                    # noqa: E402
import fig1c_movie_post_scan as ps                                               # noqa: E402
import fig1c_movie_announce as fa                                                # noqa: E402

MODE = "density"                                  # the landscape: "density", height how many runs land there and
                                                  # colour their distance from the truth; "closeness", height and
                                                  # colour both the runs' mean closeness to the truth where they land
                                                  # (1 within DIST[0] steps, 0 at DIST[1] or more), sinking to the
                                                  # floor where few land (John, 18 Dec: "i'd want height and color to
                                                  # both indicate closeness to the truth"); "on_target", height how
                                                  # many land there on target (each run counts its closeness);
                                                  # "closeness_true": each true location's mean closeness, smooth
CONF_Q = 60                                       # "closeness": a cell holding this percentile of the counts (Optimal's
                                                  # last low-regret landscape) stands at 1 - 1/e of its closeness
Q = .10                                           # each location's share of runs at either end of regret
G, SIGMA, LIM = 110, 1.8, (-.7, 9.7)              # the landscape's grid over the latent space, its blur (cells)
UP = 2                                            # the surface drawn on a grid this much finer, bicubic (John, 18 Dec:
                                                  # "it looks a bit like there are layers on layers")
HEIGHT_Q, POWER, Z_TOP = 99.7, .55, 2.6           # one height scale: this percentile of Optimal's last low-regret
                                                  # landscape; height = density ** POWER
CMAP, CSPAN, DIST = "plasma", (.15, .95), (.2, 2.)   # colour: far .. on target, the log distance scale (steps)
FLOOR = (10, 10, 16)                              # where few runs land, and the scale's minimum: the stage (John, 18
                                                  # Dec: "removed the minimum across all panels")
FADE = .12                                        # below this height a landscape fades into the floor
SCALE = [0., 1.]                                  # "closeness", "accuracy": the scale's minimum and maximum over all
                                                  # panels (both halves) at the last step, set by frames_() (John:
                                                  # "maybe we should standardize them (together)?")
AXIS_WORDS, AXIS_PT = ("Latent variable A", "Latent variable B"), 15   # on the floor along the front edges
FAST = True                                       # the renderer's own projection (False: plot_surface)
FIELDS = None                                     # fig1c_fields.py's sums: the landscapes from them
AX_RECT = [-.06, -.08, 1.12, 1.12]                # the 3D axes in its panel (was [-.12, -.12, 1.24, 1.24]: room for
                                                  # the axis words)
STAGE, INK, SOFT = (10, 10, 16), (236, 236, 242), (150, 150, 168)
LINE, LINE_GLOW = (250, 205, 110), (242, 184, 75)
ELEV, AZ0 = 36, -60                               # the camera's elevation; its azimuth at the first frame
N_INF, N_TURN = 80, 200                           # frames of the inference steps, then of the last step turning: a
                                                  # turn in 280 frames, half the first versions' speed (John, 18 Dec:
                                                  # "slow down how quickly the panels rotate")
FRAME_MS = 50
P, RENDER, GAP_X = 304, 2.0, 12                   # a panel (px), rendered this much larger, the gap between panels
FRAMES = None                                     # (first, stop): only these frames, to a part file (several processes
                                                  # in parallel; then "assemble" joins the parts)
SHOT_COLOURS, STAGE_COLOURS = 80, 172             # the GIF's palette: screenshots, stage
FONT = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf"
BOLD = matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf"
WORDS = ("Height: how many runs land there.   Color: distance from the correct location, log scale",
         "{d0:g}", "{d1:g}+ steps",
         "Left of each line: high Factorization Regret.   Right: low Factorization Regret")


KEY_ENDS = ("1", "0")                             # "closeness", "accuracy": the key's ends (on target, off)
LEGEND_BY_MODE = {"closeness": "Accuracy", "accuracy": "Accuracy",
                  "on_target": "Height: how many runs land there on target.   Color: their distance from the correct location",
                  "closeness_true": "Height and color: how close each location's estimates land to it"}


def tlog(d):
    return np.clip(np.log(np.maximum(d, DIST[0]) / DIST[0]) / np.log(DIST[1] / DIST[0]), 0, 1)


def colour(t):
    """far (t = 1) .. on target (t = 0), (..., 3) floats"""
    return matplotlib.colormaps[CMAP](CSPAN[1] + (CSPAN[0] - CSPAN[1]) * t)[..., :3]


EDGES = np.linspace(LIM[0], LIM[1], G + 1)
MID = (EDGES[:-1] + EDGES[1:]) / 2


def field(xy, t):
    """the runs' blurred count per cell, and their mean distance (on the log scale) there"""
    H = gaussian_filter(np.histogram2d(xy[:, 0], xy[:, 1], [EDGES, EDGES])[0], SIGMA)
    Ts = gaussian_filter(np.histogram2d(xy[:, 0], xy[:, 1], [EDGES, EDGES], weights=t)[0], SIGMA)
    return H, Ts / np.maximum(H, 1e-9)


def field_true(loc_m, c, R):
    """each true location's mean closeness, smooth over the lattice ((G, G), x first), and its grid"""
    from scipy.ndimage import zoom
    E = (np.bincount(loc_m, c, R * R) / np.maximum(np.bincount(loc_m, minlength=R * R), 1)).reshape(R, R)
    return np.clip(zoom(np.pad(E, 1, mode="edge"), 11, order=3)[11:-11, 11:-11], 0, 1)


def surface(f, ref):
    """a landscape's height (0 - 1.25) and colour scale (0 on target, 1 far) from its field, for MODE"""
    if MODE == "closeness_true":
        return f, 1 - f
    H, tm = f
    if MODE == "density":
        return np.clip(H / ref, 0, 1.25) ** POWER, tm
    if MODE in ("closeness", "accuracy"):                                      # one scale for all panels: its
        v = np.clip(((1 - tm) * (1 - np.exp(-H / ref)) - SCALE[0]) / (SCALE[1] - SCALE[0]), 0, 1)   # minimum 0, its
        return v, tm                                                            # maximum 1; colour the closeness
    return np.clip(H * (1 - tm) / ref, 0, 1.25) ** POWER, tm                    # "on_target"


def reference(f):
    """MODE's one scale, from Optimal's last low-regret field"""
    if MODE == "closeness_true":
        return 1.
    H, tm = f
    if MODE == "density":
        return np.percentile(H, HEIGHT_Q)
    if MODE in ("closeness", "accuracy"):
        return np.percentile(H[H > 1e-3], CONF_Q)
    return np.percentile(H * (1 - tm), HEIGHT_Q)


class _Flat(PolyCollection):
    """polygons already projected and sorted far to near, in a 3D axes (whose draw asks each collection's depth)"""

    def __init__(self, verts, colours):
        super().__init__(verts, facecolors=colours, edgecolors=colours, linewidths=0, antialiaseds=False)

    def do_3d_projection(self):
        return 0.


def _project(ax, X, Y, Z, rgb):
    """what plot_surface(X, Y, Z, facecolors=rgb, rstride=cstride=1) draws, in numpy: cell (i, j)'s quad (i, j),
    (i, j + 1), (i + 1, j + 1), (i + 1, j) in rgb[i, j], sorted as Poly3DCollection sorts (mean projected depth,
    farthest first, stable) -> (verts (n, 4, 2), colours (n, 3)); 4-5x faster than its per-polygon Python"""
    from mpl_toolkits.mplot3d import proj3d
    q = [np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], -1).reshape(-1, 4) for A in (X, Y, Z)]
    tx, ty, tz = proj3d._proj_transform_vec(np.stack([q[0].ravel(), q[1].ravel(), q[2].ravel(),
                                                      np.ones(q[0].size)]), ax.get_proj())
    order = np.argsort(-tz.reshape(-1, 4).mean(1), kind="stable")
    return (np.stack([tx.reshape(-1, 4), ty.reshape(-1, 4)], -1)[order],
            rgb[:-1, :-1].reshape(-1, rgb.shape[-1])[order])


class Renderer:
    """one 3D axes, reused: a landscape at an azimuth -> (px, px, 3) uint8"""

    def __init__(self, px):
        self.fig = plt.figure(figsize=(px / 100, px / 100), dpi=100, facecolor=np.array(STAGE) / 255)
        self.ax = self.fig.add_axes(AX_RECT, projection="3d", facecolor=np.array(STAGE) / 255)
        self.ax.set_axis_off()
        self.surf = None
        g = np.linspace(-.5, 9.5, G * UP) if MODE == "closeness_true" else np.linspace(MID[0], MID[-1], G * UP)
        self.lim = (-.5, 9.5) if MODE == "closeness_true" else LIM
        self.X, self.Y = np.meshgrid(g, g, indexing="ij")
        self.words = [self.ax.text(0, 0, 0, w, color=np.array(SOFT) / 255, fontsize=AXIS_PT, ha="center",
                                   va="center") for w in AXIS_WORDS]

    def __call__(self, h, tm, azim):
        if UP > 1:                                                              # smooth, finer: bicubic
            from scipy.ndimage import zoom
            h, tm = np.clip(zoom(h, UP, order=3), 0, 1.3), np.clip(zoom(tm, UP, order=3), 0, 1)
        k = np.clip(h / FADE, 0, 1)[..., None]                                  # the empty floor: lit first,
        rgb = LightSource(azdeg=azim + 140, altdeg=45).shade_rgb(colour(tm), h * 6, blend_mode="soft")   # then
        rgb = np.array(FLOOR) / 255 * (1 - k) + rgb * k                         # faded to exactly the stage
        if self.surf is not None:
            self.surf.remove()
        self.ax.set_xlim(*self.lim), self.ax.set_ylim(*self.lim), self.ax.set_zlim(0, 6)
        self.ax.set_box_aspect((1, 1, .42))
        self.ax.view_init(elev=ELEV, azim=azim)
        if FAST:                                                                # plot_surface's polygons, projected
            self.surf = _Flat(*_project(self.ax, self.X, self.Y, h * Z_TOP, rgb))   # and depth-sorted here
            self.ax.add_collection(self.surf, autolim=False)
        else:
            self.surf = self.ax.plot_surface(self.X, self.Y, h * Z_TOP, facecolors=rgb, rstride=1, cstride=1,
                                             linewidth=0, antialiased=False, shade=False)
        lo, hi, off = self.lim[0], self.lim[1], .75                             # each axis named along its edge
        a, mid = np.radians(azim), (self.lim[0] + self.lim[1]) / 2              # nearer the camera, fading as it
        for t, (xyz, zdir, vis) in zip(self.words, (                            # turns edge-on (where it swaps)
                ((mid, hi + off if np.sin(a) > 0 else lo - off, 0), "x", abs(np.sin(a))),
                ((hi + off if np.cos(a) > 0 else lo - off, mid, 0), "y", abs(np.cos(a))))):
            t.set_position_3d(xyz, zdir)
            t.set_alpha(float(np.clip(1.8 * vis - .25, 0, 1)))
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[..., :3].copy()


BEAD_Y = 36                                       # the bead on top of each panel's line (px from the panel's top)


def line_layer():
    """the split line with its glow and the bead on top, added onto a panel: (P, P, 3) int"""
    c = P // 2
    glow = Image.new("RGB", (P, P), (0, 0, 0))
    d = ImageDraw.Draw(glow)
    d.line([(c, BEAD_Y), (c, P - 14)], fill=LINE_GLOW, width=5)
    d.ellipse([c - 6, BEAD_Y - 6, c + 6, BEAD_Y + 6], fill=LINE)
    a = np.asarray(glow.filter(ImageFilter.GaussianBlur(3.5))).astype(int)
    core = Image.new("RGB", (P, P), (0, 0, 0))
    d = ImageDraw.Draw(core)
    d.line([(c, BEAD_Y), (c, P - 14)], fill=LINE, width=1)
    d.ellipse([c - 3, BEAD_Y - 3, c + 3, BEAD_Y + 3], fill=(255, 228, 160))
    return a + np.asarray(core).astype(int)


BAR_END = [None]                                  # where the clock's bar ends: before the colour key in its row


def stage_layout():
    """the stage's static parts: (background (h, W, 3), the panels' left x, their top y, the clock's y and bar); the
    colour key sits right-aligned in the clock's row (John, 18 Dec: 'put it into the same row as inference step'),
    the clock's bar ending before it"""
    W = fp.W
    x0 = (W - 4 * P - 3 * GAP_X) // 2
    xs = [x0 + j * (P + GAP_X) for j in range(4)]
    y_name, y_desc, y_pan = 22, 49, 78
    y_clock = y_pan + P + 30
    h = y_clock + 30
    im = Image.new("RGB", (W, h), STAGE)
    d = ImageDraw.Draw(im)
    fb, fn = ImageFont.truetype(BOLD, 19), ImageFont.truetype(FONT, 16)
    for x, (name, desc) in zip(xs, fp.AGENTS):
        d.text((x + P // 2, y_name), name, fill=INK, font=fb, anchor="mm")
        d.text((x + P // 2, y_desc), desc, fill=SOFT, font=fn, anchor="mm")
    ramp_w, ramp_h = 120, 12
    score = MODE in ("closeness", "accuracy")                                  # a score: the key low to high,
    if score:                                                                   # no numbers (John, 18 Dec: "flip
        t0, t1 = LEGEND_BY_MODE[MODE], ""                                       # the order of the cbar and then we
    else:                                                                       # dont even need the 0, 1")
        t0, t1 = LEGEND_BY_MODE.get(MODE, WORDS[0]) + "   " + WORDS[1].format(d0=DIST[0]), WORDS[2].format(d1=DIST[1])
    w = d.textlength(t0, font=fn) + 10 + ramp_w + (8 + d.textlength(t1, font=fn) if t1 else 0)
    x = fp.X1 - w
    BAR_END[0] = int(x) - 28
    d.text((x, y_clock), t0, fill=INK, font=fn, anchor="lm")
    x += d.textlength(t0, font=fn) + 10
    ramp = (255 * colour(np.linspace(1, 0, ramp_w) if score else np.linspace(0, 1, ramp_w))).round().astype(np.uint8)
    im.paste(Image.fromarray(np.repeat(ramp[None], ramp_h, 0)), (int(round(x)), y_clock - ramp_h // 2))
    d.text((x + ramp_w + 8, y_clock), t1, fill=INK, font=fn, anchor="lm")
    return np.asarray(im), xs, y_pan, y_clock, ramp


def clock(a, y, step, frac, xs=(), y_pan=0):
    """the clock's words and its bar, and each panel's two labels, drawn on the stage a (in place)"""
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    fs = ImageFont.truetype(FONT, 13)
    for x in xs:                                                                # over the panels, so after them:
        c = x + P // 2                                                          # "Factorization Regret" once,
        d.text((c, y_pan + 6), "Factorization Regret", fill=SOFT, font=fs, anchor="ma")   # above the bead;
        d.text((c - 14, y_pan + BEAD_Y), "High", fill=SOFT, font=fs, anchor="rm")         # high to its left,
        d.text((c + 14, y_pan + BEAD_Y), "Low", fill=SOFT, font=fs, anchor="lm")          # low to its right
    f = ImageFont.truetype(FONT, 18)
    d.text((fp.M, y), fp.CLOCK.format(step), fill=INK, font=f, anchor="lm")
    x0 = fp.M + int(d.textlength(fp.CLOCK.format(30), font=f)) + 18
    x1 = BAR_END[0] or fp.X1
    d.rectangle([x0, y - 3, x1, y + 3], fill=(42, 42, 54))
    d.rectangle([x0, y - 3, x0 + int(frac * (x1 - x0)), y + 3], fill=(150, 150, 168))
    a[:] = np.asarray(im)


def frames_():
    if FIELDS:                                                                  # summed landscapes (fig1c_fields)
        return frames_from(FIELDS)
    return frames_pooled()


def frames_from(path):
    """frames_pooled's frames from fig1c_fields.py's sums (the runs of many machines): its fields, made from the
    unblurred sums as field() makes them"""
    with np.load(path) as z:
        qi = int(np.argmin(np.abs(z["q"] - Q)))
        assert abs(z["q"][qi] - Q) < 1e-9, f"{path} has no sums for Q = {Q}"
        H_all, T_all = z["H"][qi], z["Tacc" if MODE == "accuracy" else "Tcls"][qi]
        print(f"{path}: {int(z['n_runs'])} runs, Q = {Q}", flush=True)

    def fields_at(k):
        return {(a, cls): (H := gaussian_filter(H_all[k, ai, ci].astype(np.float64), SIGMA),
                           gaussian_filter(T_all[k, ai, ci].astype(np.float64), SIGMA) / np.maximum(H, 1e-9))
                for ai, a in enumerate(ps.AGENTS) for ci, cls in enumerate(("high", "low"))}
    return _frames(fields_at, fields_at(N_INF - 1))


def frames_pooled():
    ps.N_ENVS = 40
    X, F, loc, _ = ps.pool_runs()
    avail = {a: m.copy() for a, m in ps.POOL_AVAIL.items()}
    R, T = ps.R, ps.T
    c = np.cumsum(F, 1, dtype=np.float64)                                       # regret over the last 3 steps
    w = c.copy()
    w[:, 3:] -= c[:, :-3]
    fr = (w / np.minimum(np.arange(1, T + 1), 3)).astype(np.float32)
    del c, w, F
    tr = np.stack([loc // R, loc % R], -1).astype(np.float32)
    taus = np.linspace(0, T - 1, N_INF)

    def make_fields(tau):
        u = ps.pct_grouped(ps.lin(fr, tau), loc)
        out = {}
        for a in ps.AGENTS:
            xa = ps.blend(X[a], tau, 1)
            frac = avail[a].mean() if a in avail else 1.                        # the share of runs it has: its
            for cls, m in (("high", u >= 1 - Q), ("low", u <= Q)):              # counts scaled up by it, so a
                if a in avail:                                                  # network replayed on fewer runs
                    m = m & avail[a]                                            # stands as high as the others
                t = (1. - (np.abs(xa[m] - tr[m]) < .5).all(1) if MODE == "accuracy" else    # wrong cell: 1
                     tlog(np.linalg.norm(xa[m] - tr[m], axis=1)))
                if MODE == "closeness_true":
                    out[a, cls] = field_true(loc[m], 1 - t, R)
                else:
                    H, tm = field(xa[m], t)
                    out[a, cls] = (H / frac, tm)
        return out

    return _frames(lambda k: make_fields(taus[k]), make_fields(T - 1))


def _frames(fields_at, last):
    """the frames, fields_at(k) the landscapes at frame k of the inference steps, last those of the last step"""
    T = ps.T
    taus = np.linspace(0, T - 1, N_INF)
    n = N_INF + N_TURN
    azims = AZ0 + 360 * np.arange(n) / n
    bg, xs, y_pan, y_clock, ramp = stage_layout()
    line = line_layer()
    ren = Renderer(int(round(P * RENDER)))
    ref = reference(last["Joint", "low"])
    if MODE in ("closeness", "accuracy"):                                       # one scale for all panels
        inside = (MID >= -.5) & (MID <= 9.5)
        v = np.stack([((1 - tm) * (1 - np.exp(-H / ref)))[np.ix_(inside, inside)] for H, tm in last.values()])
        SCALE[:] = [float(v.min()), float(v.max())]
        print("scale", SCALE, flush=True)
    for k in range(n):
        if FRAMES is not None and not FRAMES[0] <= k < FRAMES[1]:              # another process's
            continue
        fields = fields_at(k) if k < N_INF - 1 else last
        a_img = bg.copy()
        for x, a in zip(xs, ps.AGENTS):
            L = ren(*surface(fields[a, "high"], ref), azims[k])
            Rr = ren(*surface(fields[a, "low"], ref), azims[k])
            pan = np.concatenate([L[:, :L.shape[1] // 2], Rr[:, Rr.shape[1] // 2:]], 1)
            pan = np.asarray(Image.fromarray(pan).resize((P, P), Image.LANCZOS)).astype(int)
            a_img[y_pan:y_pan + P, x:x + P] = np.clip(pan + line, 0, 255).astype(np.uint8)
        tau = taus[min(k, N_INF - 1)]
        clock(a_img, y_clock, int(np.floor(tau + .5)) + 1, (tau + 1) / T, xs, y_pan)
        print(f"frame {k + 1} of {n}", flush=True)
        yield a_img, ramp


def quantize(stage_frames, ramp, k):
    """one palette for the stage: the ramp's colours and the text greys exactly, the rest median cut"""
    keep = np.unique(np.concatenate([ramp[::5], np.array([STAGE, INK, SOFT, (42, 42, 54), (150, 150, 168)])]),
                     axis=0)
    rng = np.random.default_rng(0)
    sample = np.concatenate([f.reshape(-1, 3)[rng.integers(0, f.shape[0] * f.shape[1], 8000)] for f in stage_frames])
    med = Image.fromarray(sample[None]).quantize(k - len(keep), method=Image.Quantize.MEDIANCUT,
                                                dither=Image.Dither.NONE)
    P_ = np.concatenate([np.asarray(med.getpalette()[:3 * (k - len(keep))]).reshape(-1, 3), keep]).astype(np.uint8)
    pal = Image.new("P", (1, 1))
    pal.putpalette(P_.ravel().tolist() + [0] * (768 - P_.size))
    return [np.asarray(Image.fromarray(f).quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB"))
            for f in stage_frames]


def main(header_path, decision_path, dst, parts=()):
    out, ramp = [], None
    if parts:                                                                   # "assemble": the parts' frames
        for p in parts:
            with np.load(p) as z:
                out += list(z["frames"])
                ramp = z["ramp"]
    else:
        for f, ramp in frames_():
            out.append(f)
        if FRAMES is not None:                                                  # a part: kept for "assemble"
            np.savez(dst, frames=np.stack(out), ramp=ramp)
            print(f"part {FRAMES}: {len(out)} frames -> {dst}", flush=True)
            return
    out = quantize(out, ramp, STAGE_COLOURS)
    top = fa.header([p for p in (header_path, decision_path) if p and p != "-"], fp.W)   # "-": no decision box
    top = np.asarray(Image.fromarray(top).quantize(SHOT_COLOURS, method=Image.Quantize.MEDIANCUT,
                                                   dither=Image.Dither.NONE).convert("RGB"))
    fp.FRAME_MS, fp.FIRST_MS, fp.LAST_MS = FRAME_MS, FRAME_MS, FRAME_MS          # turning: no holds
    return fp.save_gif([np.concatenate([top, f]) for f in out], dst)


if __name__ == "__main__":
    import ast
    if sys.argv[1] == "assemble":                                               # assemble header decision out parts
        main(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
        sys.exit()
    for kv in sys.argv[4:]:
        k, v = kv.split("=", 1)
        mod, k = ((ps, k[3:]) if k.startswith("ps.") else (fp, k[3:]) if k.startswith("fp.") else
                  (sys.modules[__name__], k))
        assert hasattr(mod, k), k
        setattr(mod, k, ast.literal_eval(v))
    main(*sys.argv[1:4])

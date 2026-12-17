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

    python main/REPLICATION/claude_plots/fig1c_movie_post_scan.py [out.gif] [jumps | position]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
from matplotlib.collections import LineCollection                                # noqa: E402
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
STYLE = "jumps"                                   # the edges' colour: "jumps" (their jump share) or "position"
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
    p = [np.take(X, int(np.clip(s + d, 0, T - 1)), axis=axis) for d in (-1, 0, 1, 2)]
    return .5 * ((2 * p[1]) + (-p[0] + p[2]) * f + (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3]) * f ** 2
                 + (-p[0] + 3 * p[1] - 3 * p[2] + p[3]) * f ** 3)


def lin(V, tau):
    """plot_fig1c_measures_movie._lin: linear between the steps of V (..., T) at tau"""
    s = int(np.floor(tau))
    if s >= T - 1:
        return V[..., T - 1]
    f = tau - s
    return (1 - f) * V[..., s] + f * V[..., s + 1]


def taus():
    """the movie's clock (plot_fig1c_measures_movie._taus without the final hold), every other frame"""
    return np.linspace(0, T - 1, int((T - 1) * STEP_S * FPS) + 1)[::2]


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
KEY_PX = 40


def position_rgb(p):
    """STYLE "position": the colour of true position p (..., 2) = (r_g, r_c), 0 - 9: the bilinear blend of the four
    corners' colours"""
    from matplotlib.colors import to_rgb
    u, v = p[..., :1] / (R - 1), p[..., 1:2] / (R - 1)
    c = {k: np.array(to_rgb(h)) for k, h in CORNERS.items()}
    return (1 - u) * (1 - v) * c[0, 0] + u * (1 - v) * c[9, 0] + (1 - u) * v * c[0, 9] + u * v * c[9, 9]


def panels(data, vmax):
    """the four panels at every frame: (n_frames, 4, SO, SO, 3) uint8, the grids on white, the lattice behind. STYLE
    "jumps": an edge's colour is its jump share (viridis, 0 - vmax), drawn in order of value; "position": its colour is
    where it truly belongs (position_rgb of its two cells' true midpoint), drawn in a fixed random order"""
    E = len(next(iter(data.values()))["Xc"])
    ed = edges()
    cmap = matplotlib.colormaps["viridis"]
    truth = np.stack([np.repeat(np.arange(R), R), np.tile(np.arange(R), R)], -1).astype(float)
    pos = np.concatenate([np.tile(position_rgb(truth[ed].mean(1)), (E, 1)), np.full((E * len(ed), 1), POS_ALPHA)], 1)
    shuffle = np.random.default_rng(0).permutation(E * len(ed))
    fig = plt.figure(figsize=(fp.SO / 100, fp.SO / 100), dpi=100, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(*LIM), ax.set_ylim(*LIM), ax.axis("off")
    lc = LineCollection([], linewidths=LW * .72, antialiased=AA, capstyle="round")
    ax.add_collection(lc)
    lat = lattice()
    out = []
    for i, tau in enumerate(taus()):
        row = []
        for a in AGENTS:
            d = data[a]
            seg = blend(d["Xc"], tau, 2)[:, ed].reshape(-1, 2, 2)                 # (E * 180, 2, 2)
            if STYLE == "position":
                lc.set_segments(seg[shuffle])
                lc.set_color(pos[shuffle])
            else:
                v = lin(d["cum"], tau)[:, ed].mean(-1).ravel()                  # (E * 180,)
                o = np.argsort(v, kind="stable")
                lc.set_segments(seg[o])
                col = cmap(np.clip(v[o] / vmax, 0, 1))
                col[:, 3] = ALPHA + (ALPHA_TOP - ALPHA) * np.clip(v[o] / vmax, 0, 1)
                lc.set_color(col)
            fig.canvas.draw()
            p = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            p[lat & (p == 255).all(-1)] = fp.GRID[0]                             # behind the data: white pixels only
            row.append(p)
        out.append(np.stack(row))
        if i % 40 == 0:
            print(f"frame {i + 1} of {len(taus())}", flush=True)
    plt.close(fig)
    assert out[0].shape[1:3] == (fp.SO, fp.SO), out[0].shape
    print(f"{E} environments per panel", flush=True)
    return out


def quantize(frames):
    """one palette for all frames: GREYS levels of grey for the text, the colour bar's CB_LEVELS viridis colours (STYLE
    "jumps"), the rest median cut from the panels' pixels (and the key square's); every pixel to its nearest palette
    colour (no dithering)"""
    G = np.round(np.linspace(0, 255, GREYS)).astype(np.int32)
    keep = fp.VIRIDIS.astype(np.int32) if STYLE == "jumps" else np.zeros((0, 3), np.int32)    # the colour bar
    k = COLOURS - GREYS - len(keep)
    rng = np.random.default_rng(0)
    sample = [np.concatenate([f[fp.PY + 1:fp.PY + 1 + fp.SO, x + 1:x + 1 + fp.SO].reshape(-1, 3)
                              for x in fp.PX])[rng.integers(0, 4 * fp.SO ** 2, 3000)] for f in frames]
    if STYLE == "position":                                                       # the key square, weighted up
        sample += [frames[0][fp.CB_Y - KEY_PX // 2:fp.CB_Y + fp.CB_H + KEY_PX // 2].reshape(-1, 3)] * 8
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
    data = load()
    vmax = float(f"{max(np.percentile(d['cum'][..., -1], 98) for d in data.values()):.2g}")
    if STYLE == "position":                                                       # the legend: a key square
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
    if STYLE == "position":
        y0 = fp.CB_Y + fp.CB_H // 2 - KEY_PX // 2
        g = (np.arange(KEY_PX) + .5) / KEY_PX * (R - 1)
        key = (255 * position_rgb(np.stack(np.meshgrid(g, g[::-1]), -1))).round().astype(np.uint8)
        for a in static.values():
            a[fp.CB_Y:fp.CB_Y + fp.CB_H + 4, cb_x:cb_x + KEY_PX + 12] = 255              # the bar furnish drew
            a[y0:y0 + KEY_PX, cb_x:cb_x + KEY_PX] = key
    frames = []
    for tau, ps in zip(taus(), panels(data, vmax)):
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

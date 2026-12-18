"""The grids row of the corner-unfolding movie as a 1 x 4 for posting (e.g. LinkedIn), labelled for readers who do not
know the project (17 Dec 2026; John: "change 't = ...' to 'Inference step = ...' ... let's avoid notes ... the axes
labels would be immediately understood to someone who has no idea about the project ... the cbar ... is hard to read
and unclear what the color means. Maybe a figure title"; then: "a better hook ... remove the numbers from the axes
labels and ticks ... a backgrid dotted grid of the true latent space"; then: "fit the title on 1 line ... 'Percent of
point estimates that jumped across corners in latent space' ... the bar and label in 1 row ... fade edges below 10%"; then: "sharpen the paradox ... with wording ... put the inference
step row on the bottom as well ... drop the 'Percent of' and 'in latent space' from the cbar label ... make all of the
grids a bit larger so they're not thinner than their titles or subtitles").

Input:  figure_bin/fig1c_movie_crossings_combined.gif, made by fig1c_crossings.py movie(combined=True): 3 rows x 4
        agents, 1496 x 1098 px, 363 frames (362 at 40 ms, the last held 1240 ms).
Output: figure_bin/fig1c_movie_grids_post.gif

Kept from the input: the bottom row's four panels inside their frames, 261 x 261 px each, enlarged to 283 x 283 by
nearest neighbour (each pixel copied once or twice; no colour changes). Each panel
shows the 39 environments' grids of cell means: for every true cell (r_g, r_c), the agent's posterior mean averaged over
that cell's 50 streams, joined to its grid neighbours. Each edge is coloured by the share of its two cells' streams that
have made any crossing so far (viridis from 0 to 0.64, clipped above). A crossing is a marginal belief moving >= 0.25 of
its mass between the two ends of its range in one step. Everything else is redrawn:
- a one-line title (the hook);
- the agents' names, each with one line on what it knows of the latents' interaction;
- the axis labels, without numbers;
- behind the data, the true latent space as a dotted 10 x 10 lattice (the integer values 0 - 9 of both latents, placed
  from the input's ticks at 0 and 9). It shows where a perfect estimate of each value pair would sit, and is drawn only
  on the panels' white pixels, so the data are drawn over it;
- optionally (fade > 0; off by default), edges below the fade drawn at 45% of their colour on white, the colour bar's
  range below it too. This is exact from the pixels: the input drew the edges in order of value, highest on top, so
  recolouring a pixel by its value gives what redrawing the edges would;
- below the panels, the clock as "Inference step = N" with its progress bar, then the colour bar in % with its label
  beside it. Input frame i is step floor(tau + 0.5) + 1, with tau = 29 i / 362, as plot_fig1c_measures_movie._clock
  draws it.
Every other frame is kept, 80 ms each, so the pace is unchanged at 0.5 s per step. The first frame is held 0.6 s and
the last 3 s. That gives 182 frames, under the 250 that the strictest GIF limits (LinkedIn ads) allow. The colours are
the input's (64 viridis levels and white), plus (with a fade) their faded versions, greys for the text and lattice, and a few blends
at the colour bar's tip.

    python main/REPLICATION/claude_plots/fig1c_movie_post.py [in.gif] [out.gif] [fade, default 0]
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                   # noqa: E402
from PIL import Image, ImageSequence                                             # noqa: E402

FIG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figure_bin")
SRC = os.path.join(FIG, "fig1c_movie_crossings_combined.gif")
DST = os.path.join(FIG, "fig1c_movie_grids_post.gif")

# the input's geometry, measured on its frames
IN_X = (83, 380, 676, 974)        # left frame line of each agent's bottom-row panel: Optimal, Trained RNN, Naive, ESN
IN_Y = 801                        # their top frame line; the data inside a frame: [x + 2, x + 263) x [y + 2, y + 263)
S = 261
TICK = {0: 13, 9: 246}            # data 0 and 9 inside it: the x ticks' columns
YTICK = {0: 246, 9: 14}           # and the y ticks' rows
T, N_IN = 30, 363                 # steps; input frames (tau = 29 i / 362)
VMAX = 0.64                       # the colour bar's top, as in the input (98th percentile, 2 significant digits)
LEVELS = 64                       # the input's viridis palette: cmap(k / 63), k = 0 .. 63

# words
KICKER = None                     # a smaller line above the title, if any
TITLE = None                      # a title above the panels, if any (John, 17 Dec: "remove the 'Independence must
                                  # be...' title"; it was "Independence must be learned, not assumed")
TITLE_WEIGHT = "bold"
LEGEND = None                     # if set, legend(put, fig) draws the bottom row's legend in place of the colour bar's
                                  # and returns what the caller paints (furnish then draws no colour bar)
AGENTS = (("Optimal Bayes", "knows how they interact"), ("Recurrent Neural Network", "learned how they interact"),
          ("Naive Bayes", "assumes they're independent"), ("Echo State Network", "fails to learn how they interact"))
XLAB, YLAB = "Latent variable A", "Latent variable B"   # 18 Dec 2026, John: instead of "Estimated Latent A"
CLOCK = "Inference step = {}"
CBAR = "Point estimates that jumped across corners"
CB_TICKS = (0, .2, .4, .6)
CB_LABELS = None                  # the ticks' labels, if not percentages of the value

# layout, px from the top left (fig1c_movie_announce stacks the OpenReview screenshots above it)
W, H = 1280, 548
M = 24                            # left margin: the title and the clock start here
X0, GAP = 54, 20                  # the first panel's left frame line; space between frames
BOX = 285                         # a panel with its frame lines: as wide as its name and description
SO = BOX - 2                      # the input's S x S data, enlarged to SO x SO
PX = [X0 + c * (BOX + GAP) for c in range(4)]
X1 = PX[-1] + BOX                 # right of the last frame
Y_KICKER, Y_TITLE = 22, 30        # (used only with a KICKER or TITLE)
Y_NAME, Y_DESC = 30, 57
PY = 94                           # the frames' top line
Y_XLAB = PY + BOX + 9
CB_Y, CB_H, CB_W, CB_GAP = 438, 16, 400, 16     # below the panels: the colour bar's row (its label ends CB_GAP before
Y_CLOCK = 510                     # it), then, last, the clock's row (John: "move the inference step bar to the bottom")
BAR_H = 8
# font sizes, px (the feed shows the GIF at about 555 px wide: x 0.43)
SIZE = dict(kicker=22, title=42, clock=20, name=19, desc=17, label=18, cbar=18, cbtick=16)

# the true latent space: values 0 - 9 of both latents inside a panel, from the ticks (in the enlarged panel: input
# pixel c is centred at (c + 0.5) SO / S - 0.5); dotted, one pixel in DOT
LAT_X = np.round((TICK[0] + np.arange(10) * (TICK[9] - TICK[0]) / 9 + .5) * SO / S - .5).astype(int)
LAT_Y = np.round((YTICK[0] + np.arange(10) * (YTICK[9] - YTICK[0]) / 9 + .5) * SO / S - .5).astype(int)
DOT = 3

FADE, TINT = 0., .45              # edges below FADE are drawn faded, TINT of their colour on white (0: none)

RAMP = np.round(np.linspace(0, 255, 96)).astype(int)       # the input's greys
SNAP = np.array([RAMP[np.abs(RAMP - v).argmin()] for v in range(256)], np.uint8)


def grey(v):
    """the input palette's grey nearest to v (0 - 255), as an RGB tuple and as a matplotlib colour"""
    g = int(RAMP[np.abs(RAMP - v).argmin()])
    return (g, g, g), f"#{g:02x}{g:02x}{g:02x}"


INK, MID, SOFT, LINE, TRACK, FILL, GRID = (grey(v) for v in (30, 95, 110, 150, 232, 150, 175))
VIRIDIS = np.array([[int(round(255 * v)) for v in matplotlib.colormaps["viridis"](k / (LEVELS - 1))[:3]]
                    for k in range(LEVELS)], np.uint8)


def lattice():
    """(SO, SO) bool: the dotted lattice of the true latent space inside a panel"""
    m = np.zeros((SO, SO), bool)
    ys, xs = np.arange(LAT_Y[9], LAT_Y[0] + 1), np.arange(LAT_X[0], LAT_X[9] + 1)
    for x in LAT_X:
        m[ys[(ys - ys[0]) % DOT == 0], x] = True
    for y in LAT_Y:
        m[y, xs[(xs - xs[0]) % DOT == 0]] = True
    return m


LATTICE = lattice()


def faded(fade):
    """the number of viridis levels below `fade` (level k stands for k / 63 of VMAX) and their faded colours"""
    k = int(np.ceil(fade / VMAX * (LEVELS - 1)))
    return k, np.round(TINT * VIRIDIS[:k] + (1 - TINT) * 255).astype(np.uint8)


def text_layers():
    """the static frame for every step (text on white, snapped to the input's greys), the clock's bar span (x0, x1),
    the colour bar's left edge"""
    matplotlib.rcdefaults()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.antialiased": True})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor="white")
    pt = lambda px: px * .72                                                    # font size: px at 100 dpi -> pt

    def put(x, y, s, px, **kw):
        return fig.text(x / W, 1 - y / H, s, fontsize=pt(px), **kw)

    if KICKER:
        put(M, Y_KICKER, KICKER, SIZE["kicker"], color=MID[1], va="top")
    title = put(M, Y_TITLE, TITLE, SIZE["title"], weight=TITLE_WEIGHT, color=INK[1], va="top") if TITLE else None
    clock = put(M, Y_CLOCK, CLOCK.format(T), SIZE["clock"], color=INK[1], va="center_baseline")
    heads = []
    for c, (name, desc) in enumerate(AGENTS):
        cx = PX[c] + BOX / 2
        heads.append(put(cx, Y_NAME, name, SIZE["name"], weight="bold", color=INK[1], ha="center", va="top"))
        heads.append(put(cx, Y_DESC, desc, SIZE["desc"], color=MID[1], ha="center", va="top"))
        put(cx, Y_XLAB, XLAB, SIZE["label"], color=INK[1], ha="center", va="top")
    put(X0 - 22, PY + BOX / 2, YLAB, SIZE["label"], color=INK[1], ha="center", va="center", rotation=90)
    lab = None if LEGEND else put(0, CB_Y + CB_H / 2, CBAR, SIZE["cbar"], color=INK[1], va="center")
    fig.canvas.draw()
    assert title is None or title.get_window_extent().x1 <= W - M, "the title does not fit on one line"
    for h in heads:
        assert h.get_window_extent().width <= BOX, f"{h.get_text()!r} is wider than its panel"
    if LEGEND:
        cb_x = LEGEND(put, fig)
    else:
        lw = lab.get_window_extent().width                                       # the label, then the bar: one row
        x = (X0 + X1) / 2 - (lw + CB_GAP + CB_W + 12) / 2                       # centred under the panels
        lab.set_x(x / W)
        cb_x = int(round(x + lw + CB_GAP))
        for p, tl in zip(CB_TICKS, CB_LABELS or [f"{p:.0%}" for p in CB_TICKS]):
            put(cb_x + p / VMAX * CB_W + .5, CB_Y + CB_H + 6, tl, SIZE["cbtick"], color=SOFT[1], ha="center",
                va="top")
    fig.canvas.draw()
    bb = clock.get_window_extent()
    bar = (int(np.ceil(bb.x1)) + 18, X1)
    out = {}
    for n in range(1, T + 1):
        clock.set_text(CLOCK.format(n))
        fig.canvas.draw()
        a = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        assert (a == a[..., :1]).all(), "the text layer should be grey"
        out[n] = np.repeat(SNAP[a[..., 0]][..., None], 3, -1)                   # snap to the input's greys
    plt.close(fig)
    return out, bar, cb_x


def furnish(a, bar, cb_x, fade):
    """draw what does not move onto a static frame: panel frames, the colour bar (its faded range faded), the clock's
    track"""
    for x in PX:
        a[PY, x:x + BOX] = a[PY + BOX - 1, x:x + BOX] = LINE[0]
        a[PY:PY + BOX, x] = a[PY:PY + BOX, x + BOX - 1] = LINE[0]
    if not LEGEND:
        lev = np.round((np.arange(CB_W) + .5) / CB_W * (LEVELS - 1)).astype(int)    # the bar: value f * VMAX at x
        col = VIRIDIS[lev]
        k, tint = faded(fade)
        col[lev < k] = tint[lev[lev < k]]
        a[CB_Y:CB_Y + CB_H, cb_x:cb_x + CB_W] = col[None]
        tri = triangle(CB_H, 12)                                                 # values above VMAX: the top colour
        sub = a[CB_Y:CB_Y + CB_H, cb_x + CB_W:cb_x + CB_W + tri.shape[1]].astype(float)
        a[CB_Y:CB_Y + CB_H, cb_x + CB_W:cb_x + CB_W + tri.shape[1]] = np.round(
            sub * (1 - tri[..., None]) + VIRIDIS[-1] * tri[..., None]).astype(np.uint8)
        for p in CB_TICKS:
            a[CB_Y + CB_H:CB_Y + CB_H + 4, cb_x + int(round(p / VMAX * CB_W))] = LINE[0]
    yb = Y_CLOCK - BAR_H // 2
    a[yb:yb + BAR_H, bar[0]:bar[1]] = TRACK[0]
    return a


def triangle(h, w, ss=8):
    """coverage (h, w) of a triangle pointing right, base the full height at x = 0, apex at x = w (anti-aliased by
    supersampling, quantized to 8 levels so that it adds few colours)"""
    y, x = np.mgrid[:h * ss, :w * ss]
    y, x = (y + .5) / ss, (x + .5) / ss
    m = (x <= w * (1 - np.abs(y - h / 2) / (h / 2))).reshape(h, ss, w, ss).mean((1, 3))
    return np.round(m * 8) / 8


def frames(src):
    """the input's frames: the four panels' data (4, S, S, 3) and tau, every other frame"""
    im = Image.open(src)
    assert im.n_frames == N_IN and im.size == (1496, 1098), (im.n_frames, im.size)
    for i, fr in enumerate(ImageSequence.Iterator(im)):
        if i % 2:
            continue
        a = np.asarray(fr.convert("RGB"))
        yield i, 29 * i / (N_IN - 1), np.stack([a[IN_Y + 2:IN_Y + 2 + S, x + 2:x + 2 + S] for x in IN_X])


def compose(static, bar, tau, panels, fade):
    """one output frame (H, W, 3): the panels' data (edges below `fade` faded) over the dotted lattice, the clock"""
    a = static[int(np.floor(tau + .5)) + 1].copy()
    k, tint = faded(fade)
    keys = pack(VIRIDIS[:k])
    for x, p in zip(PX, panels):
        p, key = p.copy(), pack(p)
        for j in range(k):
            p[key == keys[j]] = tint[j]
        p = np.asarray(Image.fromarray(p).resize((SO, SO), Image.NEAREST)).copy()
        p[LATTICE & (p == 255).all(-1)] = GRID[0]                               # behind the data: white pixels only
        a[PY + 1:PY + 1 + SO, x + 1:x + 1 + SO] = p
    yb = Y_CLOCK - BAR_H // 2
    a[yb:yb + BAR_H, bar[0]:bar[0] + int(round((tau + 1) / T * (bar[1] - bar[0])))] = FILL[0]
    return a


def pack(a):
    a = np.asarray(a, np.uint32)
    return (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2]


def main(src=SRC, dst=DST, fade=FADE):
    layers, bar, cb_x = text_layers()
    static = {n: furnish(a.copy(), bar, cb_x, fade) for n, a in layers.items()}
    return save_gif([compose(static, bar, tau, p, fade) for _, tau, p in frames(src)], dst)


FRAME_MS, FIRST_MS, LAST_MS = 50, 50, 50         # a frame, the first's hold, the last's (18 Dec 2026, John: "make the
                                                  # gifs a bit faster so they loop quicker", then "they take too long to
                                                  # loop", then "faster and without pausing at T = 30 (this should be
                                                  # true of all of them)": with fig1c_movie_post_scan.FRAME_EVERY = 4,
                                                  # 91 frames, 4.6 s a loop, no holds; was 7.2 s with a 1.5 s hold at
                                                  # the end, and 18.0 s before that)


def durations(n):
    """FRAME_MS a frame (every other input frame), the first held FIRST_MS and the last LAST_MS"""
    dur = [FRAME_MS] * n
    dur[0], dur[-1] = FIRST_MS, LAST_MS
    return dur


def save_gif(out, dst):
    """frames (H, W, 3) of at most 254 colours -> one palette, every frame after the first only its changed pixels
    (the rest transparent over the previous frame); checked by decoding"""
    lut = np.unique(np.concatenate([np.unique(pack(a)) for a in out]))
    TR = 255                                                                     # transparent: unchanged pixels
    assert len(lut) < TR, f"{len(lut)} colours"
    pal = np.stack([(lut >> 16) & 255, (lut >> 8) & 255, lut & 255], -1).astype(np.uint8).ravel().tolist()
    pal += [0] * (768 - len(pal))
    ims, prev = [], None
    for a in out:
        idx = np.searchsorted(lut, pack(a)).astype(np.uint8)
        d = idx if prev is None else np.where(idx != prev, idx, TR).astype(np.uint8)
        prev = idx
        p = Image.fromarray(d, "P")
        p.putpalette(pal)
        p.info["transparency"] = TR
        ims.append(p)
    dur = durations(len(ims))
    ims[0].save(dst, save_all=True, append_images=ims[1:], duration=dur, loop=0, optimize=False, disposal=1,
                transparency=TR)
    print(f"saved {dst}: {out[0].shape[1]} x {out[0].shape[0]}, {len(ims)} frames, {len(lut)} colours, "
          f"{os.path.getsize(dst) / 1e6:.1f} MB, "
          f"{sum(dur) / 1000:.1f} s a loop")
    check(dst, out, dur)
    return dst


def check(dst, want, dur):
    """the written GIF decodes to the composed frames, pixel for pixel, with the intended timing"""
    im = Image.open(dst)
    assert im.n_frames == len(want), (im.n_frames, len(want))
    for k, fr in enumerate(ImageSequence.Iterator(im)):
        assert (np.asarray(fr.convert("RGB")) == want[k]).all(), f"frame {k} differs"
        assert fr.info.get("duration") == dur[k], (k, fr.info.get("duration"))
    print(f"check: all {len(want)} frames decode exactly, timing as set")


if __name__ == "__main__":
    main(*sys.argv[1:3], *[float(v) for v in sys.argv[3:4]])

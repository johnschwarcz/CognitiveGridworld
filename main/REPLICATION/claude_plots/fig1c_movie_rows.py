"""Two announcement GIFs of the same layout (fig1c_movie_announce.py, a pooled STYLE) as one, in two rows: the
header, the first's titles and panels, the second's panels with the axis label under them, one legend line with two
small grid icons, and the clock (18 Dec 2026; John: "stack them as 2 seperate rows", "get rid of the middle row of
x-labels", "Point estimate under high *colorful grid* and low *gray grid* Factorization Regret"). The frames' timing is
fig1c_movie_post.durations'; one palette for the result, median cut.

    python main/REPLICATION/claude_plots/fig1c_movie_rows.py top.gif bottom.gif out.gif [distance]
e.g. iclr_announcement_two_rows_anti_plain_low.gif: the clean split along the anti-diagonal (fig1c_movie_announce.py
runs_pooled_weighted WEIGHT_LOW_POW=60 FR_WINDOW=3 LATTICE=False POOL_NODE=0.0 POOL_LW=1.6 SPLIT_FACES=0.2
LOW_PLAIN=True "fp.XLAB='Latent Variable A'" "fp.YLAB='Latent Variable B'"), "SPLIT=('anti', 1)" on top and
"SPLIT=('anti', -1)" below. With "distance" (particles coloured by distance from the correct location, top row the
high-regret runs, bottom row the low: runs_pooled_dots GRAY_LOW=True DOT_COLOR="distance" DOT_SHOW="high" / "low") the
legend says which row is which and shows the distance ramp (fig1c_movie_post_scan.dist_key, its defaults).
"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib                                                                # noqa: E402
from PIL import Image, ImageSequence, ImageDraw, ImageFont                       # noqa: E402
import fig1c_movie_post as fp                                                    # noqa: E402
import fig1c_movie_post_scan as ps                                               # noqa: E402

LEGEND = ("Point estimates under high", "and low", "factorization regret")      # text, icon, text, icon, text
LEGEND_DIST = ("Point estimates under high (top row) and low (bottom row) factorization regret",
               "Color: distance from the correct location   0", "{m:g}+ steps")   # line 1; line 2 around the ramp
BG, INK, CX = (255, 254, 250), (30, 30, 30), 654                                 # page colour, text, panels' centre
FIG_H = fp.H + 26                                                                # a pooled GIF's figure part (px)
ICON, CELLS = 34, 3                                                              # a grid icon's size (px), squares


def icon(colourful):
    """a small lattice, CELLS x CELLS squares: in the position colours with light faces, or plain grey"""
    n = CELLS + 1
    im = Image.new("RGB", (ICON, ICON), BG)
    d = ImageDraw.Draw(im)
    p = lambda i, j: (2 + i * (ICON - 4) / CELLS, ICON - 3 - j * (ICON - 4) / CELLS)   # node (i, j) -> pixels
    col = lambda i, j: tuple(int(round(255 * c)) for c in ps.position_rgb(np.array([i, j]) * 9. / CELLS))
    if colourful:                                                                # faces, 20% over the page
        for i in range(CELLS):
            for j in range(CELLS):
                c = np.array(col(i + .5, j + .5))
                d.polygon([p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)],
                          fill=tuple(int(v) for v in np.round(.2 * c + .8 * np.array(BG))))
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < n and j + dj < n:
                    c = col(i + di / 2, j + dj / 2) if colourful else (128, 128, 128)
                    d.line([p(i, j), p(i + di, j + dj)], fill=c, width=2 if colourful else 1)
    return im


def legend_strip(width, height=52):
    """the legend line: text and the two icons, centred on the panels"""
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 18)
    parts = [LEGEND[0], icon(True), LEGEND[1], icon(False), LEGEND[2]]
    gap = 9
    w = sum(d.textlength(p, font=font) if isinstance(p, str) else ICON for p in parts) + gap * (len(parts) - 1)
    x, y = CX - w / 2, height / 2
    for p in parts:
        if isinstance(p, str):
            d.text((x, y), p, fill=INK, font=font, anchor="lm")
            x += d.textlength(p, font=font) + gap
        else:
            im.paste(p, (int(round(x)), int(round(y - ICON / 2))))
            x += ICON + gap
    return np.asarray(im)


def legend_strip_distance(width, height=84):
    """the distance version's legend: which row is which, then the colour ramp with its ends, centred on the panels"""
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 18)
    d.text((CX, 22), LEGEND_DIST[0], fill=INK, font=font, anchor="mm")
    ramp = Image.fromarray(ps.dist_key())
    t0, t1 = LEGEND_DIST[1], LEGEND_DIST[2].format(m=ps.DIST_MAX)
    gap = 8
    w = d.textlength(t0, font=font) + gap + ramp.width + gap + d.textlength(t1, font=font)
    x, y = CX - w / 2, 60
    d.text((x, y), t0, fill=INK, font=font, anchor="lm")
    x += d.textlength(t0, font=font) + gap
    im.paste(ramp, (int(round(x)), int(round(y - ramp.height / 2))))
    d.text((x + ramp.width + gap, y), t1, fill=INK, font=font, anchor="lm")
    return np.asarray(im)


def main(a, b, dst, how=""):
    top = Image.open(a).height - FIG_H                                           # the screenshots' height
    row1 = (top, top + fp.PY + fp.BOX + 4)                                       # titles, panels
    row2 = (top + fp.PY - 8, top + 418)                                          # panels, axis label
    clock = (top + 512, top + FIG_H)                                             # the clock and its bar
    frames = []
    strip = None
    for fa, fb in zip(ImageSequence.Iterator(Image.open(a)), ImageSequence.Iterator(Image.open(b))):
        A, B = np.asarray(fa.convert("RGB")), np.asarray(fb.convert("RGB"))
        if strip is None:
            strip = legend_strip_distance(A.shape[1]) if how == "distance" else legend_strip(A.shape[1])
        frames.append(Image.fromarray(np.concatenate([A[:row1[1]], B[row2[0]:row2[1]], strip, A[clock[0]:clock[1]]])))
    rng = np.random.default_rng(0)
    sample = np.concatenate([np.asarray(f).reshape(-1, 3)[rng.integers(0, f.width * f.height, 6000)] for f in frames])
    pal = Image.fromarray(sample[None]).quantize(250, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    return fp.save_gif([np.asarray(f.quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB")) for f in frames],
                       dst)


if __name__ == "__main__":
    main(*sys.argv[1:5])

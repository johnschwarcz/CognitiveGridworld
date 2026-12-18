"""Two announcement GIFs of the same layout (fig1c_movie_announce.py, a pooled STYLE) as one, in two rows: the
header, the first's titles and panels, the second's panels with the axis label under them, and the clock's row with
the legend in it, two small grid icons, the progress bar shortened to make room (18 Dec 2026; John: "stack them as 2
seperate rows", "get rid of the middle row of x-labels", "Point estimate under high *colorful grid* and low *gray
grid* Factorization Regret", 'make the note "representation under high..." and fit it in the same row as the inference
step row'). The frames' timing is fig1c_movie_post.durations'; one palette for the result, median cut.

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

LEGEND = ("Representation under high", "and low", "factorization regret")      # text, icon, text, icon, text
LEGEND_DIST = "Representation under high (top row) and low (bottom row) factorization regret"   # its own line; the
                                                                                 # ramp and its words (ps) in the
                                                                                 # clock's row
LEG_GAP = 28                                                                     # bar's end to the legend (px)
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
    for i in range(CELLS):                                                       # faces, 20% over the page
        for j in range(CELLS):
            c = np.array(col(i + .5, j + .5) if colourful else (128, 128, 128))
            d.polygon([p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1)],
                      fill=tuple(int(v) for v in np.round(.2 * c + .8 * np.array(BG))))
    for i in range(n):
        for j in range(n):
            for di, dj in ((1, 0), (0, 1)):
                if i + di < n and j + dj < n:
                    c = col(i + di / 2, j + dj / 2) if colourful else (128, 128, 128)
                    d.line([p(i, j), p(i + di, j + dj)], fill=c, width=2 if colourful else 1)
    return im


def legend_image(parts, height, y):
    """a legend's words and images side by side on the page colour, (height, w, 3), their middles at row y"""
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 18)
    d = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    gap = 9
    w = sum(d.textlength(p, font=font) if isinstance(p, str) else p.width for p in parts) + gap * (len(parts) - 1)
    im = Image.new("RGB", (int(np.ceil(w)) + 1, height), BG)
    d = ImageDraw.Draw(im)
    x = 0
    for p in parts:
        if isinstance(p, str):
            d.text((x, y), p, fill=INK, font=font, anchor="lm")
            x += d.textlength(p, font=font) + gap
        else:
            im.paste(p, (int(round(x)), int(round(y - p.height / 2))))
            x += p.width + gap
    return np.asarray(im)


def with_legend(C, legend, bar0, bg):
    """the clock's row C (h, W, 3) with the legend right-aligned at the panels' right edge and the progress bar, from
    bar0, squeezed to end LEG_GAP before it"""
    out = C.copy()
    x_l = fp.X1 - legend.shape[1]
    wb = x_l - LEG_GAP - bar0
    src = bar0 + ((np.arange(wb) + .5) * (fp.X1 - bar0) / wb).astype(int)
    out[:, bar0:bar0 + wb] = C[:, src]
    out[:, bar0 + wb:] = bg
    out[:, x_l:fp.X1] = legend
    return out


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


def legend_strip_distance(width, height=40):
    """the distance version's line saying which row is which, centred on the panels"""
    im = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 18)
    d.text((CX, height / 2), LEGEND_DIST, fill=INK, font=font, anchor="mm")
    return np.asarray(im)


def main(a, b, dst, how=""):
    top = Image.open(a).height - FIG_H                                           # the screenshots' height
    row1 = (top, top + fp.PY + fp.BOX + 4)                                       # titles, panels
    row2 = (top + fp.PY - 8, top + 418)                                          # panels, axis label
    clock = (top + 512, top + FIG_H)                                             # the clock and its bar
    frames = []
    legend = None
    for fa, fb in zip(ImageSequence.Iterator(Image.open(a)), ImageSequence.Iterator(Image.open(b))):
        A, B = np.asarray(fa.convert("RGB")), np.asarray(fb.convert("RGB"))
        C = A[clock[0]:clock[1]]
        if legend is None:                                                       # the bar's rows and start
            bg = C[0, 0].copy()
            on = (C != bg).any(-1)
            rows = np.nonzero(on[:, fp.X1 - 2])[0]
            y_bar = int(round(rows.mean()))
            x = fp.X1 - 2
            while on[y_bar, x - 1]:
                x -= 1
            bar0 = x
            if how == "distance":
                t0, t1 = ps.dist_words()
                parts = [t0, Image.fromarray(ps.dist_key()), t1]
            else:
                parts = [LEGEND[0], icon(True), LEGEND[1], icon(False), LEGEND[2]]
            legend = legend_image(parts, len(C), y_bar + .5)
        rows_ = [A[:row1[1]], B[row2[0]:row2[1]]]
        if how == "distance":
            rows_.append(legend_strip_distance(A.shape[1]))
        frames.append(Image.fromarray(np.concatenate(rows_ + [with_legend(C, legend, bar0, bg)])))
    rng = np.random.default_rng(0)
    sample = np.concatenate([np.asarray(f).reshape(-1, 3)[rng.integers(0, f.width * f.height, 6000)] for f in frames])
    keep = ps.dist_levels() if how == "distance" else np.zeros((0, 3), np.int32)  # the ramp's colours, exactly
    med = Image.fromarray(sample[None]).quantize(250 - len(keep), method=Image.Quantize.MEDIANCUT,
                                                dither=Image.Dither.NONE)
    P = np.concatenate([np.asarray(med.getpalette()[:3 * (250 - len(keep))]).reshape(-1, 3), keep]).astype(np.uint8)
    pal = Image.new("P", (1, 1))
    pal.putpalette(P.ravel().tolist() + [0] * (768 - P.size))
    return fp.save_gif([np.asarray(f.quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB")) for f in frames],
                       dst)


if __name__ == "__main__":
    main(*sys.argv[1:5])

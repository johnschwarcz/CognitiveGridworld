"""Two announcement GIFs of the same layout (fig1c_movie_announce.py, a pooled STYLE) as one, in two rows: the
header and the first's titles and panels, the second's panels below, then the legend (its second line rewritten) and
the clock (18 Dec 2026; John: "stack them as 2 seperate rows"). One palette for the result, median cut.

    python main/REPLICATION/claude_plots/fig1c_movie_rows.py top.gif bottom.gif out.gif "legend line"
e.g. iclr_announcement_two_rows_anti_plain_low.gif: the clean split along the anti-diagonal with LOW_PLAIN=True and
SPLIT_FACES=0.2, "SPLIT=('anti', 1)" on top and "SPLIT=('anti', -1)" below, legend "Gray: estimates weighted toward
low regret. Color: toward high regret, upper right (top row), lower left (bottom row)".
"""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib
from PIL import Image, ImageSequence, ImageDraw, ImageFont
import fig1c_movie_post as fp

a, b, dst, legend = sys.argv[1:5]
TOP = Image.open(a).height - 574                                                 # the screenshots' height
ROW1 = (TOP, TOP + 418)                                                          # titles, panels, axis labels
ROW2 = (TOP + 86, TOP + 418)                                                     # panels and axis labels
LINE2 = TOP + 438 + 8 + 36                                                       # the legend's second line (centre)
BG, CX = (255, 254, 250), 654
font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 18)
frames = []
for fa, fb in zip(ImageSequence.Iterator(Image.open(a)), ImageSequence.Iterator(Image.open(b))):
    A, B = np.asarray(fa.convert("RGB")), np.asarray(fb.convert("RGB"))
    rest = A[ROW1[1]:].copy()
    y = LINE2 - ROW1[1]
    rest[y - 14:y + 14] = BG
    im = Image.fromarray(rest)
    d = ImageDraw.Draw(im)
    d.text((CX - d.textlength(legend, font=font) / 2, y), legend, fill=(30, 30, 30), font=font, anchor="lm")
    frames.append(Image.fromarray(np.concatenate([A[:ROW1[1]], B[ROW2[0]:ROW2[1]], np.asarray(im)])))
rng = np.random.default_rng(0)
sample = np.concatenate([np.asarray(f).reshape(-1, 3)[rng.integers(0, f.width * f.height, 6000)] for f in frames])
pal = Image.fromarray(sample[None]).quantize(250, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
fp.save_gif([np.asarray(f.quantize(palette=pal, dither=Image.Dither.NONE).convert("RGB")) for f in frames], dst)

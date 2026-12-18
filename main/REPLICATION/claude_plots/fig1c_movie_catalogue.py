"""Final frames (inference step 30) of the announcement GIF's versions tried on 17-18 Dec 2026, and a few new ones,
all from every run collected, drawn by the renderer itself (fig1c_movie_post_scan.panels): one row of the four agents
per version, a sheet per family -> catalogue_<n>.png (and a half-size copy) in the working directory
(John, 18 Dec: "a set of figures of final frames of many of the versions we have tried in the past, with the full
data. That way we can easily pick out something that looks really good").

    python main/REPLICATION/claude_plots/fig1c_movie_catalogue.py [sheet numbers, e.g. 1,2,3; default all]
"""
import sys
import numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
from PIL import Image, ImageDraw, ImageFont
import fig1c_movie_post as fp
import fig1c_movie_post_scan as ps

which = [int(v) for v in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(range(1, 9))
KEYS = ("GRAY_LOW", "GRAY_AS", "COLOR_AS", "GRAY_ON_TOP", "WEIGHT_B", "POOL_Q", "ENV_Q", "GRAY_WIDE", "POOL_LW",
        "POOL_NODE", "GRAY_NODE", "FACE_ALPHA", "GRAY_FACE_ALPHA", "GRAY_INK", "ENV_ALPHA", "ENV_FACE_ALPHA", "ENV_LW",
        "LOW_COLORED", "LOW_RING", "HIGH_RING", "RING_LW", "FR_WINDOW", "WEIGHT_LOW_POW", "GRAY_DASH", "LATTICE",
        "HIGH_LINK", "LOW_LINK", "LINK_INK", "LINK_LW", "DOT_RUN_ALPHA", "DOT_RUN_PX", "FR_BINARY", "N_ENVS", "LOW_STAT", "HIGH_STAT")
default = {k: getattr(ps, k) for k in KEYS}
ps.N_ENVS = 40
ps.POOL = ps.pool_runs()
last = ps.taus()[-1:]
ps.taus = lambda: last
dummy = {a: {"Xc": np.zeros((40, 100, ps.T, 2), np.float32)} for a in ps.AGENTS}
cells = None


def frame(style, kw):
    global cells
    for k, v in {**default, **kw}.items():
        setattr(ps, k, v)
    ps.STYLE = style
    if style.startswith("runs_pooled"):
        ps.N_ENVS = 40
        return ps.panels(dummy, 1., None)[0]
    if cells is None:                                                            # each environment's own grid
        ps.N_ENVS = 20
        data = ps.load()
        Xc, fr = ps.more_cells({a: d["Xc"] for a, d in data.items()}, ps.fr_cells())
        for a in ps.AGENTS:
            data[a]["Xc"] = Xc[a]
        vmax = float(f"{max(np.percentile(d['cum'][..., -1], 98) for d in data.values()):.2g}")
        cells = (data, vmax, fr)
    return ps.panels(cells[0], cells[1], cells[2])[0]


W, P, E, D = "runs_pooled_weighted", "runs_pooled", "runs_pooled_env", "runs_pooled_dots"
STEADY = dict(WEIGHT_LOW_POW=60, FR_WINDOW=3)
G = dict(GRAY_LOW=True)
GS = dict(G, **STEADY)
THIN = dict(GS, LATTICE=False, GRAY_DASH="dashed", GRAY_WIDE=.55, GRAY_INK=(.35, .35, .35))
BLACK = dict(THIN, GRAY_INK=(0., 0., 0.))
DOT, DARK = (0, (1, 2)), (.45, .45, .45)
VX = dict(GS, GRAY_AS="nodes", COLOR_AS="nodes", LOW_COLORED=True, LATTICE=False, LINK_INK=DARK)
LOWRING = dict(VX, LOW_RING=True, GRAY_NODE=10., POOL_NODE=5.)
HIGHRING = dict(VX, HIGH_RING=True, GRAY_NODE=5., POOL_NODE=10.)
sheets = {
    1: ("Split at the diagonal: low regret below, high regret above", [
        ("single grid, 5% at each end", P, dict(POOL_Q=.05)),
        ("single grid, 10%", P, dict(POOL_Q=.10)),
        ("single grid, 1%", P, dict(POOL_Q=.01)),
        ("FR-weighted grid (every run; low exp(-z), high exp(z))", W, {}),
        ("FR-weighted grid, steadier weighting", W, STEADY),
        ("one grid per environment, 20%", E, dict(ENV_Q=.20)),
        ("one grid per environment, 10%", E, dict(ENV_Q=.10)),
        ("FR-weighted, one grid per environment", "runs_pooled_weighted_env", {}),
        ("particles, 5%, faint", D, dict(DOT_RUN_ALPHA=.06)),
        ("particles, 1%, opaque 2 px", D, dict(POOL_Q=.01, DOT_RUN_ALPHA=1., DOT_RUN_PX=2.))]),
    2: ("No split: low regret gray, high regret in colour", [
        ("single grid, 5%", P, dict(G, POOL_Q=.05)),
        ("single grid, 10%", P, dict(G, POOL_Q=.10)),
        ("FR-weighted (low exp(-z))", W, G),
        ("FR-weighted, steadier: colour over gray", W, GS),
        ("FR-weighted, steadier: gray over colour", W, dict(GS, GRAY_ON_TOP=True)),
        ("FR-weighted, steadier: colour faces .15", W, dict(GS, COLOR_AS="edges+faces", FACE_ALPHA=.15)),
        ("FR-weighted, steadier: colour faces .25", W, dict(GS, COLOR_AS="edges+faces", FACE_ALPHA=.25)),
        ("FR-weighted, steadier: gray over colour faces only", W, dict(GS, GRAY_ON_TOP=True, COLOR_AS="faces")),
        ("one grid per environment, 20%, gray on top", E, dict(G, ENV_Q=.20, GRAY_ON_TOP=True)),
        ("FR-weighted, one grid per environment, gray on top", "runs_pooled_weighted_env", dict(G, GRAY_ON_TOP=True))]),
    3: ("No split, no lattice: low regret as thin dashed lines", [
        ("gray dashes under colour edges", W, THIN),
        ("gray dashes over colour edges", W, dict(THIN, GRAY_ON_TOP=True)),
        ("gray dots under colour edges and faces (.15)", W,
         dict(THIN, GRAY_DASH="dotted", GRAY_WIDE=.75, GRAY_INK=(.3, .3, .3), COLOR_AS="edges+faces", FACE_ALPHA=.15)),
        ("gray dashes over colour edges and faces (.2)", W, dict(THIN, GRAY_ON_TOP=True, COLOR_AS="edges+faces",
                                                                FACE_ALPHA=.2)),
        ("black dashes over colour edges and faces (.2)", W, dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="edges+faces",
                                                                 FACE_ALPHA=.2)),
        ("black dashes over colour faces only (.25)", W, dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="faces", FACE_ALPHA=.25)),
        ("single grid 5%: black dashes over colour edges", P, dict(BLACK, POOL_Q=.05, GRAY_ON_TOP=True)),
        ("single grid 10%: black dashes over colour edges and faces (.2)", P,
         dict(BLACK, POOL_Q=.10, GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.2))]),
    4: ("Vertices, no lattice", [
        ("high = ring, low = dot; high joined", W, dict(HIGHRING, HIGH_LINK=DOT)),
        ("high = ring, low = dot; low joined", W, dict(HIGHRING, LOW_LINK=DOT)),
        ("low = ring, high = dot; high joined", W, dict(LOWRING, HIGH_LINK=DOT)),
        ("low = ring, high = dot; low joined", W, dict(LOWRING, LOW_LINK=DOT)),
        ("low = black dot, high = coloured dot", W, dict(GS, GRAY_AS="nodes", COLOR_AS="nodes", GRAY_INK=(0., 0., 0.),
                                                         GRAY_NODE=6., POOL_NODE=6., LATTICE=False)),
        ("single grid 5%: low = ring, high = dot; low joined", P,
         dict(LOWRING, POOL_Q=.05, LOW_LINK=DOT))]),
    5: ("Each environment's own grid (20 environments, 250 runs per cell)", [
        ("original: colour = share of estimates that jumped corners", "jumps", {}),
        ("colour = where each estimate belongs", "position", {}),
        ("A: colour = factorization regret relative to each step's median", "fr", {}),
        ("C: opacity = factorization regret percentile at each step", "position_fr", dict(FR_BINARY=False))]),
    6: ("New: aiming for clean", [
        ("watercolour: colour faces only (.3) under a thin black wireframe of low regret", W,
         dict(GS, LATTICE=False, GRAY_ON_TOP=True, COLOR_AS="faces", FACE_ALPHA=.3, GRAY_WIDE=.45, GRAY_INK=(0., 0., 0.))),
        ("no nodes: thin colour edges and faces (.2), black dashes on top", W,
         dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.2, POOL_NODE=0., POOL_LW=1.6)),
        ("paper and crumple: low regret as a gray sheet (.15), colour edges over it", W,
         dict(GS, LATTICE=False, GRAY_AS="faces", GRAY_FACE_ALPHA=.15)),
        ("paper sheet with black dashes, colour edges, no nodes", W,
         dict(BLACK, GRAY_AS="edges+faces", GRAY_FACE_ALPHA=.12, POOL_NODE=0.)),
        ("thin gray wire under thin colour edges and faces (.25), no nodes", W,
         dict(GS, LATTICE=False, GRAY_WIDE=.45, GRAY_INK=(.55, .55, .55), COLOR_AS="edges+faces", FACE_ALPHA=.25,
              POOL_NODE=0., POOL_LW=1.6)),
        ("more crumple: high weights exp(1.5z), colour faces (.25), black dashes on top", W,
         dict(BLACK, WEIGHT_B=(1., 1.5), GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.25)),
        ("split at the diagonal, no lattice, steadier, thin lines and no nodes", W,
         dict(STEADY, LATTICE=False, POOL_NODE=0., POOL_LW=1.6)),
        ("split at the diagonal, no lattice, single grid 5%, no nodes", P,
         dict(POOL_Q=.05, LATTICE=False, POOL_NODE=0., POOL_LW=1.6))]),
    8: ("Split at the diagonal, the midline's locations now in both halves", [
        ("single grid, 5% at each end", P, dict(POOL_Q=.05)),
        ("FR-weighted grid (low exp(-z), high exp(z))", W, {}),
        ("FR-weighted grid, steadier weighting", W, STEADY),
        ("6.7 clean: steadier, no lattice, thin lines, no nodes", W, dict(STEADY, LATTICE=False, POOL_NODE=0., POOL_LW=1.6)),
        ("6.8 clean: single grid 5%, no lattice, no nodes", P, dict(POOL_Q=.05, LATTICE=False, POOL_NODE=0., POOL_LW=1.6)),
        ("FR-weighted, one grid per environment", "runs_pooled_weighted_env", {}),
        ("particles, 5%, faint", D, dict(DOT_RUN_ALPHA=.06))]),
    7: ("The low-regret grid as a weighted median instead of a weighted mean", [
        ("2.4 colour over gray: low = mean (as before)", W, GS),
        ("2.4 colour over gray: low = median", W, dict(GS, LOW_STAT="median")),
        ("3.5 black dashes over colour edges and faces: low = mean", W,
         dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.2)),
        ("3.5 black dashes over colour edges and faces: low = median", W,
         dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.2, LOW_STAT="median")),
        ("3.5, both grids medians", W,
         dict(BLACK, GRAY_ON_TOP=True, COLOR_AS="edges+faces", FACE_ALPHA=.2, LOW_STAT="median", HIGH_STAT="median")),
        ("6.1 watercolour: low = median", W,
         dict(GS, LATTICE=False, GRAY_ON_TOP=True, COLOR_AS="faces", FACE_ALPHA=.3, GRAY_WIDE=.45, GRAY_INK=(0., 0., 0.),
              LOW_STAT="median")),
        ("6.7 split, clean: low = median", W, dict(STEADY, LATTICE=False, POOL_NODE=0., POOL_LW=1.6, LOW_STAT="median")),
        ("6.7 split, clean: both medians", W,
         dict(STEADY, LATTICE=False, POOL_NODE=0., POOL_LW=1.6, LOW_STAT="median", HIGH_STAT="median"))])}

SO, GAP, HEAD = fp.SO, 10, 30
font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans-Bold.ttf", 19)
small = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 17)
Wd = 4 * SO + 3 * GAP
for n in which:
    title, rows = sheets[n]
    frames = [(f"{n}.{i + 1}  {lab}", frame(st, kw)) for i, (lab, st, kw) in enumerate(rows)]
    out = Image.new("RGB", (Wd, 44 + 26 + len(frames) * (SO + HEAD + 8)), "white")
    d = ImageDraw.Draw(out)
    d.text((4, 8), f"{n}. {title}" + (" (step 30)" if n == 5 else f" (step 30, {len(ps.POOL[1]) // 100:,} runs per location)"),
           fill=(20, 20, 20), font=font)
    for c, nm in enumerate(("Optimal Bayes", "Recurrent Neural Network", "Naive Bayes", "Echo State Network")):
        w = d.textlength(nm, font=small)
        d.text((c * (SO + GAP) + (SO - w) / 2, 44), nm, fill=(70, 70, 70), font=small)
    for i, (lab, f) in enumerate(frames):
        y = 44 + 26 + i * (SO + HEAD + 8)
        d.text((4, y + 4), lab, fill=(20, 20, 20), font=font)
        for c in range(4):
            out.paste(Image.fromarray(f[c]), (c * (SO + GAP), y + HEAD))
            d.rectangle([c * (SO + GAP), y + HEAD, c * (SO + GAP) + SO - 1, y + HEAD + SO - 1], outline=(200, 200, 200))
    out.save(f"catalogue_{n}.png")
    out.resize((out.width // 2, out.height // 2), Image.LANCZOS).save(f"catalogue_{n}_half.png")
    print("saved sheet", n, out.size, flush=True)

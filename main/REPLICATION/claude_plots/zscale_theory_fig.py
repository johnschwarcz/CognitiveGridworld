# Rebuilt 2026-12-17 from the transcripts of the Claude Code session that wrote it ("cluster training", 2026-11-15/16):
# every Write and Edit replayed in order. The original is commit 678bb8f on the local branch zscale-exp of the worktree
# ~/Desktop/cgw_zscale, never pushed and now unreachable. Below this header is the rebuilt file, byte for byte (29,057
# bytes, md5 144bba4ec9be8edd0e8301192d8fa5ce: the size the original had on disk). It draws the paper's Var(z) figure
# (page 46, figure_bin/zscale_theory.pdf: --pdf --final-only).
"""The Var(z) test against the partner law, in one figure (John 11-15: "Let's combine these into 1 figure ... Can you please
use filled circles for transfer, hollow circles for failure, and red for off the law"; then "let's make scaled and unscaled
2 rows and put the heatmap as a third column, also let's just keep |S| = 50 up"). Merges the three candidates of the 11-15
design round (phase diagram, collapse, outcome grid; scratchpad zscale_figs/). The first, 5-panel version (with the control
panel need = 2.63 d_E) is commit 2e386dd.

The law (the theory session, 11-14, zscale_law.py; nothing fitted): a held-out variable transfers when its training partners
M = |S| - |S| // 10 cover the need d_E sinh(x) / x, x = 8 pi^2 z0^2, z0^2 = Var z (1/30 with z scaled, 1/d_E unscaled). Rows:
[Sources, as the figure writes them (John 11-15): x = 2 Var(2 pi z), the summed variance of the phases 2 pi z01 and 2 pi z10
of the two sinusoids each likelihood cell multiplies (soft_roll is periodic in z with period 1; its first harmonic is
sin 2 pi z); M = |S| - |S_test|, the variables a held-out variable is trained with (|S_test| = |S| // 10, the environment's
test_states default); Var z = 1/d_E in the original task because k, q are unit vectors in d_E dimensions.]
z scaled (top) and unscaled (bottom); d_E 30 is the same world under both and is drawn black in both rows. Columns:
  (a, d) every run at (d_E, M) with the need curve: a straight line 2.63 d_E when z is scaled, a U when it is not (least at
         d_E ~ 41, 72 partners; 1,701 at d_E 10, beyond every tested |S|). The dashed grey line of the scaled need in the
         unscaled row (the Var z term held at 1/30; as a rule for every world it puts 19 of the 99 runs on the wrong side,
         the best constant c d_E 17, the law 5) was removed 11-15 23:20 ET (John). Seeds of a cell side by side.
  (b, e) every run's transfer n against lambda = M / need: transfer iff lambda >= 1.
  (c, f) every run as a tile (seeds as stripes) coloured by n, one row per d_E, the law's threshold as a black staircase
         (between the last tested |S| below and the first |S| that meets the need).
Markers: filled circle = transfer (n >= .2), hollow circle = no transfer (n < .2); colour = world (red for off the law
until 11-15 23:20 ET: John "let's remove the red"; the tallies still print). Only |S| >= 50 is drawn (MIN_S; the scaled d_E 10 runs at
|S| 20-40 are left out, among them the law's near-line miss at |S| 30, lambda 1.03, 2 seeds).
n = (novel_plugin - novel_zblind) / (novel_joint - novel_zblind) at each run's last test (episode 8,000, or stopped once
converged: zscale_progress.STOPPED); runs still training would be drawn faded. The dropped z-both arm is left out. Reads
the logs on every run and prints the tallies for the caption.
11-15 08:30 ET, |S| >= 50: 91 runs, all final; 88 on the law's side; off: unscaled d_E 60 |S| 100 (lambda 1.14), scaled
d_E 60 |S| 250 (1.43), unscaled d_E 20 |S| 1000 seed 0 (6.86; seeds 1-4 transfer).
11-15 20:58 ET, FINAL (--final-only, accuracy cut .3; cluster seeds 0-3 + local seeds 4-5 + two seed-6 runs): 157 runs in
63 cells, 147 on the law's side; off: unscaled d_E 60 |S| 100 all six seeds (acc .17-.23), one of six at d_E 30 |S| 100
(seed 5), scaled d_E 60 |S| 250 (seed 0), unscaled d_E 90 |S| 100 (seed 1, acc .303 below the law: n .19, a failure by
n), unscaled d_E 20 |S| 1000 (seed 0 of five). By n (cut .2): 148 of 157, none transfers below the law.

    python zscale_theory_fig.py [--pdf] [--min-s 50]          -> figure_bin/zscale_theory.png (+ .pdf)
"""
import os, re, sys, glob, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)
import zscale_progress as zp                                   # STOPPED, EPISODES

LOGS = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale")
OUT = os.path.join(ROOT, "main", "REPLICATION", "figure_bin", "zscale_theory.png")
CUT, MIN_S = .2, 50
ACC_CUT = .3            # --metric acc: transfer when the plug-in's accuracy >= .3 (failures <= .26, transfers >= .38)
BLUE, GREEN, INK, INK2, GREY, RED = "#2a78d6", "#1baf7a", "#0b0b0b", "#52514e", "#9a9893", "#d62728"
HAIR, SHADE, SURFACE = "#d9d8d3", "#eeede9", "#ffffff"
DIMS = (10, 20, 30, 60, 90)
TICK, KEY, LABEL, LETTER = 7.5, 7.5, 8.5, 9                    # print sizes (pt), the figure is drawn at 5.5 in
MS = 4.2                                                       # marker diameter (pt)
# the transfer score on the figure (John 11-15: "write the formula for n in the figure"); A = goal accuracy on novel
# environments of a Bayes observer using the Generator's learned likelihood (plug-in), a z-blind likelihood, or the true one
# (checked 11-15 against train_bayes_generator.py:299-367: all three are exact Bayes at T = 30 on the same 10,000 novel
# episodes; plug-in uses the Generator's learned table at its z_hat, z-blind one table for every environment = the true
# likelihood averaged over z of 20,000 training pairs, Joint the true table)
A_TEXT = (r"$A$ = goal accuracy at $T$ on novel environments of Bayes inference with the Generator's learned "
          r"likelihood (the plug-in)")
N_FORMULA = (r"transfer $n = (A_{\mathrm{plug}\text{-}\mathrm{in}} - A_{z\text{-}\mathrm{blind}})\,/\,"
             r"(A_{\mathrm{Joint}} - A_{z\text{-}\mathrm{blind}})$,   $A$ = goal accuracy at $T$ on novel environments")


def need(d, var):
    """training partners needed: d_E sinh(x) / x, x = 8 pi^2 z0^2"""
    x = 8 * np.pi ** 2 * var
    return d * np.sinh(x) / x


C0 = need(1, 1 / 30)                                           # 2.627: the scaled world's need per embedding dimension


def first_size(d, var):
    return next(S for S in range(2, 100_000) if S - S // 10 >= need(d, var))


def load(logs=LOGS, min_s=MIN_S):
    rows = []
    # 11-15 (John: "put our compute onto filling out more seeds onto the border of the law (with joint Bayes)"): seeds 4+
    # run on the local GPUs (joint_border_local.py) and log to runs/bayes_gen, stopping converged transfers themselves
    local = glob.glob(os.path.join(ROOT, "runs", "bayes_gen", "joint_S*_d*_s*_z*.jsonl")) if logs == LOGS else []
    for f in sorted(glob.glob(os.path.join(logs, "joint_S*_d*_s*_z*.jsonl")) + local):
        m = re.search(r"joint_S(\d+)_d(\d+)_s(\d+)_z(none|env)\.jsonl$", f)    # zboth (dropped) and zenv20 never match
        if not m or int(m[1]) < min_s:
            continue
        S, d, seed, arm = int(m[1]), int(m[2]), int(m[3]), m[4]
        last, stopped = None, False
        for line in open(f):
            try:
                r = json.loads(line)
                stopped = stopped or "stopped" in r
                last = (r["ep"], (r["novel_plugin"] - r["novel_zblind"]) / max(r["novel_joint"] - r["novel_zblind"], 1e-6),
                        r["novel_plugin"], r["novel_joint"])
            except (ValueError, KeyError):
                continue
        if last is None:
            continue
        var = 1 / 30 if arm == "env" or d == 30 else 1 / d
        M = S - S // 10
        rows.append(dict(arm=arm, d=d, S=S, seed=seed, ep=last[0], n=last[1], acc=last[2], joint=last[3], M=M, var=var,
                         lam=M / need(d, var),
                         lam0=M / (C0 * d), final=last[0] >= zp.EPISODES or (arm, d, S, seed) in zp.STOPPED or stopped))
    return prep(rows, "n")


def prep(rows, metric):
    """the plotted value y, the verdict tr (transferred) and off (against the law) for metric "n" (transfer score, cut .2)
    or "acc" (the plug-in's raw goal accuracy, cut ACC_CUT; 11-15: every cut between .26 and .38 gives n's verdicts)"""
    for r in rows:
        r["y"] = r["n"] if metric == "n" else r["acc"]
        r["tr"] = r["n"] >= CUT if metric == "n" else r["acc"] >= ACC_CUT
        r["off"] = r["tr"] != (r["lam"] >= 1)
    return rows


def in_world(r, arm):
    return r["arm"] == arm or r["d"] == 30


def dot(ax, x, y, r, col, ms=MS, z=4):
    """filled = transfer, hollow = no transfer, in the row's colour (d_E 30 too: John 11-15); faded if still training.
    John 11-15 23:20 ET: "let's remove the red" (runs off the law were red)"""
    ax.plot(x, y, "o", ms=ms + 1.5, mfc=SURFACE, mec=SURFACE, mew=0, zorder=z - .2, clip_on=False)      # white rim
    ax.plot(x, y, "o", ms=ms, mfc=col if r["tr"] else SURFACE, mec=col, mew=1.0, alpha=1 if r["final"] else .45,
            zorder=z, clip_on=False)


def phase(ax, rows, arm, col, lin=False):
    """(a): every run at (|S_Training|, d_E) with its seeds clustered, the law, and the predicted-transfer tint right of
    it (John 11-15: "flip the x and y axes of column 1"); lin: d_E on a linear axis (John 11-15: "how do you think a log
    log scaling, or a x-axes log scaling would look in column 1?")"""
    D0, D1, L0, L1 = (3, 97, 34, 1300) if lin else (8.4, 106, 34, 1300)    # 11-16: was 2,600 (empty past 900)
    ds = np.linspace(D0, D1, 400) if lin else np.exp(np.linspace(np.log(D0), np.log(D1), 400))
    P = need(ds, 1 / 30 if arm == "env" else 1 / ds)
    ax.set_xscale("log")
    ax.set_yscale("linear" if lin else "log")
    ax.set_xlim(L0, L1)
    ax.set_ylim(D0, D1)
    ax.fill_betweenx(ds, np.minimum(P, L1), L1, color=col, alpha=.10, lw=0, zorder=0)
    ax.plot(P, ds, color=col, lw=1.6, zorder=2)
    # John 11-15: the key goes into the panels: the law is named just above where it leaves the panel's top edge (23:20 ET:
    # "let's remove ... 'law if....'": no dashed scaled line in the unscaled row)
    top, above = need(D1, 1 / 30 if arm == "env" else 1 / D1), ax.get_xaxis_transform()
    ax.text(top, 1.015, "law", transform=above, ha="center", va="bottom", fontsize=KEY, color=col, clip_on=False)
    cells = {}
    for r in rows:
        if in_world(r, arm):
            cells.setdefault((r["d"], r["M"]), []).append(r)
    # John 11-15: seeds as a tight cluster around the cell, not spread in d_E (read as different embedding dimensions)
    pt = ax.figure.dpi / 72
    for (d, M), rs in cells.items():
        rs.sort(key=lambda r: r["seed"])
        k = len(rs)
        cx, cy = ax.transData.transform((M, d))
        # 11-16 (ten seeds per border cell, the ring overlaps): the cell's minority outcome spread round the ring and drawn
        # last, so that no minority seed is hidden under the majority. John 11-16: "make sure there is no hole in the
        # center of a cluster that could look like a failure": from five seeds on, a seed of the majority sits at the
        # centre and the others ring it; three or four seeds ring the centre closely enough to cover it
        tr, fl = [r for r in rs if r["tr"]], [r for r in rs if not r["tr"]]
        maj, mino = (tr, fl) if len(tr) >= len(fl) else (fl, tr)
        mid, maj = (maj[:1], maj[1:]) if k >= 5 else ([], maj)
        n = k - len(mid)
        rad = 0 if k == 1 else (.62 if k == 2 else .45 if k <= 4 else .85) * MS * pt
        slots = [round(j * n / len(mino)) for j in range(len(mino))]
        free = [i for i in range(n) if i not in slots]
        for r in mid:
            dot(ax, *ax.transData.inverted().transform((cx, cy)), r, col)
        for i, r in list(zip(free, maj)) + list(zip(slots, mino)):
            a = np.pi / 2 + 2 * np.pi * i / n
            x, y = ax.transData.inverted().transform((cx + rad * np.cos(a), cy + rad * np.sin(a)))
            dot(ax, x, y, r, col)
    ax.set_yticks(DIMS, [str(d) for d in DIMS])
    ax.set_xticks([50, 100, 200, 500, 1000], ["50", "100", "200", "500", "1000"])
    ax.minorticks_off()


def marker_key(rows):
    """column 1's markers: handles and labels (John 11-15: "we do need some indicator of the markers in column 1 back";
    then "put the legend above the panel ... 'Transfer, Predicted failure, Unpredicted Failure'"; 11-15 23:15 ET: "let's
    simplify the legend to "Transfer" "Failure" without the predicted unpredicted": red, off the law, is the caption's)"""
    from matplotlib.lines import Line2D
    g = dict(ls="none", marker="o", ms=MS, mew=1.0)
    handles = [Line2D([], [], color=INK2, **g), Line2D([], [], color=INK2, mfc=SURFACE, **g)]
    labels = ["Transfer", "Failure"]
    if not all(r["final"] for r in rows):
        handles.append(Line2D([], [], color=INK2, alpha=.45, **g))
        labels.append("still training")
    return handles, labels


def beeswarm(a, xs, ys, near=1.12, dodge=1.0):
    """x positions with overlapping markers spread sideways in display space, never across (or within x near of) x = 1.
    11-16 (John: "aren't the blue dots showing more false negatives than the heatmaps and vice versa for the green dots?"):
    a marker within its own width of the line straddled it (scaled d_E 90 |S| 250, lambda .95, ten failures; original
    d_E 90 |S| 125, lambda 1.11, ten transfers), so it is moved just clear of the line on its own side (at most ~2 pt, a
    tenth in lambda), and no sideways step may bring a marker back within that distance"""
    pt = a.figure.dpi / 72
    P = a.transData.transform(np.column_stack([xs, ys])) / pt
    one = a.transData.transform([[1, 0]])[0, 0] / pt
    clear = .5 * MS + .75 + .65                                  # marker radius + white rim + half the line's width (pt)
    P[:, 0] = np.where(np.abs(P[:, 0] - one) < clear, one + np.where(np.asarray(xs) >= 1, clear, -clear), P[:, 0])
    out, placed = P[:, 0].copy(), []
    step = .5 * MS
    for i in np.argsort(-np.abs(np.log(xs))):
        x0, y0 = P[i]
        close = 1 / near < xs[i] < near
        x = x0
        for k in ([0] if close else [0, 1, -1, 2, -2]):
            if abs(k) * step > dodge * MS:
                continue
            cand = x0 + k * step
            if (cand - one) * (x0 - one) <= 0 or abs(cand - one) < clear:
                continue
            if all(np.hypot(cand - px, y0 - py) >= .9 * MS for px, py in placed):
                x = cand
                break
        out[i] = x
        placed.append((x, y0))
    return a.transData.inverted().transform(np.column_stack([out * pt, P[:, 1] * pt]))[:, 0]


def collapse(ax, rows, xlim, ylim, col, metric="n"):
    """(b, e): transfer n against partners available / needed; the law's line at 1"""
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axvspan(xlim[0], 1, color=SHADE, lw=0, zorder=0)
    ax.axvline(1, color=INK, lw=1.3, zorder=1)
    # (the transfer cut n = 0.2 is in the caption, not drawn: John 11-15)
    if metric == "n":
        refs = ((0, r"ignores $z$"), (1, "Joint Bayes"))                   # what n measures (John 11-15: "what is n?")
    else:                                                                    # raw accuracy: chance only (John 11-15: "we
        refs = ((.1, "chance"),)                                             # also dont need to indicate joint bayes")
    for y, label in refs:
        ax.axhline(y, color=HAIR, lw=.6, zorder=0)
        ax.text(.99, y + .012 * (ylim[1] - ylim[0]), label, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=KEY - .5, color=INK2)
    lam = np.array([r["lam"] for r in rows])
    xs = beeswarm(ax, lam, np.array([r["y"] for r in rows]))
    assert not np.any((xs >= 1) != (lam >= 1)), "a dodge crossed the line"
    for r, x in zip(rows, xs):          # raw values in the row's colour; only column 1 is classified (John 11-15)
        ax.plot(x, r["y"], "o", ms=MS + 1.5, mfc=SURFACE, mec=SURFACE, mew=0, zorder=3.8)
        ax.plot(x, r["y"], "o", ms=MS, mfc=col, mec=col, mew=1.0, alpha=1 if r["final"] else .45, zorder=4)
    ax.text(1.08, .97, "law", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=KEY, color=INK)
    ax.set_xticks([.03, .1, .3, 1, 3, 10], [".03", ".1", ".3", "1", "3", "10"])
    ax.set_xticks([], minor=True)
    if metric == "n":
        ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    else:
        ax.set_yticks([0, .25, .5, .75], ["0", "0.25", "0.5", "0.75"])


def heat(ax, rows, arm, cols, cmap, norm, table=False):
    """(c, f): one row per d_E, one column per |S|, seeds as stripes coloured by n; the law's staircase; red = off"""
    import matplotlib.patheffects as pe
    from matplotlib.patches import Rectangle
    ci = {S: j for j, S in enumerate(cols)}
    dims = DIMS[::-1]                  # top to bottom 90 ... 10: d_E grows upwards, as in column 1 (John 11-15)
    nr, nc = len(dims), len(cols)
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    for s in ax.spines.values():
        s.set_visible(False)
    pad, reds = .05, []
    for i, d in enumerate(dims):
        for S in cols:
            rs = sorted((r for r in rows if in_world(r, arm) and r["d"] == d and r["S"] == S), key=lambda r: r["seed"])
            if not rs:
                continue
            x0, sw = ci[S] + pad, (1 - 2 * pad) / len(rs)
            for q, r in enumerate(rs):
                ax.add_patch(Rectangle((x0 + q * sw, i + pad), sw, 1 - 2 * pad, facecolor=cmap(norm(r["y"])),
                                       edgecolor="none", alpha=1 if r["final"] else .45))
            for q in range(1, len(rs)):       # John 11-15: show how many seeds a cell holds: a white line between stripes
                ax.plot([x0 + q * sw] * 2, [i + pad, i + 1 - pad], color="white", lw=1.0, zorder=4.5,
                        solid_capstyle="butt")
    xs, ys = [], []
    for i, d in enumerate(dims):
        S0 = first_size(d, 1 / 30 if arm == "env" or d == 30 else 1 / d)
        e = next((ci[S] for S in cols if S >= S0), nc)
        xs += [e, e]
        ys += [i, i + 1]
    ax.plot(xs, ys, color=INK, lw=2.6, solid_joinstyle="miter", zorder=5, clip_on=False,   # John 11-15: "the Law in
            path_effects=[pe.Stroke(linewidth=5.4, foreground="white"), pe.Normal()])      # column 3 ... more clear"
    e0 = xs[0]                                                 # the label at the staircase's top end, inside the grid
    ax.text(e0 + (.12 if e0 < nc / 2 else -.12), -.1, "law", ha="left" if e0 < nc / 2 else "right", va="bottom",
            fontsize=KEY + .5, color=INK, clip_on=False)
    for p in reds:
        ax.add_patch(p)
    ax.set_yticks(np.arange(nr) + .5, [str(d) for d in dims], fontsize=TICK)
    for t, d in zip(ax.get_yticklabels(), dims):
        t.set_color(BLUE if arm == "env" else GREEN)
    ax.tick_params(axis="y", length=0, pad=2)
    # John 11-15: "get rid of L everywhere now, simplify the heatmap xlabels": one row, the training variables
    # |S| - |S| // 10 (test_states = |S| // 10 held out)
    ax.set_xticks(np.arange(nc) + .5, [str(S - S // 10) for S in cols], fontsize=TICK)
    ax.tick_params(axis="x", length=0, pad=2)
    if table:
        ax.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|$", fontsize=LABEL, labelpad=2)
    ax.set_ylabel(r"$d_E$", fontsize=LABEL, labelpad=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--min-s", type=int, default=MIN_S)
    ap.add_argument("--metric", choices=("n", "acc"), default="acc",
                    help="y and colour: the transfer score n, or the plug-in's raw goal accuracy (John 11-15)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--log-de", action="store_true",          # John 11-15: "Let's go with the linear d_E axis"
                    help="column 1 with d_E on a log axis (log-log), the earlier look")
    ap.add_argument("--final-only", action="store_true", help="leave out runs still training (no faded markers)")
    ap.add_argument("--no-schematic", action="store_true", help="without the first row (zscale_tradeoff.py's panels)")
    a = ap.parse_args()
    a.out = a.out or (OUT if a.metric == "acc" else OUT.replace(".png", "_n.png"))
    if a.log_de and a.out == OUT:
        a.out = OUT.replace(".png", "_loglog.png")
    rows = prep(load(min_s=a.min_s), a.metric)
    if a.final_only:
        rows = [r for r in rows if r["final"]]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    from main.utils import apply_fig_style
    apply_fig_style()
    plt.rcParams["mathtext.fontset"] = "cm"

    # layout in inches: columns phase | collapse | heat map (+ one colour bar); rows z scaled | unscaled
    # John 11-15 09:00 ET: "make the figure much wider": 9.6 in (was 5.5); later: "label (a) (b) (c) only the columns";
    # then: "give the top row their x-labels back and add more space between the rows"
    # John 11-16: "remove empty space where you can so that the figure can be rendered larger": the paper scales the figure
    # to its 5.5 in text width, so every inch of width saved enlarges the print (9.6 -> 8.2 in wide: text and markers 17%
    # larger). Panels 2.5 -> 2.1 in (column 1's |S_Training| axis now ends at 1,300, so its cells keep their spacing),
    # gaps and margins cut to what the labels need; vertical: header, titles, x labels and letters closer
    L = .46
    PW, G1, CW, G2, HW, G3, CBW = 2.1, .42, 2.1, .42, 2.1, .08, .08
    W = L + PW + G1 + CW + G2 + HW + G3 + CBW + .42
    HEAD = .32 if a.metric == "acc" else .54                 # the law (+ n's formula); the key sits in column 1's gap
    RT, PH, XL, GAPR, LET = .24, 1.5, .4, .04, .2             # row title, panel, x labels, row gap, letters
    # John 11-15: "add the new schematics as a new first row of the main figure": zscale_tradeoff.py's three panels (d_E sets
    # Var(z), what transfer costs, what it is worth) in the same columns; titles, x labels + letters, gap to the data rows
    ST, SXL, SGAP = .26, XL + LET, .06
    SCH = 0 if a.no_schematic else ST + PH + SXL + SGAP
    H = HEAD + SCH + 2 * (RT + PH + XL) + GAPR + LET
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax_ = lambda x, ytop, w, h: fig.add_axes([x / W, (H - ytop - h) / H, w / W, h / H])
    xp, xc, xh = L, L + PW + G1, L + PW + G1 + CW + G2
    cols = sorted({r["S"] for r in rows})
    lam = np.array([r["lam"] for r in rows])
    ys = np.array([r["y"] for r in rows])
    xlim = (lam.min() / 1.4, lam.max() * 1.4)
    ylim = (ys.min() - .08, max(1, ys.max()) + .1) if a.metric == "n" else (0, .85)
    cmap = matplotlib.colormaps["viridis"]
    norm = matplotlib.colors.Normalize(0, 1) if a.metric == "n" else matplotlib.colors.Normalize(.1, .8)
    ylab = r"transfer $n$" if a.metric == "n" else "Accuracy"   # John 11-15: "just go with Accuracy"
    axes = []
    # John 11-15: "why scaled is a function of the embedding dim but unscaled is not?": the rows say what they are. In the
    # task z = <k, q> of unit vectors in d_E dimensions, so Var z = 1/d_E; the rescaled runs multiply z by sqrt(d_E / 30)
    # 11-15 later (John): "let's title the first row 'Scaled z: Var(z) = fixed' and second row 'Unscaled: Var(z) = 1/d_e'"
    for k, (arm, col, title) in enumerate((("env", BLUE, r"Scaled $z$: Var$(z)$ = fixed"),
                                           ("none", GREEN, r"Unscaled: Var$(z) = 1/d_E$"))):
        ytop = HEAD + SCH + RT + k * (RT + PH + XL + GAPR)
        ap_, ac, ah = ax_(xp, ytop, PW, PH), ax_(xc, ytop, CW, PH), ax_(xh, ytop, HW, PH)
        world = [r for r in rows if in_world(r, arm)]
        phase(ap_, rows, arm, col, lin=not a.log_de)
        collapse(ac, world, xlim, ylim, col, a.metric)
        heat(ah, rows, arm, cols, cmap, norm, table=True)
        fig.text(.5, (H - ytop + RT * .45) / H, title, ha="center", va="center", fontsize=LABEL + 1, color=col,
                 fontweight="bold")
        ap_.set_ylabel(r"embedding dimension $d_E$", fontsize=LABEL, labelpad=2)
        ac.set_ylabel(ylab, fontsize=LABEL, labelpad=1)
        for ax in (ap_, ac):
            ax.tick_params(labelsize=TICK, length=2.5, colors=INK2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        ap_.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|$", fontsize=LABEL, labelpad=1.5)
        ac.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|\,/\,(d_E\,\sinh(x)\,/\,x)$", fontsize=LABEL, labelpad=1.5)
        if k == 1:                                               # the column letters, under the bottom row only
            for ax, letter in zip((ap_, ac, ah), "abc" if a.no_schematic else "def"):
                p = ax.get_position()
                fig.text((p.x0 + p.x1) / 2, .05 / H, f"({letter})", ha="center", va="bottom", fontsize=LETTER,
                         family="DejaVu Sans")
        axes.append((ap_, ac, ah))
    if not a.no_schematic:
        import zscale_tradeoff as zt
        vs, gs, v_triv, logs = zt.gap_data()
        ytop = HEAD + ST
        sa = [ax_(x, ytop, w, PH) for x, w in ((xp, PW), (xc, CW), (xh, HW))]
        runs = zt.runs_data(final_only=a.final_only)               # John 11-15: "all of the data in all 3"
        zt.panel_var(sa[0], runs)
        zt.panel_cost(sa[1], runs)
        zt.panel_worth(sa[2], vs, gs, runs)
        for ax, title, letter in zip(sa, zt.TITLES, "abc"):
            p = ax.get_position()
            fig.text((p.x0 + p.x1) / 2, (H - HEAD - ST * .45) / H, title, ha="center", va="center", fontsize=LABEL + 1,
                     color=INK, fontweight="bold")
            fig.text((p.x0 + p.x1) / 2, (H - (ytop + PH + SXL - .05)) / H, f"({letter})", ha="center", va="bottom",
                     fontsize=LETTER, family="DejaVu Sans")
    # column 1's key in one line above its top panel, clear of the "law" label at the panel's top edge
    p = axes[0][0].get_position()
    fig.legend(*marker_key(rows), loc="lower left", bbox_to_anchor=(p.x0 - .04 / W, p.y1 + .19 / H), ncol=5,
               frameon=False, fontsize=KEY, handletextpad=.25, handlelength=1.0, columnspacing=1.1, borderpad=0,
               borderaxespad=0)
    # one colour bar for both heat maps
    top, bot = axes[0][2].get_position(), axes[1][2].get_position()
    cax = fig.add_axes([top.x1 + G3 / W, bot.y0, CBW / W, top.y1 - bot.y0])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax)
    if a.metric == "n":
        cb.set_ticks([0, .5, 1], labels=["0", "0.5", "1"])
    else:
        cb.set_ticks([.1, .3, .5, .7], labels=["0.1", "0.3", "0.5", "0.7"])
    cb.ax.tick_params(labelsize=TICK, length=2)
    cb.outline.set_visible(False)
    cb.set_label(ylab, fontsize=LABEL, labelpad=1)

    # header: the law, the transfer score, then one key
    # John 11-15 ("where do the magic 8 and 10 come from?"): 8 pi^2 z0^2 = 2 Var(2 pi z) (2 pi: the likelihood is periodic
    # in z with period 1; 2: each likelihood cell multiplies two such sinusoids, one per interaction of the pair, z01 and
    # z10); |S| // 10 = the held-out test variables (CognitiveGridworld test_states default)
    # John 11-15: the training variables (a held-out variable trains only with them: env_generators.py keeps <= 1 test
    # variable per training environment); later: a subscript, and the formula in place of P ("we dont need 'Partners
    # needed' since that is the law")
    # John 11-16: "can you please capitalize "Transfer when" and make this text larger?" (was LABEL + 1)
    fig.text(.5, 1 - .06 / H, r"Transfer when $|\mathcal{S}_{\mathrm{Training}}| > d_E\,\sinh(x)\,/\,x$,   "
             r"$x = 2\,\mathrm{Var}(2\pi z)$", ha="center", va="top", fontsize=12)
    if a.metric == "n":
        fig.text(.5, 1 - .3 / H, N_FORMULA, ha="center", va="top", fontsize=LABEL)
    # (John 11-15: the markers' key goes to the caption: filled = predicted transfer, hollow = predicted failure, red =
    # unpredicted failure; the lines are named in the panels)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=300, facecolor=SURFACE)
    print(f"figure -> {a.out}")
    if a.pdf:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(a.out[:-4] + ".pdf", facecolor=SURFACE)
        print(f"figure -> {a.out[:-4]}.pdf")

    # caption tallies
    print(f"|S| >= {a.min_s}: {len(rows)} runs ({sum(r['final'] for r in rows)} final), "
          f"{len({(r['arm'] if r['d'] != 30 else 'both', r['d'], r['S']) for r in rows})} cells; "
          f"{sum(not r['off'] for r in rows)} of {len(rows)} on the law's side")
    lo, hi = [r for r in rows if r["lam"] < 1], [r for r in rows if r["lam"] >= 1]
    print(f"  {sum(r['n'] >= CUT for r in lo)} of {len(lo)} below the need transfer, {sum(r['n'] >= CUT for r in hi)} of "
          f"{len(hi)} at or above it; control need = 2.63 d_E: "
          f"{sum((r['n'] >= CUT) != (r['lam0'] >= 1) for r in rows)} of {len(rows)} on the wrong side")
    for name, arm in (("z scaled", "env"), ("unscaled", "none")):
        w = [r for r in rows if in_world(r, arm)]
        print(f"  {name} row (with d_E 30): {len(w)} runs, {sum(r['off'] for r in w)} off the law")
    for r in rows:
        if r["off"]:
            print(f"  off the law: {r['arm']} d_E {r['d']} |S| {r['S']} seed {r['seed']}: lambda {r['lam']:.2f}, n {r['n']:.3f}")


if __name__ == "__main__":
    main()

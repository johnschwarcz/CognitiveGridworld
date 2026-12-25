r"""
The paper's Figure 10: how sensitive are Echo State Networks with a trained read-in to the reservoir's hyperparameters, to
the read-out's regularization and to the reservoir's size?

y: goal accuracy on novel environments at T = 30 (argmax of the goal variable's read-out), 20,000 test episodes; lines:
Joint and Naive Bayes. One network per point, one setting varied at a time from rho = .9, gamma = 1, p = .1, N = 1,000 units:
a leaky-tanh reservoir that is never trained, with a read-in and a read-out trained by SGD around it (esn_trained_readin.py:
40,000 updates of 2,000 fresh episodes).
  (a) spectral radius rho, leak rate gamma and connection density p, each on its own x axis
  (b) the read-out's regularization at the best setting (rho = 1.2): logistic and ridge read-outs (ridge lambda relative to
      the mean eigenvalue of X'X)
  (c) reservoir size N
Read-outs are fit on 200,000 training-environment episodes; lambda is chosen on 20,000 novel-environment episodes, the
accuracy is that on another 20,000.
Other networks, loaded and printed but not drawn: dense reservoirs (every unit reads all 15 inputs through random weights;
esn_convex.py's sweep and half of sweep2), channel-local ones (a fixed random read-in in which a unit reads one observation bit
and that channel's two Z values; the other half of sweep2) and the paper's ESN (a frozen LSTM).

    python esn_convex_plot.py [--pull] [--pdf]

The figure is drawn at its printed size, 5.5 x 2.1 in (the ICLR \textwidth), for \includegraphics[width=\textwidth], so its
type prints at 7-9 pt. --five: the earlier 5-panel layout. Without the runs' files (esn_trained_readin/*.json) the figure is
drawn from esn_convex_paper_values.json, the paper figure's runs recovered from its vector PDF; on a fresh clone:
    python main/data_tools.py light-restore && python main/REPLICATION/claude_plots/esn_convex_plot.py --pdf
"""
import os, sys, json, glob, argparse, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from main.utils import fig_path, apply_fig_style

EXP = os.path.join(ROOT, "main", "DATA", "experimental")
DATA = os.path.join(EXP, "esn_convex")
TRAINED = os.path.join(EXP, "esn_trained_readin")
sys.path.insert(0, os.path.join(ROOT, "main", "REPLICATION", "trainings"))
from esn_convex import LAMS, LOG_LAMS

DENSE, LOCAL, TRAIN, RNN, PAPER = "#1f3b73", "#e66101", "#1b9e77", "#2a6fdb", "#7a7a7a"
NEUTRAL = "0.4"                                                  # panels (b) and (c) of the 3-panel figure
DEFAULT = dict(rho=.9, alpha=1., density=.1, N=1000)             # the trained-read-in runs vary one knob from here
SQ = "sum_sq_soft"                                               # summed [x; x^2; u], logistic on Joint's posterior
# the 3-panel figure is drawn at its printed size, the ICLR \textwidth, for \includegraphics[width=\textwidth]: every
# size below is the printed one in points
TEXTWIDTH = 5.5                                                  # inches
PRINT = dict(tick=7, label=8, title=9, legend=7, letter=9)       # points, as printed
# (a)'s knob-axis text in a darker step of each knob's hue: the hues are 2.8:1 (green), 3.2:1 (orange) and 4.4:1 (blue)
# on white, too faint for 7 pt text; these are 4.6-4.7:1. The markers keep the hues.
INK = {"#1baf7a": "#15855d", "#2a78d6": "#2874d0", "#eb6834": "#cb4814"}


def pull():
    os.makedirs(TRAINED, exist_ok=True)
    for pat in ("sweep*_N1000_p*.jsonl", "scale*.json"):
        subprocess.run(f"scp -q -o BatchMode=yes 'elsc-cluster:cgw/runs/esn_convex/{pat}' {DATA}/", shell=True)
    subprocess.run(f"scp -q -o BatchMode=yes 'elsc-cluster:cgw/runs/esn_trained_readin/{{rho,lstm}}*.json' {TRAINED}/", shell=True)
    subprocess.run(f"cp -p {ROOT}/runs/esn_trained_readin/rho*_N1000_s0.json {TRAINED}/ 2>/dev/null", shell=True)


# the best read-out that is linear in the observation counts. Fitted per environment (cross-entropy; weights any
# function of Z, so Naive Bayes is one member and the fit is never below it): .505 = Naive + .0554. One logistic
# read-out for all environments (trainings/esn_shared_linear.py; soft Joint targets, lambda chosen on the validation
# set, the ESNs' splits): counts + Z .134, + count x Z products .188, + count x Fourier(Z) products .240; the same fit
# on Naive's own log-likelihoods .440 (Naive .451). The shared fits are lower bounds on the best shared count rule
# (richer Z codes could go higher)
LIN_EDGE = .0554
SHARED_LIN = os.path.join(ROOT, "main", "DATA", "experimental", "esn_convex", "shared_linear", "result.json")


def best(rec):
    """test accuracy of the read-out with the highest validation accuracy"""
    return max((v for v in rec.values() if isinstance(v, dict) and "val" in v), key=lambda v: v["val"])["test"]


def best_val(rec):
    """the validation accuracy that best() picks by"""
    return max(v["val"] for v in rec.values() if isinstance(v, dict) and "val" in v)


def json_files(d, pat):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, pat)))]


def load():
    lines = lambda pat: [json.loads(l) for f in sorted(glob.glob(os.path.join(DATA, pat))) for l in open(f) if l.strip()]
    files = lambda d, pat: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, pat)))]
    sweep2 = lines("sweep2_N1000_p*.jsonl")
    dense = [dict(r, cfg=dict(r["cfg"], readin="dense", topology="gaussian")) for r in lines("sweep_N1000_p*.jsonl")]
    dense += [r for r in sweep2 if r["cfg"]["readin"] == "dense"]
    local = [r for r in sweep2 if r["cfg"]["readin"] == "local"]
    trained = files(TRAINED, "rho*.json")
    # without the runs' files: the paper figure's runs recovered from its vector PDF (DATA_light, `python
    # main/data_tools.py light-restore`); their own files win
    if not trained and os.path.exists(os.path.join(DATA, "esn_convex_paper_values.json")):
        trained = json.load(open(os.path.join(DATA, "esn_convex_paper_values.json")))["runs"]
    return (dense, local, trained, files(DATA, "scale_c*.json"), files(DATA, "scale2_r*.json"),
            json.load(open(os.path.join(DATA, "paper.json"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--pdf", action="store_true", help="also save a PDF (TrueType fonts)")
    ap.add_argument("--linear", action="store_true",
                    help="linear x axes -> esn_convex_linear.png")
    ap.add_argument("--five", action="store_true", help="the earlier 5-panel layout -> esn_convex_5panel.png")
    args = ap.parse_args()
    if args.pull:
        pull()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fs = apply_fig_style()
    dense, local, trained, scale, scale2, paper = load()
    control = [r for r in trained if r.get("tf32") and r["N"] == 1000]        # the TF32 precision control: not drawn
    trained = [r for r in trained if r not in control]                        # (it would double every knob's default point)
    for r in control:
        print(f"TF32 control {r['name']}: own {r['final']['test']:.3f}, exact {r['exact_soft']['test']:.3f}")
    naive, joint = paper["bayes"]["test"]["naive"], paper["bayes"]["test"]["joint"]
    rnn, esn = (paper[n]["own"]["test"] for n in ("fully_trained_ctx_2_e5", "reservoir_ctx_2_e5"))
    lin = naive + LIN_EDGE

    # the trained read-in only; y = Joint Bayes' accuracy minus the network's on the same 20,000 novel-environment test
    # episodes, log scale, inverted so that up = closer to Joint
    gap = lambda r, acc: r["bayes"]["joint_test"] - acc
    b0 = next(r for r in trained if all(r[k] == v for k, v in DEFAULT.items()))["bayes"]
    g_naive = b0["joint_test"] - b0["naive_test"]
    g_lin = b0["joint_test"] - (b0["naive_test"] + LIN_EDGE)
    fig, ax = plt.subplots(1, 5, figsize=(5 * 2.9 + 1.7, 2.0 + 2.3), sharey=True, constrained_layout=True)

    def one_knob(a, k, marker="D", color=TRAIN, ms=7, y=gap, lw=1.4, mew=.7):
        """the trained-read-in runs that differ from DEFAULT in this knob only"""
        runs = sorted((r for r in trained if all(r[j] == v for j, v in DEFAULT.items() if j != k)), key=lambda r: r[k])
        a.plot([r[k] for r in runs], [y(r, best(r)) for r in runs], "-", marker=marker, color=color, ms=ms, lw=lw,
               zorder=6, markeredgecolor="k", markeredgewidth=mew)  # black outlines
        return runs

    if not args.five:
        # (a) rho, leak rate and p in one panel, each on its own x axis in its colour; (b) lambda, (c) N; rho stays linear:
        # it includes 0
        logx = not args.linear
        # y = the network's goal accuracy at T on its own 20,000 test episodes; Joint / Naive lines from the default
        # network's test episodes (the draws differ by <= .006 in Joint accuracy)
        raw = lambda r, acc: acc
        plt.close(fig)
        # camera-ready: printed sizes (TEXTWIDTH, PRINT); math in Computer Modern, so rho, gamma, p, lambda and N match
        # the serif text and the paper's own symbols (mathtext's default set them in DejaVu Sans oblique)
        plt.rcParams.update({
            "text.hinting": "no_hinting",   # the layout measures its text with this: not left to a computer's matplotlibrc
            "font.size": PRINT["label"], "axes.labelsize": PRINT["label"], "axes.titlesize": PRINT["title"],
            "legend.fontsize": PRINT["legend"], "xtick.labelsize": PRINT["tick"], "ytick.labelsize": PRINT["tick"],
            "mathtext.fontset": "cm", "axes.linewidth": .6, "lines.linewidth": 1.,
            "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .45, "ytick.minor.width": .45,
            "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
            "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 4})
        fig, ax = plt.subplots(1, 3, figsize=(TEXTWIDTH, 2.1), sharey=True, layout="constrained")
        band = (1.25 * PRINT["letter"] + 3) / (72 * fig.get_figheight())   # the panel letters' row, below the layout
        fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))
        # the legends above the Joint Bayes line, so their markers cannot be read as data points: each stands on the
        # line (2 pt above it) and the titles move up by what it overhangs the axes (below)
        on_joint = lambda a: matplotlib.transforms.blended_transform_factory(a.transAxes, a.transData) + \
            matplotlib.transforms.ScaledTranslation(0, 2 / 72, fig.dpi_scale_trans)
        knobs = (("rho", "Spectral radius", r"$\rho$", "#1baf7a", "D", False),
                 ("alpha", "Leak rate", r"$\gamma$", "#2a78d6", "o", True),
                 ("density", "Connection density", r"$p$", "#eb6834", "s", True))
        # camera-ready: plain tick values in place of 10^x (its exponents printed at 2.8 pt) and no minor-tick combs;
        # gamma at the four rates run, p at its decades (0.006, the lowest run, would collide with 0.01)
        ticks = dict(rho=(0, .5, 1, 1.5), alpha=(.03, .1, .3, 1), density=(.01, .1, 1)) if logx else \
            dict(rho=(0, .5, 1, 1.5), alpha=(0, .5, 1), density=(0, .5, 1))
        step = 14                               # pt between the knob axes (one row of tick labels each), any height
        a = ax[0]
        for i, (k, name, sym, col, mk, log) in enumerate(knobs):
            runs = sorted((r for r in trained if all(r[j] == v for j, v in DEFAULT.items() if j != k)), key=lambda r: r[k])
            vals = np.array([r[k] for r in runs], float)
            if log and logx:                    # the panel's position u in [0, 1] <-> the knob's value, log-spaced
                lo, hi = np.log10(vals.min()), np.log10(vals.max())
                fwd = lambda u, lo=lo, hi=hi: 10 ** (lo + np.asarray(u, float) * (hi - lo))
                inv = lambda v, lo=lo, hi=hi: (np.log10(np.clip(np.asarray(v, float), 1e-12, None)) - lo) / (hi - lo)
            else:
                top = vals.max()
                fwd = lambda u, t=top: np.asarray(u, float) * t
                inv = lambda v, t=top: np.asarray(v, float) / t
            # per-marker sizes (a diamond's corners reach 1.41 x its size; a circle of the diamond's size fills its
            # middle): each visible where all three overlap (u = 0, 1)
            a.plot(inv(vals), [raw(r, best(r)) for r in runs], ls="none", marker=mk, color=col,
                   ms={"D": 6.2, "o": 4.8, "s": 3.4}[mk], markeredgecolor="k", markeredgewidth=.5,
                   zorder={"D": 6, "o": 7, "s": 8}[mk],
                   label=f"{name} {sym}")                 # diamond at the back, circle, square in front
            up = a.transAxes + matplotlib.transforms.ScaledTranslation(0, step * i / 72, fig.dpi_scale_trans)
            sec = a.secondary_xaxis(0, functions=(fwd, inv), transform=up)
            sec.set_xticks(ticks[k])
            sec.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            sec.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            sec.tick_params(axis="x", which="both", color=col)                  # tick marks and axis line in the hue,
            sec.tick_params(axis="x", labelcolor=INK[col], labelsize=PRINT["tick"], pad=1.5)   # text in its dark step
            sec.spines["bottom"].set_color(col)
            a.text(1.025, 0, sym, transform=up, ha="left", va="center", color=INK[col], fontsize=PRINT["label"])
        a.tick_params(axis="x", bottom=False, labelbottom=False)
        a.spines["bottom"].set_visible(False)
        a.set_xlim(-.1, 1.06)                   # camera-ready: u = 0's markers and labels clear of the y axis
        # set through mathtext like (b)'s and (c)'s titles (same Computer Modern roman): as plain text its baseline sat
        # 0.86 pt below theirs
        a.set_title(r"$\mathdefault{Reservoir\ parameters}$")
        a.legend(loc="lower center", bbox_to_anchor=(.5, b0["joint_test"]), bbox_transform=on_joint(a), frameon=False,
                 ncol=1, handlelength=1., handletextpad=.5, labelspacing=.2, borderaxespad=0., borderpad=0.)

        a = ax[1]                               # the best N 1,000 run by validation among those that store their paths
        r = max((r for r in trained if "paths" in r and r["N"] == 1000), key=best_val)
        # (b) and (c) get their own markers in a neutral grey, so they do not read as (a)'s green diamonds
        a.plot(LOG_LAMS, r["paths"]["logistic_soft"]["test"], "-p", ms=6, color=NEUTRAL, lw=1.,
               zorder=5, markeredgecolor="k", markeredgewidth=.5)
        a.plot(LAMS, r["paths"]["ridge"]["test"], "--", color=NEUTRAL, lw=1., zorder=5)
        if logx:
            a.set_xscale("log")
            a.set_xticks([1e-6, 1e-4, 1e-2, 1])
            a.xaxis.set_minor_locator(matplotlib.ticker.LogLocator(subs=(1.,), numticks=30))   # every decade, no comb
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_title(r"Read-out regularization $\lambda$")
        a.legend(handles=[plt.Line2D([], [], color=NEUTRAL, marker="p", ms=6, lw=1., markeredgecolor="k",
                                     markeredgewidth=.5, label="Logistic read-out"),
                          plt.Line2D([], [], color=NEUTRAL, ls="--", lw=1., label="Ridge read-out")],
                 frameon=False, loc="lower right", bbox_to_anchor=(1., b0["joint_test"]), bbox_transform=on_joint(a),
                 handlelength=1.8, handletextpad=.5, labelspacing=.2, borderaxespad=0., borderpad=0.)

        a = ax[2]
        runs = one_knob(a, "N", marker="^", color=NEUTRAL, ms=5.5, y=raw, lw=1., mew=.5)
        Nn, G = np.array([r["N"] for r in runs]), np.array([gap(r, best(r)) for r in runs])
        slope = np.polyfit(np.log(Nn), np.log(G), 1)[0]
        print(f"size: gap {np.round(G, 3)} at N {Nn}: power-law slope {slope:.3f} (caption; the fit line is not drawn)")
        if logx:                                # camera-ready: the sizes run as plain numbers (were 10^3, 10^4)
            a.set_xscale("log")
            a.set_xlim(Nn.min() / 1.25, Nn.max() * 1.25)
            a.set_xticks(Nn)
            a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        else:
            a.set_xlim(0, 8800)
        a.set_title(r"Reservoir size $N$")

        y_max = 1.
        for a in ax:
            a.axhline(b0["joint_test"], color="k", lw=.8, zorder=2)
            a.axhline(b0["naive_test"], color="k", lw=.8, ls=":", zorder=2)
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
        ax[0].set_ylim(0, y_max)                             # raw accuracy, up = better
        ax[0].set_yticks(np.arange(0, y_max + 1e-9, .2))
        ax[0].set_ylabel("Accuracy")
        ax[1].set_xlabel(r"$\lambda$")
        ax[2].set_xlabel(r"$N$")
        t = ax[2].get_yaxis_transform()
        for y, lab in ((b0["joint_test"], "Joint Bayes"), (b0["naive_test"], "Naive Bayes")):
            ax[2].text(1.03, y, lab, transform=t, ha="left", va="center", fontsize=PRINT["legend"])
        pad0 = plt.rcParams["axes.titlepad"]    # the titles clear the legends' overhang: 3.5 pt for descenders and air
        for _ in range(3):                      # (a higher title shortens the axes, so the overhang grows: 2 passes)
            fig.canvas.draw()
            over = max(a.get_legend().get_window_extent().y1 - a.bbox.y1 for a in ax if a.get_legend()) * 72 / fig.dpi
            for a in ax:
                a.set_title(a.get_title(), pad=max(pad0, over + 3.5))
        # the layout, then the paper's letters on one line below everything, centred under each panel, in the sans-serif
        # of the paper's other figures (DejaVu Sans; were Computer Modern Sans, printed at 4.5 pt)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        low = min(a.get_tightbbox(rend).y0 for a in ax) / fig.bbox.height - 2 / (72 * fig.get_figheight())
        for a, letter in zip(ax, "abc"):
            p = a.get_position()
            fig.text((p.x0 + p.x1) / 2, low, f"({letter})", ha="center", va="top", family="DejaVu Sans",
                     fontsize=PRINT["letter"])
        out = fig_path("esn_convex_linear.png" if args.linear else "esn_convex.png")
        fig.savefig(out, dpi=400)
        print(out)
        if args.pdf:
            with plt.rc_context({"pdf.fonttype": 42}):
                fig.savefig(out[:-4] + ".pdf")
            print(out[:-4] + ".pdf")
        return

    # linear y from 0 (= Joint Bayes) down; settings and the size law are in the caption
    for a, (k, title, sym, log) in zip(ax, (("rho", "Spectral radius", r"$\rho$", False), ("alpha", "Leak rate", r"$\gamma$", True),
                                            ("density", "Connection density", r"$p$", True))):
        one_knob(a, k)
        if log and not args.linear:
            a.set_xscale("log")
        a.set_title(f"{title} {sym}", fontsize=fs["title"] - 3)

    a = ax[3]                                   # the best N 1,000 run by validation among those that store their paths
    r = max((r for r in trained if "paths" in r and r["N"] == 1000), key=best_val)
    a.plot(LOG_LAMS, [gap(r, v) for v in r["paths"]["logistic_soft"]["test"]], "-D", ms=4, color=TRAIN, lw=1.5, zorder=5,
           markeredgecolor="w", markeredgewidth=.5)
    a.plot(LAMS, [gap(r, v) for v in r["paths"]["ridge"]["test"]], "--", color=TRAIN, lw=1.3, zorder=5)
    print(f"panel 4: {r['name']}")
    if not args.linear:
        a.set_xscale("log")
        a.set_xticks([1e-6, 1e-4, 1e-2, 1])
    a.set_title(r"Read-out regularization $\lambda$", fontsize=fs["title"] - 3)
    a.legend(handles=[plt.Line2D([], [], color="k", marker="D", ms=4, lw=1.5, label="Logistic read-out"),
                      plt.Line2D([], [], color="k", ls="--", lw=1.3, label="Ridge read-out")],
             fontsize=fs["legend"] - 1, frameon=False, loc="lower left", handlelength=1.8)

    a = ax[4]
    runs = one_knob(a, "N")
    Nn, G = np.array([r["N"] for r in runs]), np.array([gap(r, best(r)) for r in runs])
    slope, icpt = np.polyfit(np.log(Nn), np.log(G), 1)
    xx = np.geomspace(Nn.min(), Nn.max(), 50)
    a.plot(xx, np.exp(icpt) * xx ** slope, color="k", lw=1.0, ls=(0, (4, 2)), zorder=7)
    print(f"size: gap {np.round(G, 3)} at N {Nn}: slope {slope:.3f}, halving the gap needs x{2 ** (-1 / slope):.0f} units")
    if args.linear:
        a.set_xlim(0, 8800)
    else:
        a.set_xscale("log")
        a.set_xlim(400, 1.2e4)
    a.set_title(r"Reservoir size $N$", fontsize=fs["title"] - 3)

    y_max = np.ceil(10 * max(max(np.max(l.get_ydata()) for a in ax for l in a.get_lines()), g_naive)) / 10
    for a, letter in zip(ax, "abcde"):
        a.axhline(0, color="k", lw=1.0, zorder=2)
        a.axhline(g_naive, color="k", lw=1.0, ls=":", zorder=2)
        if not args.linear:
            a.axhline(g_lin, color="0.5", lw=1.0, ls=(0, (1, 1.5)), zorder=2)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.set_xlabel(rf"$\mathsf{{({letter})}}$", fontsize=fs["label"])          # the paper's panel letters, sans-serif
    ax[0].set_ylim(y_max, 0)                                 # linear, inverted: 0 = Joint Bayes on top
    ax[0].set_yticks(np.arange(0, y_max + 1e-9, .1))
    t = ax[4].get_yaxis_transform()
    for y, lab, col in ((0, "Joint Bayes", "k"), (g_naive, "Naive Bayes", "k"), (g_lin, "linear rule on counts", "0.4"))[
            :2 if args.linear else 3]:
        ax[4].text(1.02, y, lab, transform=t, color=col, ha="left", va="center", fontsize=fs["legend"] - 1)
    ax[0].set_ylabel("gap to Joint Bayes")
    out = fig_path("esn_convex_5panel" + ("_linear" if args.linear else "") + ".png")
    fig.savefig(out, dpi=200)
    print(out)
    if args.pdf:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(out[:-4] + ".pdf")
        print(out[:-4] + ".pdf")

    acc = lambda recs: np.array([best(r) for r in recs])
    for name, recs in (("dense", dense), ("channel-local", local)):
        v = acc(recs)
        if len(v):                                   # the sweeps' files are not in DATA_light
            print(f"{name}: {len(recs)} settings, {v.min():.3f}-{v.max():.3f}, median {np.median(v):.3f}")
    print("dense by N:", {n: round(float(np.mean([best(r) for r in scale if r["N"] == n])), 3) for n in sorted({r["N"] for r in scale})})
    print("channel-local by N:", {(r["cfg_id"], r["N"]): round(r[SQ]["test"], 3) for r in local + scale2
                                  if SQ in r and r["cfg_id"] in {s["cfg_id"] for s in scale2}})
    print("trained read-in:", {r["name"]: round(best(r), 3) for r in trained})
    print(f"Naive {naive:.3f}  Joint {joint:.3f}  trained RNN {rnn:.3f}  paper's ESN {esn:.3f}")


if __name__ == "__main__":
    main()

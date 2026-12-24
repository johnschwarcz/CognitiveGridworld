"""Figure for the ESN question: how sensitive are the ESN results to the reservoir's hyperparameters (spectral radius,
leak rate, sparsity) and to read-out regularization, and can a large reservoir with tuned hyperparameters beat Naive
Bayes? One panel per item of the question; y = accuracy on novel environments at T = 30 in every panel
(argmax of the goal variable's read-out). Reference levels: Joint and Naive Bayes; the trained RNN and the paper's ESN (a
frozen LSTM with a trained read-in and read-out), both N = 1,000 with their own read-outs. John 11-10 15:10: "we dont
need to show the trained RNN or horizontal lines besides joint and naive bayes" -> the paper's ESN is one point in the
size panel; the legend says what a dot / line / diamond is (trained read-in: one run per point, no hidden scatter).

John 11-10 09:30: show only the trained read-in and the channel-local read-in (the dense, classical read-in, .10-.26
at every setting and N up to 20,000, is still loaded and printed, not drawn).
Three kinds of echo-state network (leaky-tanh reservoir, never trained; N = 1,000 except in the last panel):
  dense          the classical ESN, every unit reads all 15 inputs through random weights: esn_convex.py sweep (294 random
                 settings) + the dense half of sweep2 (120 random settings; Gaussian / orthogonal / cycle reservoirs)
  channel-local  a fixed random read-in in which a unit reads one observation bit and that channel's two Z values (the
                 other half of sweep2)
  trained        esn_trained_readin.py: read-in and read-out trained by SGD around the frozen reservoir (40,000 updates of
                 2,000 fresh episodes), one knob varied at a time from rho .9, alpha 1, p .1, N 1,000; drawn as runs finish
Only classical leaky-tanh ESNs are drawn (John 11-11 01:10: "keep it simple, just classic ESNs"; the two marks below were
added at 00:55 and removed). For the record (John 11-11: "is this an LSTM ESN like in
the paper or everything in this figure is with classic simple ESNs?"): the open diamond = esn_trained_readin.py task 10,
the paper's core (a frozen random LSTM, N 1,000) with the same trained read-in / read-out and budget as the green line
(own read-out .395, exact .402; classical core at N 1,000: .389 / .399), and the grey triangle = the paper's ESN itself
(frozen LSTM, its own training: 400M episodes vs 80M here; .430).
A dot = one setting with the read-out that scores best on the validation set (ridge or multinomial logistic on the final or
the time-summed state; sweep2 adds squared states and soft targets = Joint's posterior at T); thin line = the best setting
within each part of the knob's range. Read-outs are fit on 200,000 training-environment episodes; settings and lambda are
chosen on 20,000 novel-environment episodes, the accuracy is that on another 20,000.
  panels 1-3  accuracy against spectral radius, leak rate, connection density (density: Gaussian reservoirs only)
  panel 4     accuracy against the read-out's regularization strength for the best dense and the best channel-local
              setting of sweep2 on summed [x; x^2; u]: logistic with soft targets (lambda per weight, standardized
              features) and ridge (lambda / mean eigenvalue of X'X)
  panel 5     accuracy against reservoir size N: dense = the first sweep's best three settings x 2 seeds (line = mean);
              channel-local = sweep2's best two settings with the summed [x; x^2; u] soft logistic read-out (N <= 8,000);
              trained read-in at the sizes that have finished

11-10 05:30 (the script prints these): dense 357 settings .10-.24 (median .19); channel-local 57 settings .16-.46 (median
.27; best = setting 80: rho .08, alpha .30, p .007); with size, dense .21 (N 500) -> .26 (20,000), channel-local setting 80
.458 / .465 / .478 / .483 at N 1,000 / 2,000 / 4,000 / 8,000 and setting 116 .452 / .478 / .488 at 1,000 / 2,000 / 4,000;
trained read-in rho .9: .399, rho 0: .422 (2 of 11 runs finished). Naive .45, Joint .77, trained RNN .76, paper's ESN .43.
So a tuned fixed reservoir passes Naive Bayes by at most .04 and only with the channel-local read-in and squared states;
the trained RNN is .27 above that.
RESULT 11-13 21:40 IST (trained read-in, larger N; esn_trained_readin.py tasks 11-13 = N 4,000 / 8,000 with TF32 matmuls on
an A100, + the TF32 control at N 1,000): the control matches fp32 (exact read-out .400 vs .399, own .392 vs .390), so it
is printed, not drawn. Exact read-out vs N: .377 / .399 / .418 / .439 at N 500 / 1,000 / 2,000 / 4,000 (own read-outs
.365 / .390 / .396 / .421), about +.02 per doubling; Naive Bayes .451. N 8,000 (11-14 00:07 IST): exact .455 (val .452,
lambda 1e-4; own .422) = Naive Bayes' level (+.004, about one standard error of a 20,000-episode test); its CPU read-out
fit alone took ~4 h. Channel-local N 500 (scale2 rank 0, seed 1, local CPU): .433, so both lines span N 500-8,000.
RESULT 11-14 03:06 IST (John 11-13: trained networks in panel 4 and every series spanning the channel-local range;
esn_trained_readin.py tasks 14-17, local GPUs, fp32, which now store their read-out paths and nets): rho 1.5 .392,
alpha .03 .406, p .006 .400 (exact read-outs; own .373 / .399 / .392). The rho 1.2 rerun (best N 1,000 setting by
validation) reproduces the cluster run: exact .420 vs .423, own .396 vs .404 (old file kept as old_cluster_rho1.2_...json);
panel 4 draws its paths: logistic (soft targets) .420 / .421 / .418 / .393 / .351 at lambda 1e-6 ... 1e-2; ridge on its
summed states .353 at the smallest lambda, best .357 (lambda 1.8e-3 x the mean eigenvalue), .241 at the largest. Every knob leaves the trained read-in at .39-.42 at N 1,000; only N moves it.

11-14 03:40 IST REDESIGN (John: "Can we do all y-axes ... gap to joint bayes?"; "If it's all about the readout, let's
remove the channel local readin points and just put the data we have for the trained readin"): only the trained read-in
is drawn; y = Joint Bayes' goal accuracy minus the network's, on the same 20,000 novel-environment test episodes (Joint
.772 there; Naive .453), log scale, inverted (up = closer). Why: the channel-local points' read-out used summed
[x; x^2; u] (u = counts and T x Z); with summed [x; u] the channel-local scored .365 / .377 / .391 / .398 / .403 at N 500-
8,000, below the trained read-in's summed-x read-out (.377 / .399 / .418 / .439 / .455) at every N. Size: gap .392 / .369
/ .351 / .333 / .317 at N 500-8,000 = a power law, gap ~ N^-0.076 (halving it would take ~10,000x more units if the trend
held; against the dataset's Joint .767 instead the exponent is -0.081: the extrapolation is fragile, the fit is not).
The pre-redesign plotter is in the session scratchpad (esn_convex_plot_before_gap.py).
11-14 03:55 IST FINAL (John: "no local readin or fancy readout and just wrap it up"). For the reply's text: the best FIXED
reservoir found (channel-local random read-in, 57 random settings, summed [x; x^2; u] read-out) does pass Naive slightly:
.458 at N 1,000, .483 at N 8,000 (Naive .451): +.03 at most, .28 below Joint. Not drawn, but "no reservoir beats Naive"
would contradict it. Only 4 of its 57 settings beat the best trained read-in (.427 with the same read-out).
John 11-14 03:58 IST: "squared readout is already too complex" -> the reply keeps to LINEAR read-outs of the reservoir
state (summed states, + inputs). Then no reservoir exceeds Naive: trained read-in .455 at N 8,000 (= Naive .451 within
~1 SE), channel-local fixed read-in at most .403 (N 8,000, summed [x; u]).
John 11-14 ~13:30 ET: linear y up to gap 0 (= Joint Bayes), notes moved to the caption, panel letters. CAPTION (draft):
Echo-state networks with a trained read-in stay far from Joint Bayes. Gap = Joint Bayes' goal accuracy at T = 30 minus the
network's, on 20,000 novel-environment episodes (0 = Joint Bayes, top). One network per point, one setting varied at a time
from rho = 0.9, gamma = 1, p = 0.1, N = 1,000 units (11-15, John: the leak rate is gamma in figure and text; alpha is the
manuscript's loss exponent). (a-c) Spectral radius, leak rate and connection density of the frozen
leaky-tanh reservoir. (d) Read-out regularization at the best setting (rho = 1.2): logistic and ridge read-outs (ridge lambda
relative to the mean eigenvalue). (e) Reservoir size; dashed: power-law fit, gap ~ N^-0.08. Read-outs fit on 200,000
training-environment episodes, lambda chosen on another 20,000 novel-environment episodes. Dotted: Naive Bayes and a linear
rule on the observation counts (cross-entropy fit).

    python esn_convex_plot.py [--pull] [--pdf]

The 3-panel figure (the default) is drawn at its printed size, 5.5 x 2.1 in (the ICLR \textwidth): include it with
\includegraphics[width=\textwidth] so that its type prints at 7-9 pt (12-17, camera-ready).
Without the runs' files (esn_trained_readin/*.json, lost with the desktop that held them, 12-17), the figure is drawn
from esn_convex_paper_values.json, the paper figure's runs recovered from its vector PDF; on a fresh clone:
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
NEUTRAL = "0.4"                                                  # panels (b) and (c) of the 3-panel figure (John 11-15)
DEFAULT = dict(rho=.9, alpha=1., density=.1, N=1000)             # the trained-read-in runs vary one knob from here
SQ = "sum_sq_soft"                                               # summed [x; x^2; u], logistic on Joint's posterior
# Camera-ready (John 12-17: "polish this figure for the camera ready version. Particularly the readability", "I'd like
# the (a) (b) (c) to be larger"): the 3-panel figure is drawn at its printed size, the ICLR \textwidth, for
# \includegraphics[width=\textwidth] (scale 1), so every size below is the printed one in points. Drawn at 11.5 in and
# scaled by 0.48 it printed its tick labels at 4.1 pt, their exponents at 2.8, titles at 5.7 and the letters at 4.5
# (caption: 10 pt; the paper's other figures letter their panels at 7-8 pt).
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
    # 11-13: tasks 14-17 ran on the local GPUs (the cluster's rho 1.2 result is kept as old_cluster_rho1.2_...json)
    subprocess.run(f"cp -p {ROOT}/runs/esn_trained_readin/rho*_N1000_s0.json {TRAINED}/ 2>/dev/null", shell=True)


# John 11-10 16:00 ("maybe esn_convex is where the best linear correction should go?"), then 16:20: "the best linear
# readout of the counts needs to be fit over all environments ... Maybe it can have Z as a regressor, but it shouldnt be
# separate per environment, that's cheating": trainings/esn_shared_linear.py, ONE logistic read-out for all environments
# (soft Joint targets, lambda on val, same splits as the ESNs): counts + Z .134; + count x Z products .188; + count x
# Fourier(Z) products .240 (val-chosen, drawn); control: the same fit on Naive's own log-likelihoods .440 (Naive .451).
# Lower bounds on the best shared count rule (richer Z codes could go higher), never an upper bound. John 11-10 16:50:
# draw the per-environment CE fit instead ("best linear function of counts", .505 = Naive + .0554, paired edge exact):
# weights any function of Z (fit per environment from the exact tables), logits linear in the counts; Naive Bayes is one
# member, so it is never below Naive. The shared fits stay in the caption only.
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
    # John 12-17 (the desktop that held the runs' files is gone): without them, the paper figure's runs as recovered
    # from its vector PDF (DATA_light, put in place by `python main/data_tools.py light-restore`); their own files win
    if not trained and os.path.exists(os.path.join(DATA, "esn_convex_paper_values.json")):
        trained = json.load(open(os.path.join(DATA, "esn_convex_paper_values.json")))["runs"]
    return (dense, local, trained, files(DATA, "scale_c*.json"), files(DATA, "scale2_r*.json"),
            json.load(open(os.path.join(DATA, "paper.json"))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--pdf", action="store_true", help="also save a PDF (TrueType fonts)")
    ap.add_argument("--linear", action="store_true",     # John 11-14: "without any log scaling (or the linear counts line)"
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

    # John 11-14 ("can we do all y-axes ... gap to joint bayes?" and "If it's all about the readout, let's remove the channel
    # local readin points and just put the data we have for the trained readin"): the trained read-in only; y = Joint Bayes'
    # accuracy minus the network's on the same 20,000 novel-environment test episodes (each run's own Bayes), log scale,
    # inverted so that up = closer to Joint. (The channel-local points' read-out had squared states and the inputs, which
    # the trained runs' did not: esn_trained_sqreadout.py.)
    gap = lambda r, acc: r["bayes"]["joint_test"] - acc
    b0 = next(r for r in trained if all(r[k] == v for k, v in DEFAULT.items()))["bayes"]
    g_naive = b0["joint_test"] - b0["naive_test"]
    g_lin = b0["joint_test"] - (b0["naive_test"] + LIN_EDGE)
    fig, ax = plt.subplots(1, 5, figsize=(5 * 2.9 + 1.7, 2.0 + 2.3), sharey=True, constrained_layout=True)

    def one_knob(a, k, marker="D", color=TRAIN, ms=7, y=gap, lw=1.4, mew=.7):
        """the trained-read-in runs that differ from DEFAULT in this knob only"""
        runs = sorted((r for r in trained if all(r[j] == v for j, v in DEFAULT.items() if j != k)), key=lambda r: r[k])
        a.plot([r[k] for r in runs], [y(r, best(r)) for r in runs], "-", marker=marker, color=color, ms=ms, lw=lw,
               zorder=6, markeredgecolor="k", markeredgewidth=mew)  # John 11-15: black outlines, bigger markers
        return runs

    if not args.five:
        # John 11-14: "can we put panels 1-3 together with a per-param x-axis? and reduce the height of the figure": (a) rho,
        # alpha and p in one panel, each scaled to the panel width and read on its own x-axis in its colour; (b) lambda,
        # (c) N; no linear-rule line. Later: no lines between (a)'s points; the alpha / p axes inside the panel's empty lower
        # part (one row of tick labels, so (b) and (c) keep their height); then "back to log scaling x axis and squeeze the 3
        # axes closer" (rho stays linear: it includes 0); no fit line in (c) (its dashed black read as (b)'s ridge read-out)
        logx = not args.linear
        # John 11-15 ("the y axis is still gap to bayes, can we make it raw accuracy?"): y = the network's goal accuracy at T
        # on its own 20,000 test episodes; Joint / Naive Bayes lines from the default network's test episodes (the runs'
        # three test draws differ by <= .006 in Joint accuracy). The printed N slope stays the gap's.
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
        # John 11-15: the legends above the Joint Bayes line, so their markers cannot be read as data points. At the
        # printed size (a)'s three rows need a little more than the room above the line, so each legend stands on the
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
            # John 11-15: "make the marker outlines black and increase the size of the circle and diamond": per-marker
            # sizes (a diamond's corners reach 1.41 x its size; a circle of the diamond's size fills its middle).
            # Camera-ready sizes in printed points, the same order: each visible where all three overlap (u = 0, 1)
            a.plot(inv(vals), [raw(r, best(r)) for r in runs], ls="none", marker=mk, color=col,
                   ms={"D": 6.2, "o": 4.8, "s": 3.4}[mk], markeredgecolor="k", markeredgewidth=.5,
                   zorder={"D": 6, "o": 7, "s": 8}[mk],         # John 11-15: "the markers in front smaller than the ones
                   label=f"{name} {sym}")                 # behind": diamond at the back, circle, square in front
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
        # John 11-15 ("should we have different markers for panels 2 and 3?"): (b) and (c) get their own markers in a
        # neutral grey, so they do not read as (a)'s green spectral-radius diamonds
        a.plot(LOG_LAMS, r["paths"]["logistic_soft"]["test"], "-p", ms=6, color=NEUTRAL, lw=1.,   # 11-15: (b) / (c) markers swapped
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

        y_max = 1.                                           # John 11-15: "make the y-axis 0 to 1"
        for a in ax:
            a.axhline(b0["joint_test"], color="k", lw=.8, zorder=2)
            a.axhline(b0["naive_test"], color="k", lw=.8, ls=":", zorder=2)
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
        ax[0].set_ylim(0, y_max)                             # raw accuracy, up = better
        ax[0].set_yticks(np.arange(0, y_max + 1e-9, .2))
        ax[0].set_ylabel("Accuracy")                         # John 11-15
        ax[1].set_xlabel(r"$\lambda$")                       # John 11-15: x labels on (b) and (c) too, symbols as (a)'s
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

    # John 11-14: "take the gap all the way up to 0", "simplify the text, remove the note if this can be in a caption":
    # linear y from 0 (= Joint Bayes) down; the run settings, sets and the size law moved to the caption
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
    if args.pdf:                                                  # John 11-14: "send ... esn_convex as pdfs"
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(out[:-4] + ".pdf")
        print(out[:-4] + ".pdf")

    acc = lambda recs: np.array([best(r) for r in recs])
    for name, recs in (("dense", dense), ("channel-local", local)):
        v = acc(recs)
        if len(v):                                   # the sweeps' files are not in DATA_light (12-17)
            print(f"{name}: {len(recs)} settings, {v.min():.3f}-{v.max():.3f}, median {np.median(v):.3f}")
    print("dense by N:", {n: round(float(np.mean([best(r) for r in scale if r["N"] == n])), 3) for n in sorted({r["N"] for r in scale})})
    print("channel-local by N:", {(r["cfg_id"], r["N"]): round(r[SQ]["test"], 3) for r in local + scale2
                                  if SQ in r and r["cfg_id"] in {s["cfg_id"] for s in scale2}})
    print("trained read-in:", {r["name"]: round(best(r), 3) for r in trained})
    print(f"Naive {naive:.3f}  Joint {joint:.3f}  trained RNN {rnn:.3f}  paper's ESN {esn:.3f}")


if __name__ == "__main__":
    main()

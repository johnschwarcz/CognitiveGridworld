# Rebuilt 2026-12-17 from the transcripts of the Claude Code session that wrote it ("cluster training", 2026-11-15/16):
# every Write and Edit replayed in order. The original is commit 678bb8f on the local branch zscale-exp of the worktree
# ~/Desktop/cgw_zscale, never pushed and now unreachable. This file's first version in this repository is the rebuilt
# file, byte for byte (29,057 bytes, md5 144bba4ec9be8edd0e8301192d8fa5ce: the size the original had on disk); on the
# published values (README.md in main/DATA_light/experimental/bayes_gen_zscale) it redraws the published figure exactly.
# Since: the camera-ready version, the published values, --submitted and --logs (12-17; the docstring's last part).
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

Camera-ready (John 12-17: "polish this figure for the camera ready version. Particularly the readability"; "it is very
important that we can recreate that figure exactly and update the repo to include the code for doing this"). The paper's
figure is now drawn at its printed size, 5.5 in wide (the ICLR text width; the published one was drawn 8.18 x 7.26 in and
printed at x0.672, its type at 3.5-5.7 pt): type at 7-9 pt (PRINT), marks and lines at their printed size, the row-coloured
text (row titles, d_E labels, "law", the schematic's line names) in darker steps of the row colours (4.6:1 on white; the
marks keep the colours). --submitted draws the published figure (SUBMITTED: the original sizes and layout), exactly.
Data: the raw logs were lost with the worktree's computer (the cluster's may still be in ~/cgw_zscale/runs/bayes_gen/ on
the ELSC cluster). The figure is drawn from PUBLISHED, the values the published figure plots, recovered from its vector
PDF (exact to the PDF's precision; python main/data_tools.py light-restore puts it in main/DATA); --logs reads raw logs
instead, as the original did (main/DATA/experimental/bayes_gen_zscale/ and runs/bayes_gen/). (e)'s beeswarm places the
runs in the published figure's order (beeswarm_order in PUBLISHED): numpy's quicksort leaves the order of equal lambdas
to the machine's sort, so the original's np.argsort is used only with --logs.

    python zscale_theory_fig.py --pdf --final-only               -> figure_bin/zscale_theory.pdf (camera-ready: the paper's)
    python zscale_theory_fig.py --pdf --final-only --submitted   -> figure_bin/zscale_theory_submitted.pdf (as published)
    python zscale_theory_fig.py --pdf --final-only --v2          -> figure_bin/zscale_theory_v2.pdf (the 12-20 polish)

12-21 (V4, PRINT; John: "pull a-b together (since they can share y-axes) into a new panel a titled 'Var(z) sets pairs
needed for transfer' and maybe we can shrink their shared ylim? Besides that let's stick to the original a-d. I like what
you did to the dots in panel e, let's keep that change, and maybe we could fit some sort of curve on them to show the
average trend?"): the 12-20 polish with (a) and (b) as one pair on one Var(z) axis (10^-3 to 0.3), so the panels are
a-e; (d), the old (e), with small see-through dots and a logistic fitted to each row's runs (trend(), dotted; a smoothing
spline that assumes no shape rises at the same point). Data, law and the 0.3
cut unchanged; --v2 draws the 12-20 polish (PRINT_V2), --submitted the published figure, both exactly.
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
# 12-17 camera-ready: every size in one place. SUBMITTED = the published figure's (drawn 8.18 in wide, printed at x0.672);
# PRINT = drawn at the printed size, 5.5 in: type 7-9 pt, marks and lines at the published figure's printed sizes (x0.672).
# Both files of the figure read SZ when they draw (zscale_tradeoff.py too); main() fills it from one preset.
SUBMITTED = dict(tick=TICK, key=KEY, label=LABEL, letter=LETTER, title=LABEL + 1, rowtitle=LABEL + 1, sup=12, ref=KEY - .5,
                 key2=KEY + .5, ms=MS, rim=1.5, mew=1.0, lw_law=1.6, lw_v=1.3, lw_hair=.6, lw_sep=1.0, lw_stair=2.6,
                 lw_halo=5.4, clear_rim=.75, clear_line=.65, ticklen=2.5, cb_ticklen=2, ms_var=5.6, mew_var=.8, ms_cost=3.0,
                 ms_worth=4.6, mew_worth=.6, lw_curve=1.6, ink={})
PRINT_V2 = dict(tick=7, key=7, label=8, letter=9, title=8, rowtitle=8.5, sup=9, ref=7, key2=7.5, ms=2.8, rim=1.0, mew=.67,
                lw_law=1.1, lw_v=.9, lw_hair=.4, lw_sep=.35, lw_stair=1.75, lw_halo=3.6, clear_rim=.5, clear_line=.45,
                ticklen=2, cb_ticklen=1.5, ms_var=3.8, mew_var=.54, ms_cost=2.0, ms_worth=3.1, mew_worth=.4, lw_curve=1.1,
                ink={"#2a78d6": "#2874d0", "#1baf7a": "#15855d"},   # text steps of BLUE / GREEN, >= 4.6:1 on white
                v2=True)                                           # 12-20 polish (V2): sentence case, leading zeros, ...
# 12-21 (V4): (a) and (b) as one pair, (d) (the old (e)) with small see-through dots (ms_e, alpha_e: no white rim, so the
# beeswarm keeps only half the law's width clear, clear_line_e) and each row's trend (lw_trend; trend_s0: the logistic's
# least width in decades of lambda, see trend())
PRINT = dict(PRINT_V2, v4=True, ms_e=2.4, alpha_e=.7, clear_line_e=.5, lw_trend=1.2, trend_s0=.02,
             # 12-21 later (John: "put the ylabels closer to the panels in a, b and d", "the cbar label closer to the
             # cbar"; then: "I meant removing some ticks so the label can be right next to the panel", as in Fig. 23):
             # (a), (b), (d) with y tick labels at their ends only and the label pulled in next to the axis (pull_label,
             # pull_pt beyond the tick marks), the colour bar's label likewise between its tick labels; the d_E labels
             # of (c), (e) 2 pt from their tick labels (lpad; a label pull_label cannot fit keeps its lpad)
             lpad=dict(var=-1.4, worth=-.3, acc=0, de=0, cb=-.6), cb_tickpad=2, pull_pt=1.2,
             # John: "why are some of the white lines thicker than others": the 0.35 pt seed separators are a pixel or
             # less on screen, so each one lands differently on the pixel grid (some crisp, some spread over two pixels,
             # 217 +- 31 brightness at 220 dpi); at 0.5 pt they render alike (250 +- 9); in print all were even
             lw_sep=.5,
             # "I think we can remove the chance line here": (d) without it (no_chance). The trend (John 12-21: "Yes I like
             # this [the monotone spline] ... work on the colors and style to make it aesthetic and clear. I think the fit
             # can go back above the data"): a deeper shade of the row colour, solid, over the dots with a white hairline
             # each side; its 95% bootstrap band a light tint of the row colour under the dots
             trend_style=dict(color="deep", lw=.9, ls=(0, (3.5, 2)), z=5, halo=0), no_chance=True,   # John 12-21 later:
             # "let's see how the fit curve looks as a thin dashed line (on top of the data)" (was solid, 1.1 pt, white edge)
             band_style=dict(color="mark", alpha=.18, z=3.8),
             trend_fit="mono", trend_band="bootstrap",   # (or "logistic", "spline", "gp": see trend())
             # John 12-21 later: "split panel a into an a and b again (bringing b's ylabel and ticks back) and make the no
             # transfer region this red [the Trivial field's] in new panel b, and current d (to become e) this red. Then the
             # light gray for the transfer region ... (to be c). Also in the worth knowing panel, let's make Optimal - Trivial
             # the title and try to fit the actual math into the ylabel ... replace the individual dots with like a mean
             # +- SEM": A(l) = goal accuracy of exact inference with likelihood l (l_z = P_z(o = 1 | r) in the paper),
             # Trivial uses its average over z
             pair_a=False, no_red=True, worth_grey=True, worth_means=True,
             # John 12-21 later: "for panel b maybe 'Var(z) sets data needed'", error bars that show (worth_err, ms_mean),
             # the regions of (c) named, red in (d), the row tint right of the law in (e), (e)'s runs filled / hollow
             worth_err="sd", ms_mean=2.0, worth_regions=True, no_red_d=False, tint_e=True, hollow_e=True, mew_e=.5,
             alpha_ring=1, z_ring=5.5, no_red_e=False, worth_bars_only=True, worth_key=True,
             titles=(r"$d_E$ sets Var$(z)$", r"Var$(z)$ sets data needed", r"$A$(Optimal) $-$ $A$(Trivial)"),   # John
             # 12-21 later: "Maybe a better title would be Optimal acc. - Trivial acc., or A(Optimal) - A(Trivial) like in
             # the ylabel?" (it names the y label's two terms); the regions keep "transfer" again, so that "Trivial"
             # there is not read as the title's A(Trivial) (worth_region_names ("Trivial", "Non-trivial") for the short ones)

             worth_ylab=r"$A(\ell_z) - A(\mathbb{E}_z[\ell_z])$",
             # John 12-21 later: "the line to show the full possible range, and then ... some kind of bounding region to
             # indicate the range that we actually use": (c)'s tested worlds as one box per task (zscale_tradeoff
             # panel_worth), in place of the per-world bars (worth_means)
             worth_box_w=2.2, worth_box_alpha=(.22, 1), worth_box_lw=.8, worth_box_label="Tested",
             worth_key_h=1.0,   # (the green box light, the scaled task's bar solid: one value; the key's sample as drawn)
             # John 12-21 later: "a smoother bounding region that encompasses all of the sampled points like a contour? And
             # we dont need to label 'Simulation', and can we think of a better name than 'tested', this is the space we
             # consider in the plots below": each task's runs enclosed by a rounded hull (zscale_tradeoff rounded_hull), no
             # key, the name under the region (worth_hull_key: as a key instead)
             worth_hull=True, worth_hull_r=1.5, worth_hull_alpha=.22, worth_hull_lw=.8, worth_hull_key=False,
             worth_hull_label="Runs in\n" + r"(d)$\endash$(f)", worth_label_gap=2, worth_label_dx=3,   # (dx: 3.5 pt clear of the curve, 2.5 of its band)
             # John 12-21 later: "in panel e can we draw a dotted horizontal line indicating the threshold used for
             # 'transfer'": at accuracy ACC_CUT, under the runs
             cut_e=True, lw_cut=.6,
             # John 12-21 later: "try to get panel b's points to look as clear as panel e's points" (zscale_tradeoff
             # panel_cost4: (e)'s sizes and drawing order)
             clear_b=True, alpha_b=1.0,   # (solid: a cell's seeds share one position, so see-through dots darkened
             # with the number of seeds in the cell)
             # John 12-21 later: "for panel c's black curve (that is also simulation) can you also draw it in this
             # bounding box region?": the curve the mean of 10 simulated worlds, a band their range (zscale_tradeoff)
             worth_band=True, worth_band_alpha=.2,
             # John 12-21 later: "what is the training set size of d-f runs bounding region? Shouldnt we be doing the
             # calculation of the full curve in the same way?": the curve at every |S| of (d)-(f), 5 worlds each
             worth_band_file="zscale_gap_sizes.json", worth_band_z=1.4,
             # John 12-21 later: "If we simulated them in the same way, shouldn't the variance be the same?": the runs'
             # region their range at each tested Var(z), joined between neighbours (zscale_tradeoff ribbon_outline)
             worth_hull_shape="ribbon",
             # John 12-22: "in panel b can we please make the scatters larger like in panel a? And in panel e, can we
             # remove the fitted line, make the scatters alpha = 1, and make the fit fill a bit stronger"
             ms_b=PRINT_V2["ms_var"], mew_b=PRINT_V2["mew_var"], trend_line=False)
PRINT["band_style"] = dict(PRINT["band_style"], alpha=.30)                  # (was .18)
PRINT["alpha_e"] = 1.0                                                       # (was .7)
# John 12-22 (of (c): "These are great" for the mean +- SD, fills only version, then "can we try to shift the red so
# that it doesnt overlap with the gray curve?"): the simulation and the runs with the same design, each as a mean +- SD
# fill, no lines; the scaled task's runs a see-through bar at 1/30; the regions clear of the fills
PRINT.update(worth_compare="sd", worth_curve_line=False, cmp_lines=False, cmp_bar_alpha=.6, worth_regions_clear=True)
# John 12-22: "put panel c's ylabel as the title, and then we can make [the y label] something like Diff. accuracy
# ... simple and most canonical. Also if we could recover the style of the green region"
PRINT.update(titles=PRINT["titles"][:2] + (r"$A(\ell_z) - A(\mathbb{E}_z[\ell_z])$",), worth_ylab=r"$\Delta$ Accuracy",
             cmp_outline=True, cmp_hull_r=.8, cmp_pill_r=1.1)
# John 12-22: "remove the gray within the region covered by the green. And also maybe we can fit Acc() into the title
# in place of A()"
PRINT.update(cmp_outline_opaque=True,
             titles=PRINT["titles"][:2] + (r"$\mathrm{Acc}(\ell_z) - \mathrm{Acc}(\mathbb{E}_z[\ell_z])$",))
# John 12-22: "let's remove the 'Runs in' and turn the gray fill into a black fill? Also can we ylim panel e by .75
# like in panel c?"
PRINT.update(worth_hull_label=None, worth_band_alpha=1.0, ylim_e=(0, .75), law_above_e=True)
# John 12-22: "In panel b lets remove the 'transfer' 'no transfer', and the red/grey? Also the transfer no transfer
# legend ... could maybe be moved into the figure title? Also maybe we should give a bit more room between the rows"
PRINT.update(cost_regions=False, key_in_title=True, sgap_add=.04, gapr_add=.14)   # (John 12-22 later: "move the middle
# row a bit up": 0.06 in from above it to below it, the page as tall)
# John 12-22 later: "Maybe lets title panel b: Var(z) sets the transfer law? ... split panel f's cbar into 2"
PRINT.update(cb_split=True, titles=(PRINT["titles"][0], r"Var$(z)$ sets the transfer law", PRINT["titles"][2]))
# John 12-22 later: "panel c's xlim should match the ylim of panel a and b?": Var(z) from 1e-3 to 0.3 (zscale_tradeoff
# V0_A4, V1_A4), every decade labelled; "Trivial transfer" moved in from 2e-5
PRINT.update(worth_xlim=(1e-3, .3), worth_xticks=([1e-3, 1e-2, 1e-1], [r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"]),
             worth_trivial_at=(1.25e-3, .66))
# John 12-22 later: "For panel b, lets remove 'Law' and put the remainder at the top right of the curve, or maybe below
# it ... maybe panel b's title should be Var(z) mediates transfer?"
PRINT.update(cost_law_label=r"$\sinh(x)/x$", cost_law_at=(950, .19, "right"),
             titles=(PRINT["titles"][0], r"Var$(z)$ mediates transfer", PRINT["titles"][2]))
# John 12-22 later: "Let's try going to 1e-5 for the entire top row? Also i think we should put the sinh(x)/x back on
# the bottom. And in panel e can we put a legend for 'Law' and 'Threshold' ... the Transfer / Failure [key] ... on the
# right of the x = ... bit"
PRINT.update(var_range=(1e-5, .3), var_dmax=1e5,
             var_ticks=([1e-5, 1e-4, 1e-3, 1e-2, 1e-1], [r"$10^{-5}$", "", "", "", r"$10^{-1}$"]),
             worth_xlim=(1e-5, .3), worth_xticks=([1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
                                                 [r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"]),
             worth_trivial_at=(2e-5, .6), cost_law_at=(1.35, 3e-5, "left"), e_legend=True, key_in_title="after",
             var_label_d=(2e3, 3e3))
# John 12-22 later: "in panel e maybe let's put 'Law' above the panel like it is in d and f? and we can explain the
# threshold just in the caption": the row titles 0.09 in higher for it, the gaps trimmed to keep the page
PRINT.update(e_legend=False, law_e_top=True, rt_add=.09, sgap_add=0, gapr_add=.05)
PRINT.update(var_label_above=True)          # (John 12-22: "let's put the unscaled label above the line?")
PRINT.update(col_gap_add=.08)              # (John 12-22: "increase the space between columns a bit")
# John 12-22 later: "remove the empty space on the figure's left and right ... put the cbar's 0.8 and 0.1 above / below
# the cbar ... make panels a-e a little wider, so they match the width of panel f (including cbar) ... put the [d_E]
# label above the column of yticks ... with panel e i think we can ylim at chance [the lowest run is 0.079: from 0.07,
# its first tick at chance] ... panel c ... remove 'Trivial transfer' ... remove the red ... bring the gray back in
# panel b"
PRINT.update(margin_l=.295, margin_r=.15, col_match_f=True,   # (2 pt of white each side of the outermost ink)
             cb_ends_out=True, de_label_above=True,
             ylim_e=(.07, .75), yticks_e=([.1, .75], ["0.1", "0.75"]), worth_red=False,
             worth_region_names=("", "Non-trivial\ntransfer"), cost_grey=True)
SZ = dict(SUBMITTED)
PUBLISHED = os.path.join(LOGS, "zscale_theory_published.json")   # the published figure's values (light file, README.md)


def V2(new, old):
    """12-20 camera-ready polish: new in the print preset (SZ["v2"]), old as published (--submitted stays exact)"""
    return new if SZ.get("v2") else old


def tcol(c):
    """text in a row colour: its darker step when drawn for print (the colour itself as published)"""
    return SZ["ink"].get(c, c)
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


def load_published(path=PUBLISHED, min_s=MIN_S):
    """the published figure's runs from PUBLISHED (zscale_theory_published.json): one row per run in the order the
    original read the logs, with the values the figure plots (the plug-in's accuracy, the run's Var(z) and Joint - z-blind
    gap); all final. The transfer score n is not among them (--metric n needs --logs)"""
    P = json.load(open(path))
    rows = []
    for src, arm, d, S, seed, acc, gap, vz in P["runs"]:
        if S < min_s:
            continue
        var = 1 / 30 if arm == "env" or d == 30 else 1 / d
        M = S - S // 10
        rows.append(dict(arm=arm, d=d, S=S, seed=seed, ep=zp.EPISODES, n=None, acc=acc, joint=None, M=M, var=var,
                         lam=M / need(d, var), lam0=M / (C0 * d), final=True, vz=vz, gap=gap, source=src))
    return prep(rows, "acc"), P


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


def dot(ax, x, y, r, col, ms=None, z=4):
    """filled = transfer, hollow = no transfer, in the row's colour (d_E 30 too: John 11-15); faded if still training.
    John 11-15 23:20 ET: "let's remove the red" (runs off the law were red)"""
    ms = SZ["ms"] if ms is None else ms
    ax.plot(x, y, "o", ms=ms + SZ["rim"], mfc=SURFACE, mec=SURFACE, mew=0, zorder=z - .2, clip_on=False)      # white rim
    ax.plot(x, y, "o", ms=ms, mfc=col if r["tr"] else SURFACE, mec=col, mew=SZ["mew"], alpha=1 if r["final"] else .45,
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
    if SZ.get("no_red_d"):                                   # John 12-21: "let's try adding the red to panel d as well"
                                                             # (then: "let's remove the red from panels d and e")
        ax.fill_betweenx(ds, L0, np.minimum(P, L1), color=RED, alpha=.13, lw=0, zorder=0)
    ax.plot(P, ds, color=col, lw=SZ["lw_law"], zorder=2)
    # John 11-15: the key goes into the panels: the law is named just above where it leaves the panel's top edge (23:20 ET:
    # "let's remove ... 'law if....'": no dashed scaled line in the unscaled row)
    top, above = need(D1, 1 / 30 if arm == "env" else 1 / D1), ax.get_xaxis_transform()
    ax.text(top, 1.015, V2("Law", "law"), transform=above, ha="center", va="bottom", fontsize=SZ["key"], color=tcol(col), clip_on=False)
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
        rad = 0 if k == 1 else (.62 if k == 2 else .45 if k <= 4 else .85) * SZ["ms"] * pt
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
    g = dict(ls="none", marker="o", ms=SZ["ms"], mew=SZ["mew"])
    handles = [Line2D([], [], color=INK2, **g), Line2D([], [], color=INK2, mfc=SURFACE, **g)]
    labels = ["Transfer", "Failure"]
    if not all(r["final"] for r in rows):
        handles.append(Line2D([], [], color=INK2, alpha=.45, **g))
        labels.append("still training")
    return handles, labels


def beeswarm(a, xs, ys, near=1.12, dodge=1.0, order=None, ms=None, clear=None):
    """x positions with overlapping markers spread sideways in display space, never across (or within x near of) x = 1.
    11-16 (John: "aren't the blue dots showing more false negatives than the heatmaps and vice versa for the green dots?"):
    a marker within its own width of the line straddled it (scaled d_E 90 |S| 250, lambda .95, ten failures; original
    d_E 90 |S| 125, lambda 1.11, ten transfers), so it is moved just clear of the line on its own side (at most ~2 pt, a
    tenth in lambda), and no sideways step may bring a marker back within that distance. order (12-17): the order in which
    the markers are placed (the published figure's, PUBLISHED's beeswarm_order); None: the original's argsort, whose order
    of equal lambdas depends on the machine's sort"""
    pt = a.figure.dpi / 72
    P = a.transData.transform(np.column_stack([xs, ys])) / pt
    one = a.transData.transform([[1, 0]])[0, 0] / pt
    MS_ = SZ["ms"] if ms is None else ms
    if clear is None:
        clear = .5 * MS_ + SZ["clear_rim"] + SZ["clear_line"]    # marker radius + white rim + half the line's width (pt)
    P[:, 0] = np.where(np.abs(P[:, 0] - one) < clear, one + np.where(np.asarray(xs) >= 1, clear, -clear), P[:, 0])
    out, placed = P[:, 0].copy(), []
    step = .5 * MS_
    for i in (np.argsort(-np.abs(np.log(xs))) if order is None else order):
        x0, y0 = P[i]
        close = 1 / near < xs[i] < near
        x = x0
        for k in ([0] if close else [0, 1, -1, 2, -2]):
            if abs(k) * step > dodge * MS_:
                continue
            cand = x0 + k * step
            if (cand - one) * (x0 - one) <= 0 or abs(cand - one) < clear:
                continue
            if all(np.hypot(cand - px, y0 - py) >= .9 * MS_ for px, py in placed):
                x = cand
                break
        out[i] = x
        placed.append((x, y0))
    return a.transData.inverted().transform(np.column_stack([out * pt, P[:, 1] * pt]))[:, 0]


def collapse(ax, rows, xlim, ylim, col, metric="n", order=None):
    """(b, e): transfer n against partners available / needed; the law's line at 1"""
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    if SZ.get("no_red_e", SZ.get("no_red")):                 # John 12-21: the no-transfer side "this red", as in (b)
        ax.axvspan(xlim[0], 1, color=RED, alpha=.13, lw=0, zorder=0)    # (then: "let's remove the red from panels d and e")
    elif not SZ.get("tint_e"):
        ax.axvspan(xlim[0], 1, color=SHADE, lw=0, zorder=0)
    if SZ.get("tint_e"):                                     # John 12-21 later: "panel e can have the blue / green on the
        ax.axvspan(1, xlim[1], color=col, alpha=.10, lw=0, zorder=0)                     # right of the law", as (d)
    ax.axvline(1, color=INK, lw=SZ["lw_v"], zorder=1)
    # (the transfer cut n = 0.2 is in the caption, not drawn: John 11-15)
    if SZ.get("cut_e") and metric != "n":          # John 12-21 later: "a dotted horizontal line indicating the threshold
        ax.axhline(ACC_CUT, color=INK2, lw=SZ["lw_cut"], ls=(0, (1, 1.6)), zorder=1.2)       # used for 'transfer'"
    if metric == "n":
        refs = ((0, r"ignores $z$"), (1, "Joint Bayes"))                   # what n measures (John 11-15: "what is n?")
    else:                                                                    # raw accuracy: chance only (John 11-15: "we
        refs = ((.1, V2("Chance", "chance")),)                                             # also dont need to indicate joint bayes")
    for y, label in refs if not SZ.get("no_chance") else ():
        ax.axhline(y, color=HAIR, lw=SZ["lw_hair"], zorder=0)
        ax.text(.99, y + .012 * (ylim[1] - ylim[0]), label, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
                fontsize=SZ["ref"], color=INK2)
    lam = np.array([r["lam"] for r in rows])
    if SZ.get("v4"):              # 12-21 (John: "I like what you did to the dots in panel e"): small dots, no white rim,
        ms, ys = SZ["ms_e"], np.array([r["y"] for r in rows])              # see-through where they crowd
        xs = beeswarm(ax, lam, ys, order=order, ms=ms, clear=.5 * ms + SZ["clear_line_e"])
        assert not np.any((xs >= 1) != (lam >= 1)), "a dodge crossed the line"
        if SZ.get("hollow_e"):          # John 12-21 later: "style the points by whether they transfer (filled) or not
            tr = np.array([bool(r["tr"]) for r in rows])                                                  # (hollow)", as (d)
            ax.scatter(xs[tr], ys[tr], s=ms ** 2, c=col, lw=0, alpha=SZ["alpha_e"], zorder=4)
            # John 12-21 later: "why are some failed datapoints marked as transferring": none is (every run under 0.3 is
            # hollow); packed rings at chance, with the dashed fit running through them, read as filled. So: white inside,
            # drawn over the fit
            # John 12-21 later: "first rendering the hollow parts above everything else and then only the outlines
            # afterwards, so that hollow will always look hollow": the hollow parts above everything else, i.e. every
            # outline first, then every ring's white inside (to the stroke's inner edge) over them all, so that no
            # outline crosses a ring's inside. (Insides first and outlines over them all made packed rings solid blobs:
            # deliverables/caps_round/zscale_e_rings_three_orders.png)
            mew = SZ["mew_e"]
            ax.scatter(xs[~tr], ys[~tr], s=(ms - mew) ** 2, facecolors="none", edgecolors=col, linewidths=mew,
                       alpha=SZ["alpha_ring"], zorder=SZ.get("z_ring", 4))
            ax.scatter(xs[~tr], ys[~tr], s=(ms - 2 * mew) ** 2, facecolors=SURFACE, edgecolors="none", linewidths=0,
                       zorder=SZ.get("z_ring", 4) + .01)
        else:
            ax.scatter(xs, ys, s=ms ** 2, c=col, lw=0, alpha=[SZ["alpha_e"] * (1 if r["final"] else .45) for r in rows],
                       zorder=4)
        trend(ax, lam, ys, col)
    else:
        xs = beeswarm(ax, lam, np.array([r["y"] for r in rows]), order=order)
        assert not np.any((xs >= 1) != (lam >= 1)), "a dodge crossed the line"
    for r, x in zip(rows if not SZ.get("v4") else [], xs):   # raw values in the row's colour; only column 1 is classified
        ax.plot(x, r["y"], "o", ms=SZ["ms"] + SZ["rim"], mfc=SURFACE, mec=SURFACE, mew=0, zorder=3.8)
        ax.plot(x, r["y"], "o", ms=SZ["ms"], mfc=col, mec=col, mew=SZ["mew"], alpha=1 if r["final"] else .45, zorder=4)
    if SZ.get("law_e_top"):              # (John 12-22 later: "in panel e maybe let's put 'Law' above the panel like it
        # is in d and f? and we can explain the threshold just in the caption")
        ax.text(1, 1.015, "Law", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=SZ["key"],
                color=INK, clip_on=False)
    elif SZ.get("e_legend"):             # (John 12-22: "in panel e can we put a legend for 'Law' and 'Threshold'
        pass                             # with the solid and dashed lines?": the legend in main, no label here)
    elif SZ.get("law_above_e"):          # (with ylim_e at .75 the label would sit on the transfers right of the line,
        # and above the panel on the row title: so left of the line, where no run reaches above 0.3)
        ax.text(1 / 1.08, .97, "Law", transform=ax.get_xaxis_transform(), ha="right", va="top", fontsize=SZ["key"],
                color=INK)
    else:
        ax.text(1.08, .97, V2("Law", "law"), transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=SZ["key"],
                color=INK)
    ax.set_xticks([.03, .1, .3, 1, 3, 10], V2(["0.03", "0.1", "0.3", "1", "3", "10"], [".03", ".1", ".3", "1", "3", "10"]))
    ax.set_xticks([], minor=True)
    if metric == "n":
        ax.set_yticks([0, .5, 1], ["0", "0.5", "1"])
    elif SZ.get("v4"):                                       # 12-21: the ends only, the label pulled in between them
        ax.set_yticks(*SZ.get("yticks_e", ([0, .75], ["0", "0.75"])))
    else:
        ax.set_yticks([0, .25, .5, .75], ["0", "0.25", "0.5", "0.75"])


def trend(ax, lam, y, col):
    """(d), V4 (John 12-21: "fit some sort of curve on them to show the average trend"): each row's trend against
    log10(lambda), drawn from its smallest to its largest lambda in trend_style (John: "I also dont want the fit covering the
    data ... Maybe a thin dotted black curve?": thin, dotted, black, under the dots). trend_fit:
    "spline" (John: "there should be some smooth function that doesn't force the binary splitting that we claim to see ...
    something in the middle"): a cubic smoothing spline through the runs (scipy's make_smoothing_spline on the cell
    means, each weighted by its runs: the same least squares as on every run, since a cell's runs share lambda), its
    roughness penalty chosen by generalized cross-validation, so no shape is assumed and the data set how wiggly it is;
    "gp" (John 12-21: "this looks the best to me because it also gives us some error bars"): Gaussian-process regression
    on the cell means (a cell's runs share lambda), each with its own squared standard error as known noise (a single-seed
    cell: the pooled within-cell variance), plus a learned scatter between cells; kernel: an amplitude times a Matern 3/2
    (curves once differentiable), all fitted by maximizing the marginal likelihood (sklearn, 10 restarts, random_state 0).
    (One noise level for every run, the plain GP, takes its size from the threshold, where runs split between ~0.1 and
    ~0.65, and so drew a band to 0.45 over runs that all sit at 0.10, and predicted left-out cells worst, 0.041 unscaled.)
    Drawn: its mean, and under the dots the 95% band of that mean (not of single runs);
    "mono" (John 12-21: "I also liked how the other functions were not so dependent on the data at a specific point of the
    x-axis ... any way to get that advantage while still trying to be as canonical as possible?"): a monotone P-spline,
    the nonparametric dose-response model (isotonic regression is its unsmoothed case): cubic B-splines on 40 equal
    segments, least squares on every run plus a penalty on the coefficients' second differences, under one constraint,
    that the curve never falls (non-decreasing coefficients); the penalty by leave-one-cell-out cross-validation. Each
    stretch of lambda shapes its own part of the curve, as in the spline and the GP, and the constraint removes their dip
    below chance and their overshoot at the jump. Left-out cells: 0.022 / 0.022 (scaled / unscaled row; the penalty chosen
    inside each fold); halfway at lambda 1.078 [0.980-1.304] and 1.123 [1.015-1.255] (1000 cell bootstraps);
    "logistic" (drawn; the canonical model for a score that switches from a floor to a ceiling as a control variable
    crosses a threshold: psychometric, dose-response and data-collapse curves; its two free parameters measure what (d)
    claims, where the rise is, m, and how sharp, s; trend_band "bootstrap": its 95% band from refits to 1000 resamplings
    of the cells, narrow where the runs agree, wide at the rise; midpoints 1.054 [0.999-1.339] scaled, 1.128
    [0.961-1.256] unscaled, both including the law's 1): lo + (hi - lo) / (1 + exp(-(log10(lambda) - m) / s)), m and s free (the scaled row's runs leave
    lambda 0.95-1.14 empty, so there its width is held at >= trend_s0 decades). The spline rings at the jump (the scaled
    row's dips to 0.057 just below the law, under its runs at chance) and wiggles on the plateaus; the logistic shows the
    same rise without those artefacts and predicts left-out cells as well or better.
    Checks (deliverables/caps_round/zscale_trend_fits_compared.png): leaving out one cell of runs at a time, the mean
    squared error on the left-out cell is 0.025 / 0.022 (scaled / unscaled row) for the spline, 0.018 / 0.023 for the
    logistic, 0.023-0.048 for Gaussian processes (RBF, Matern 3/2 and 1/2 kernels, hyperparameters by marginal
    likelihood), 0.043 / 0.029 for the best polynomial of degree 1-9, 0.081 / 0.074 for a constant; the spline and the
    Gaussian processes cross halfway at lambda 1.07-1.10, rising from ~0.95 to ~1.3 (10-90%): the jump is in the data"""
    import matplotlib
    import matplotlib.patheffects as pe
    x = np.log10(lam)
    g = np.linspace(x.min(), x.max(), 600)
    band = None
    if SZ.get("trend_fit", "logistic") == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        ux = np.unique(x)
        n = np.array([(x == u).sum() for u in ux])
        m = np.array([y[x == u].mean() for u in ux])
        v = np.array([y[x == u].var(ddof=1) if k > 1 else 0. for u, k in zip(ux, n)])
        pooled = ((n - 1) * v).sum() / max((n - 1).sum(), 1)
        se2 = np.where(n > 1, v / n, pooled)
        m0 = np.average(m, weights=n)
        gp = GaussianProcessRegressor(ConstantKernel(.05, (1e-4, 10)) * Matern(.3, (1e-3, 10), nu=1.5)
                                      + WhiteKernel(1e-3, (1e-6, 1)), alpha=se2 + 1e-8, normalize_y=False,
                                      n_restarts_optimizer=10, random_state=0).fit(ux[:, None], m - m0)
        curve, sd = gp.predict(g[:, None], return_std=True)
        curve = curve + m0
        sdf = np.sqrt(np.maximum(sd ** 2 - gp.kernel_.k2.noise_level, 0))      # the mean's band: less the cells' scatter
        band = curve - 1.96 * sdf, curve + 1.96 * sdf
        lo, hi = curve[g < np.log10(.8)].mean(), curve[g > np.log10(1.5)].mean()
        at = lambda f: 10 ** g[np.argmax(curve >= lo + f * (hi - lo))]
        print(f"  trend ({'scaled' if col == BLUE else 'unscaled'} row): Gaussian process {gp.kernel_}; mean from {lo:.3f} to "
              f"{hi:.3f}, halfway at lambda {at(.5):.3f}, 10-90% from {at(.1):.3f} to {at(.9):.3f}; band half-width "
              f"{1.96 * sdf.min():.3f}-{1.96 * sdf.max():.3f}")
    elif SZ.get("trend_fit", "logistic") == "mono":       # John 12-21: local like the spline and the GP, as canonical as can be
        from scipy.interpolate import BSpline
        from scipy.optimize import lsq_linear
        DEG, NSEG = 3, 40                                  # cubic B-splines on 40 equal segments of the row's log10(lambda)
        t = (x.min() - 1e-6) + (x.max() - x.min() + 2e-6) / NSEG * np.arange(-DEG, NSEG + DEG + 1)
        def mono(xx, yy, a):                               # non-decreasing coefficients <=> increments >= 0 (cumulative sums)
            B = BSpline.design_matrix(xx, t, DEG).toarray()
            nb = B.shape[1]
            L, D2 = np.tril(np.ones((nb, nb))), np.diff(np.eye(nb), 2, axis=0)
            sol = lsq_linear(np.vstack([B @ L, np.sqrt(a) * (D2 @ L)]), np.r_[yy, np.zeros(nb - 2)],
                             bounds=(np.r_[-np.inf, np.zeros(nb - 1)], np.full(nb, np.inf)), method="bvls").x
            return BSpline(t, L @ sol, DEG)
        groups = [np.flatnonzero(x == u) for u in np.unique(x)]
        def cv(a):                                         # leave one cell out (its runs share lambda)
            err = []
            for c in range(len(groups)):
                tr = np.concatenate([gr for k, gr in enumerate(groups) if k != c])
                err += list((mono(x[tr], y[tr], a)(x[groups[c]]) - y[groups[c]]) ** 2)
            return np.mean(err)
        alphas = np.logspace(-4, 2, 13)
        alpha = alphas[int(np.argmin([cv(a) for a in alphas]))]
        curve = mono(x, y, alpha)(g)
        half = lambda c: 10 ** g[np.argmax(c >= .5 * (c[g < np.log10(.8)].mean() + c[g > np.log10(1.5)].mean()))]
        ci = ""
        if SZ.get("trend_band") == "bootstrap":
            rng, fits, mids = np.random.default_rng(0), [], []
            for _ in range(1000):                          # resample cells with replacement, refit at the chosen penalty
                idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                fits.append(mono(x[idx], y[idx], alpha)(g)); mids.append(half(fits[-1]))
            band = tuple(np.percentile(fits, [2.5, 97.5], axis=0))
            ci = f" (95% CI {np.percentile(mids, 2.5):.3f}-{np.percentile(mids, 97.5):.3f}, 1000 cell bootstraps)"
        print(f"  trend ({'scaled' if col == BLUE else 'unscaled'} row): monotone P-spline, penalty {alpha:.3g} (leave-one-cell-out "
              f"CV), from {curve.min():.3f} to {curve.max():.3f}, halfway at lambda {half(curve):.3f}{ci}")
    elif SZ.get("trend_fit", "logistic") == "spline":
        from scipy.interpolate import make_smoothing_spline
        ux = np.unique(x)
        m = np.array([y[x == u].mean() for u in ux])
        fit = make_smoothing_spline(ux, m, w=np.array([(x == u).sum() for u in ux], float))    # lam=None: GCV
        curve = fit(g)
        lo, hi = curve[g < np.log10(.8)].mean(), curve[g > np.log10(1.5)].mean()
        at = lambda f: 10 ** g[np.argmax(curve >= lo + f * (hi - lo))]
        print(f"  trend ({'scaled' if col == BLUE else 'unscaled'} row): smoothing spline (GCV) from {lo:.3f} to {hi:.3f}, "
              f"halfway at lambda {at(.5):.3f}, 10-90% from {at(.1):.3f} to {at(.9):.3f}; lowest {curve.min():.3f}")
    else:
        from scipy.optimize import curve_fit
        f = lambda x, lo, hi, m, s: lo + (hi - lo) / (1 + np.exp(-(x - m) / s))
        p, _ = curve_fit(f, x, y, p0=[.1, .65, 0, .05], bounds=([0, 0, -1, SZ["trend_s0"]], [1, 1, 1, 2]))
        curve = f(g, *p)
        ci = ""
        if SZ.get("trend_band") == "bootstrap":        # John 12-21 ("it also gives us some error bars"): the canonical band
            rng, groups, fits, mids = np.random.default_rng(0), [np.flatnonzero(x == u) for u in np.unique(x)], [], []
            for _ in range(1000):                       # resample cells (a cell's runs share lambda) with replacement, refit
                idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
                q, _ = curve_fit(f, x[idx], y[idx], p0=[.1, .65, 0, .05], bounds=([0, 0, -1, SZ["trend_s0"]], [1, 1, 1, 2]))
                fits.append(f(g, *q)); mids.append(10 ** q[2])
            band = tuple(np.percentile(fits, [2.5, 97.5], axis=0))
            ci = f" (95% CI {np.percentile(mids, 2.5):.3f}-{np.percentile(mids, 97.5):.3f}, 1000 cell bootstraps)"
        print(f"  trend ({'scaled' if col == BLUE else 'unscaled'} row): logistic from {p[0]:.3f} to {p[1]:.3f}, midpoint "
              f"lambda {10 ** p[2]:.3f}{ci}, width {p[3]:.3f} decades")
    st = SZ.get("trend_style") or dict(color="row", lw=SZ["lw_trend"], ls="-", z=5, halo=1.2)
    shade = lambda c, k: tuple(k * v for v in matplotlib.colors.to_rgb(c))       # the row colour, darkened by k
    pick = lambda name: (INK if name == "ink" else tcol(col) if name == "row" else shade(col, .62) if name == "deep"
                         else col if name == "mark" else name)
    if band is not None:                                     # the band of the trend: its own colour, opacity and layer
        bs = SZ.get("band_style") or dict(color="ink", alpha=SZ.get("band_alpha", .09), z=st["z"] - .05)
        ax.fill_between(10 ** g, *band, color=pick(bs["color"]), alpha=bs["alpha"], lw=0, zorder=bs["z"])
    if SZ.get("trend_line", True):       # (John 12-22: "in panel e, can we remove the fitted line ... and make the fit
        ax.plot(10 ** g, curve, color=pick(st["color"]),                     # fill a bit stronger": the band alone)
                lw=st["lw"], ls=st["ls"], zorder=st["z"], solid_capstyle="round", dash_capstyle="round",
                path_effects=[pe.Stroke(linewidth=st["lw"] + st["halo"], foreground=SURFACE), pe.Normal()] if st["halo"]
                else [])


def pull_label(ax, right=False):
    """12-21 (John: "removing some ticks so the label can be right next to the panel"; Fig. 23's pull_ylabel): the y label
    moved in next to the axis, pull_pt beyond its tick marks, centred on the empty stretch between its tick labels nearest
    the axis' middle; left where it is if it does not fit there. right: a label right of its axis (the colour bar's).
    -> True if moved"""
    fig = ax.figure
    r, lab, k = fig.canvas.get_renderer(), ax.yaxis.label, fig.dpi / 72
    A, L = ax.get_window_extent(r), lab.get_window_extent(r)
    boxes = sorted((b.y0, b.y1) for t in ax.yaxis.get_ticklabels() if t.get_visible() and t.get_text()
                   for b in [t.get_window_extent(r)] if A.y0 - 4 * k <= .5 * (b.y0 + b.y1) <= A.y1 + 4 * k)   # (end ticks'
                                                     # labels sit a little off the axis' ends: math text's descent)
    free, y = [], None                                         # only between tick labels: the label stays among its numbers
    for y0, y1 in boxes:
        if y is not None and y0 > y:
            free.append((y, y0))
        y = y1 if y is None else max(y, y1)
    free = [f for f in free if f[1] - f[0] >= L.height + 2 * SZ["pull_pt"] * k]
    if not free:
        return False
    g0, g1 = min(free, key=lambda f: abs(.5 * (f[0] + f[1]) - .5 * (A.y0 + A.y1)))
    t = ax.yaxis.get_major_ticks()[0]
    tick = (t.tick2line if right else t.tick1line).get_markersize() * k
    x = A.x1 + tick + SZ["pull_pt"] * k if right else A.x0 - tick - SZ["pull_pt"] * k
    ax.yaxis.set_label_coords((x - A.x0) / A.width, (.5 * (g0 + g1) - A.y0) / A.height)
    return True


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
                ax.plot([x0 + q * sw] * 2, [i + pad, i + 1 - pad], color="white", lw=SZ["lw_sep"], zorder=4.5,
                        solid_capstyle="butt")
    xs, ys = [], []
    for i, d in enumerate(dims):
        S0 = first_size(d, 1 / 30 if arm == "env" or d == 30 else 1 / d)
        e = next((ci[S] for S in cols if S >= S0), nc)
        xs += [e, e]
        ys += [i, i + 1]
    ax.plot(xs, ys, color=INK, lw=SZ["lw_stair"], solid_joinstyle="miter", zorder=5, clip_on=False,   # John 11-15: "the
            path_effects=[pe.Stroke(linewidth=SZ["lw_halo"], foreground="white"), pe.Normal()])     # Law in column 3 ...
                                                                                                   # more clear"
    e0 = xs[0]                                                 # the label at the staircase's top end, inside the grid
    ax.text(e0 + (.12 if e0 < nc / 2 else -.12), -.1, V2("Law", "law"), ha="left" if e0 < nc / 2 else "right", va="bottom",
            fontsize=SZ["key2"], color=INK, clip_on=False)
    for p in reds:
        ax.add_patch(p)
    ax.set_yticks(np.arange(nr) + .5, [str(d) for d in dims], fontsize=SZ["tick"])
    for t, d in zip(ax.get_yticklabels(), dims):
        t.set_color(tcol(BLUE if arm == "env" else GREEN))
    ax.tick_params(axis="y", length=0, pad=2)
    # John 11-15: "get rid of L everywhere now, simplify the heatmap xlabels": one row, the training variables
    # |S| - |S| // 10 (test_states = |S| // 10 held out)
    ax.set_xticks(np.arange(nc) + .5, [str(S - S // 10) for S in cols], fontsize=SZ["tick"])
    ax.tick_params(axis="x", length=0, pad=2)
    if table:
        ax.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|$", fontsize=SZ["label"], labelpad=2)
    ax.set_ylabel(r"$d_E$", fontsize=SZ["label"], labelpad=SZ.get("lpad", {}).get("de", 2))


def vector_bar(cb):
    """a colour bar's fill as shapes: one per colour, each from where its colour begins to the bar's end, under all later ones, so that no
    viewer shows seams (matplotlib draws it as a picture; John 12-22: "make sure that everything is high quality")"""
    from matplotlib.collections import PolyCollection
    m = cb.solids
    m.update_scalarmappable()
    q, c = np.asarray(m.get_coordinates()), m.get_facecolor()              # the slices' corners (n + 1, 2, 2), their colours
    m.remove()
    cb.ax.add_collection(PolyCollection([(a[0], a[1], q[-1, 1], q[-1, 0]) for a in q[:-1]], facecolors=c, edgecolors="none"), autolim=False)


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
    ap.add_argument("--submitted", action="store_true",     # 12-17
                    help="the published figure: its sizes and layout (drawn 8.18 in wide) -> zscale_theory_submitted")
    ap.add_argument("--v2", action="store_true",            # 12-21
                    help="the 12-20 polish, before the 12-21 changes (PRINT_V2)")
    ap.add_argument("--logs", action="store_true",          # 12-17
                    help="read the raw logs (main/DATA/.../bayes_gen_zscale, runs/bayes_gen), not PUBLISHED")
    a = ap.parse_args()
    out0 = OUT.replace(".png", "_submitted.png") if a.submitted else OUT
    a.out = a.out or (out0 if a.metric == "acc" else out0.replace(".png", "_n.png"))
    if a.log_de and a.out == out0:
        a.out = out0.replace(".png", "_loglog.png")
    if a.v2 and a.out == out0:
        a.out = out0.replace(".png", "_v2.png")
    SZ.clear()
    SZ.update(SUBMITTED if a.submitted else PRINT_V2 if a.v2 else PRINT)
    if a.logs:
        rows, P = prep(load(min_s=a.min_s), a.metric), None
    else:
        if a.metric == "n":
            sys.exit("--metric n needs the raw logs (--logs): the published values hold the plug-in's accuracy, not n")
        rows, P = load_published(min_s=a.min_s)
        rows = prep(rows, a.metric)
    if a.final_only:
        rows = [r for r in rows if r["final"]]
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    from main.utils import apply_fig_style
    apply_fig_style()
    plt.rcParams.update({"mathtext.fontset": "cm", "text.hinting": "no_hinting"})   # (the layout measures its text with the last: not left to matplotlibrc)

    # layout in inches: columns phase | collapse | heat map (+ one colour bar); rows z scaled | unscaled
    # John 11-15 09:00 ET: "make the figure much wider": 9.6 in (was 5.5); later: "label (a) (b) (c) only the columns";
    # then: "give the top row their x-labels back and add more space between the rows"
    # John 11-16: "remove empty space where you can so that the figure can be rendered larger": the paper scales the figure
    # to its 5.5 in text width, so every inch of width saved enlarges the print (9.6 -> 8.2 in wide: text and markers 17%
    # larger). Panels 2.5 -> 2.1 in (column 1's |S_Training| axis now ends at 1,300, so its cells keep their spacing),
    # gaps and margins cut to what the labels need; vertical: header, titles, x labels and letters closer
    # 12-17 camera-ready: the same layout at the printed width, 5.5 in (gaps and rows sized for 7-9 pt type); the panels
    # take what the gaps leave
    if a.submitted:
        L = .46
        PW, G1, CW, G2, HW, G3, CBW = 2.1, .42, 2.1, .42, 2.1, .08, .08
        W = L + PW + G1 + CW + G2 + HW + G3 + CBW + .42
        HEAD = .32 if a.metric == "acc" else .54             # the law (+ n's formula); the key sits in column 1's gap
        RT, PH, XL, GAPR, LET = .24, 1.5, .4, .04, .2         # row title, panel, x labels, row gap, letters
        # John 11-15: "add the new schematics as a new first row of the main figure": zscale_tradeoff.py's three panels (d_E
        # sets Var(z), what transfer costs, what it is worth) in the same columns; titles, x labels + letters, gap to the
        # data rows
        ST, SXL, SGAP = .26, XL + LET, .06
        KEYX, KEYY, SUPY, LETY, SLETY, RTY, STY = -.04, .19, .06, .05, .05, .45, .45
    else:
        L, G1, G2, G3, CBW, R = .44, .40, .40, .05, .07, .34
        G1 += SZ.get("col_gap_add", 0)     # (John 12-22: "let's just now increase the space between columns a bit":
        G2 += SZ.get("col_gap_add", 0)     # in each gap; the width stays 5.5 in, so the panels give it)
        W = 5.5
        L, R = SZ.get("margin_l", L), SZ.get("margin_r", R)   # (John 12-22: "remove the empty space on the figure's left
        # and right ... make panels a-e a little wider, so they match the width of panel f (including cbar)")
        if SZ.get("col_match_f"):
            PW = CW = (W - L - G1 - G2 - R) / 3
            HW = PW - G3 - CBW
        else:
            PW = CW = HW = (W - L - G1 - G2 - G3 - CBW - R) / 3
        HEAD = .24
        RT, PH, XL, GAPR, LET = .21, 1.0, .32, .04, .19
        ST, SXL, SGAP = .2, XL + LET, .05
        KEYX, KEYY, SUPY, LETY, SLETY, RTY, STY = -.04, .13, .04, .03, .03, .45, .45
        SGAP += SZ.get("sgap_add", 0)      # (John 12-22: "maybe we should give a bit more room between the rows to let
        GAPR += SZ.get("gapr_add", 0)      # them breathe?": in, below the top row and between the two data rows)
        RT += SZ.get("rt_add", 0)          # (John 12-22: "Law" above (e) as in (d), (f): the row titles lifted by
                                           # rt_add to make room for it)
    SCH = 0 if a.no_schematic else ST + PH + SXL + SGAP
    H = HEAD + SCH + 2 * (RT + PH + XL) + GAPR + LET
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    ax_ = lambda x, ytop, w, h: fig.add_axes([x / W, (H - ytop - h) / H, w / W, h / H])
    xp, xc, xh = L, L + PW + G1, L + PW + G1 + CW + G2
    cols = sorted({r["S"] for r in rows})
    lam = np.array([r["lam"] for r in rows])
    ys = np.array([r["y"] for r in rows])
    xlim = (lam.min() / 1.4, lam.max() * 1.4)
    ylim = (ys.min() - .08, max(1, ys.max()) + .1) if a.metric == "n" else SZ.get("ylim_e", (0, .85))   # (John 12-22:
    # "can we ylim panel e by .75 like in panel c?": ylim_e; the highest accuracy is 0.732)
    cmap = matplotlib.colormaps["viridis"]
    # the published figure's placement order in (e) (per row: its runs in the order read), when these are its runs
    orders = (P["beeswarm_order"] if P is not None and a.min_s == P["min_s"] and len(rows) == len(P["runs"]) else {})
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
        collapse(ac, world, xlim, ylim, col, a.metric, order=orders.get(arm))
        heat(ah, rows, arm, cols, cmap, norm, table=True)
        lift = SZ.get("rt_add", 0)
        fig.text(.5, (H - ytop + (RT - lift) * RTY + lift) / H, title, ha="center", va="center", fontsize=SZ["rowtitle"],
                 color=tcol(col), fontweight="bold")
        ap_.set_ylabel(V2(r"$d_E$", r"embedding dimension $d_E$"), fontsize=SZ["label"],   # 12-20: as in (f)
                       labelpad=SZ.get("lpad", {}).get("de", 2))
        ac.set_ylabel(ylab, fontsize=SZ["label"], labelpad=SZ.get("lpad", {}).get("acc", 1))
        for ax in (ap_, ac):
            ax.tick_params(labelsize=SZ["tick"], length=SZ["ticklen"], colors=INK2)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        ap_.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|$", fontsize=SZ["label"], labelpad=1.5)
        ac.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|\,/\,(d_E\,\sinh(x)\,/\,x)$", fontsize=SZ["label"], labelpad=1.5)
        if k == 1:                                               # the column letters, under the bottom row only
            for ax, letter in zip((ap_, ac, ah), "abc" if a.no_schematic else "cde" if SZ.get("pair_a") else "def"):
                p = ax.get_position()
                fig.text((p.x0 + p.x1) / 2, LETY / H, f"({letter})", ha="center", va="bottom", fontsize=SZ["letter"],
                         family="DejaVu Sans")
        axes.append((ap_, ac, ah))
    if SZ.get("e_legend"):                 # (the scaled row's (e), top left: no run there reaches above 0.3)
        from matplotlib.lines import Line2D
        axes[0][1].legend([Line2D([], [], color=INK, lw=SZ["lw_v"]),
                           Line2D([], [], color=INK2, lw=SZ["lw_cut"], ls=(0, (1, 1.6)))], ["Law", "Threshold"],
                          loc="upper left", frameon=False, fontsize=SZ["key"], handlelength=1.0, handletextpad=.3,
                          labelspacing=.25, borderaxespad=.25, borderpad=0)     # (4.6 pt clear of the law line)
    if not a.no_schematic:
        import zscale_tradeoff as zt
        if zt.SZ is not SZ:                                  # (the same dict when this module is imported, not run)
            zt.SZ.clear()
            zt.SZ.update(SZ)                                 # the sizes this figure is drawn at (its own copy of SZ)
        vs, gs, v_triv, logs = zt.gap_data(P)
        ytop = HEAD + ST
        runs = zt.runs_data(final_only=a.final_only,               # John 11-15: "all of the data in all 3"
                            rows=None if P is None else [dict(r) for r in rows])
        if SZ.get("v4") and not SZ.get("pair_a"):   # John 12-21 later: "split panel a into an a and b again": a, b, c in
            sa = [ax_(x, ytop, w, PH) for x, w in ((xp, PW), (xc, CW),
                                                    (xh, HW + G3 + CBW if SZ.get("col_match_f") else HW))]   # (as (f))
            zt.panel_var4(sa[0], runs)
            zt.panel_cost4(sa[1], runs, ylab=True)
            zt.panel_worth(sa[2], vs, gs, runs)
            pulls = list(sa)
            groups = [((ax,), title, letter) for ax, title, letter in zip(sa, SZ["titles"], "abc")]
        elif SZ.get("v4"):       # 12-21: the old (a) and (b) as one pair, (a), on one Var(z) axis, the second without y
            PG = .10             # tick labels, 0.10 in apart (as Fig. 23's pairs); the old (c) is (b)
            pa = (PW + G1 + CW - PG) / 2
            sa = [ax_(xp, ytop, pa, PH), ax_(xp + pa + PG, ytop, pa, PH), ax_(xh, ytop, HW, PH)]
            zt.panel_var4(sa[0], runs)
            zt.panel_cost4(sa[1], runs)
            zt.panel_worth(sa[2], vs, gs, runs)
            pulls = [sa[0], sa[2]]                             # (a)'s Var(z), (b)'s Optimal - Trivial
            groups = (((sa[0], sa[1]), zt.TITLE_A4, "a"), ((sa[2],), zt.TITLES_V2[2], "b"))
        else:
            sa = [ax_(x, ytop, w, PH) for x, w in ((xp, PW), (xc, CW), (xh, HW))]
            zt.panel_var(sa[0], runs)
            zt.panel_cost(sa[1], runs)
            zt.panel_worth(sa[2], vs, gs, runs)
            groups = [((ax,), title, letter) for ax, title, letter in zip(sa, V2(zt.TITLES_V2, zt.TITLES), "abc")]
        for g, title, letter in groups:
            x0, x1 = g[0].get_position().x0, g[-1].get_position().x1
            fig.text((x0 + x1) / 2, (H - HEAD - ST * STY) / H, title, ha="center", va="center", fontsize=SZ["title"],
                     color=INK, fontweight="bold")
            fig.text((x0 + x1) / 2, (H - (ytop + PH + SXL - SLETY)) / H, f"({letter})", ha="center", va="bottom",
                     fontsize=SZ["letter"], family="DejaVu Sans")
    # column 1's key in one line above its top panel, clear of the "law" label at the panel's top edge
    p = axes[0][0].get_position()
    if not SZ.get("key_in_title"):
        fig.legend(*marker_key(rows), loc="lower left", bbox_to_anchor=(p.x0 + KEYX / W, p.y1 + KEYY / H), ncol=5,
                   frameon=False, fontsize=SZ["key"], handletextpad=.25, handlelength=1.0, columnspacing=1.1,
                   borderpad=0, borderaxespad=0)
    # one colour bar for both heat maps (cb_split, John 12-22: "split panel f's cbar into 2": one beside each heat map,
    # its height, ticked at its ends, the label between them)
    top, bot = axes[0][2].get_position(), axes[1][2].get_position()
    spans = ([(p.y0, p.height) for p in (top, bot)] if SZ.get("cb_split") else [(bot.y0, top.y1 - bot.y0)])
    caxes = []
    for y0, h in spans:
        cax = fig.add_axes([top.x1 + G3 / W, y0, CBW / W, h])
        cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), cax=cax)
        vector_bar(cb)
        if SZ.get("cb_split"):
            cb.set_ticks([norm.vmin, norm.vmax], labels=[f"{norm.vmin:g}", f"{norm.vmax:g}"])
        elif a.metric == "n":
            cb.set_ticks([0, .5, 1], labels=["0", "0.5", "1"])
        else:
            cb.set_ticks([.1, .3, .5, .7], labels=["0.1", "0.3", "0.5", "0.7"])
        cb.ax.tick_params(labelsize=SZ["tick"], length=SZ["cb_ticklen"],
                          **({"pad": SZ["cb_tickpad"]} if "cb_tickpad" in SZ else {}))
        cb.outline.set_visible(False)
        cb.set_label(ylab, fontsize=SZ["label"], labelpad=SZ.get("lpad", {}).get("cb", 1))
        if SZ.get("cb_ends_out"):         # (John 12-22: "put the cbar's 0.8 and 0.1 above / below the cbar")
            cb.set_ticks([])
            for yy, v, va, dy in ((1, norm.vmax, "bottom", 1.5), (0, norm.vmin, "top", -1.5)):
                cax.annotate(f"{v:g}", (.5, yy), xycoords="axes fraction", xytext=(0, dy), textcoords="offset points",
                             ha="center", va=va, fontsize=SZ["tick"], color=INK2)
            cb.set_label(ylab, fontsize=SZ["label"], labelpad=SZ.get("cb_labelpad_out", 1.5))
        caxes.append(cax)

    if SZ.get("v4"):                                         # 12-21: labels next to their axes, between the tick labels
        fig.canvas.draw()
        for ax, right in [(ax, False) for ax in (pulls if not a.no_schematic else []) + [ac for _, ac, _ in axes]] + \
                [(c, True) for c in (caxes if not SZ.get("cb_ends_out") else [])]:
            if not pull_label(ax, right):
                print(f"  (label {ax.yaxis.label.get_text()!r} does not fit between its tick labels: left where it was)")
        if SZ.get("de_label_above"):      # (John 12-22: "for d_E columns, do you think we can put the label above the
            # column of yticks?": (d) and (f), the label level, centred over its tick labels, just above the panel)
            r_ = fig.canvas.get_renderer()
            for ax in [ap for ap, _, _ in axes] + [ah for _, _, ah in axes]:
                lab = ax.get_ylabel()
                bbs = [t.get_window_extent(r_) for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
                if not lab or not bbs:
                    continue
                xc_ = (min(b.x0 for b in bbs) + max(b.x1 for b in bbs)) / 2
                ax.set_ylabel("")
                y1 = ax.get_window_extent(r_).y1
                fig.text(xc_ / fig.bbox.width, (y1 + SZ.get("de_above_pt", 1.5) * fig.dpi / 72) / fig.bbox.height, lab,
                         ha="center", va="bottom", fontsize=SZ["label"], color=INK)
    # header: the law, the transfer score, then one key
    # John 11-15 ("where do the magic 8 and 10 come from?"): 8 pi^2 z0^2 = 2 Var(2 pi z) (2 pi: the likelihood is periodic
    # in z with period 1; 2: each likelihood cell multiplies two such sinusoids, one per interaction of the pair, z01 and
    # z10); |S| // 10 = the held-out test variables (CognitiveGridworld test_states default)
    # John 11-15: the training variables (a held-out variable trains only with them: env_generators.py keeps <= 1 test
    # variable per training environment); later: a subscript, and the formula in place of P ("we dont need 'Partners
    # needed' since that is the law")
    # John 11-16: "can you please capitalize "Transfer when" and make this text larger?" (was LABEL + 1)
    if SZ.get("key_in_title"):     # John 12-22: "the transfer no transfer legend ... could maybe be moved into the
        # figure title?": the markers in the sentence, as the key drew them (marker_key)
        from matplotlib.offsetbox import TextArea, DrawingArea, HPacker, AnchoredOffsetbox
        from matplotlib.lines import Line2D
        tp = dict(fontsize=SZ["sup"], color=INK)

        def mark(filled):
            k = SZ["sup"] / SZ["key"]                  # (the key's markers, scaled from its type to the title's)
            da = DrawingArea(SZ["ms"] * k + 1, SZ["sup"] * .6, 0, 0)
            da.add_artist(Line2D([da.width / 2], [SZ["sup"] * .3], ls="none", marker="o", ms=SZ["ms"] * k,
                                 mew=SZ["mew"] * k, color=INK2, mfc=INK2 if filled else SURFACE))
            return da
        if SZ.get("key_in_title") == "after":   # (John 12-22 later: "I meant putting this [the key] on the right of the
            # x = ... bit": the sentence as it was, then the key as it was, in its own type)
            kp = dict(fontsize=SZ["key"], color=INK)

            def kmark(filled):
                da = DrawingArea(SZ["ms"] + 1, SZ["key"] * .6, 0, 0)
                da.add_artist(Line2D([da.width / 2], [SZ["key"] * .3], ls="none", marker="o", ms=SZ["ms"],
                                     mew=SZ["mew"], color=INK2, mfc=INK2 if filled else SURFACE))
                return da
            entry = lambda f, t: HPacker(children=[kmark(f), TextArea(t, textprops=kp)], align="baseline", pad=0,
                                         sep=SZ["key"] * .25)
            parts = [TextArea(r"Transfer when $|\mathcal{S}_{\mathrm{Training}}| > d_E\,\sinh(x)\,/\,x$,   "
                              r"$x = 2\,\mathrm{Var}(2\pi z)$", textprops=tp),
                     HPacker(children=[entry(True, "Transfer"), entry(False, "Failure")], align="baseline", pad=0,
                             sep=SZ["key"] * 1.1)]
            sep = SZ["sup"] * 1.6
        else:
            parts = [TextArea("Transfer", textprops=tp), mark(True),
                     TextArea(r"when $|\mathcal{S}_{\mathrm{Training}}| > d_E\,\sinh(x)\,/\,x$, failure", textprops=tp),
                     mark(False), TextArea(r"otherwise,   $x = 2\,\mathrm{Var}(2\pi z)$", textprops=tp)]
            sep = SZ["sup"] * .33
        fig.add_artist(AnchoredOffsetbox("upper center", child=HPacker(children=parts, align="baseline", pad=0,
                                                                         sep=sep),
                                         bbox_to_anchor=(.5, 1 - SUPY / H), bbox_transform=fig.transFigure,
                                         frameon=False, pad=0, borderpad=0))
    else:
        fig.text(.5, 1 - SUPY / H, r"Transfer when $|\mathcal{S}_{\mathrm{Training}}| > d_E\,\sinh(x)\,/\,x$,   "
                 r"$x = 2\,\mathrm{Var}(2\pi z)$", ha="center", va="top", fontsize=SZ["sup"])
    if a.metric == "n":
        fig.text(.5, 1 - .3 / H, N_FORMULA, ha="center", va="top", fontsize=SZ["label"])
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
    if all(r["n"] is not None for r in rows):                # (the published values carry the accuracy, not n)
        print(f"  {sum(r['n'] >= CUT for r in lo)} of {len(lo)} below the need transfer, {sum(r['n'] >= CUT for r in hi)} "
              f"of {len(hi)} at or above it; control need = 2.63 d_E: "
              f"{sum((r['n'] >= CUT) != (r['lam0'] >= 1) for r in rows)} of {len(rows)} on the wrong side")
    for name, arm in (("z scaled", "env"), ("unscaled", "none")):
        w = [r for r in rows if in_world(r, arm)]
        print(f"  {name} row (with d_E 30): {len(w)} runs, {sum(r['off'] for r in w)} off the law")
    for r in rows:
        if r["off"]:
            print(f"  off the law: {r['arm']} d_E {r['d']} |S| {r['S']} seed {r['seed']}: lambda {r['lam']:.2f}, "
                  + (f"n {r['n']:.3f}" if r["n"] is not None else f"accuracy {r['acc']:.4f}"))


if __name__ == "__main__":
    main()

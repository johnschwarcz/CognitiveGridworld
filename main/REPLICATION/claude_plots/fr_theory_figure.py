#!/usr/bin/env python3
"""
fr_theory_figure.py -- the theory figure of the Factorization Regret paper with EVERY proposed panel (fig_fr_theory_all).

John 11-11: "everything for the theory will eventually be in 1 figure.  Next to do is to create an updated single figure with 4 rows
and as many columns as you need for all of the proposed panels, then we will trim it down to what we want.  But all proposed panels
should already be high quality, clear and polished."  It gathers the panels of fig_fr_theory and fig_fr_averages (fr_theory.py) and
of fig_fr_threshold and fig_fr_candidates (fr_theory_additions.py); the panels of those two were reworked for readability (11-11).

    python fr_theory_figure.py      seconds.  Reads the caches of fr_theory.py and fr_theory_additions.py and never rebuilds one:
                                    a missing or stale cache stops it (run `fr_theory.py all` / `fr_theory_additions.py data` first).
    outputs: figure_bin/fig_fr_theory_all.png + .pdf; the same and 300-dpi crops per row in main/DATA/experimental/fr_theory.
    python fr_theory_figure.py 4x4  the paper's figure (fig_fr_theory_all_4x4), camera-ready (12-20, 12 panels a-l): drawn at its printed size, 5.5 x 6.14 in
                                    (PRINT_4x4), for \\includegraphics[width=\\textwidth]; `4x4 wide`: the 8.09 x 7.70 in drawing of 11-16.
                                    Without the caches (12-17: the desktop that held them is gone) it draws from PAPER_VALUES, the
                                    values of the paper's figure in DATA_light (`python main/data_tools.py light-restore` first).
    python fr_theory_figure.py numbers   the values behind every statement of the theory text (FR_theory_block_v17.tex, which quotes
                                    none) about a panel; read-only, seconds.

11-11 evening (John: "I still dont understand j, s or t ... they have to go"; f + l -> mean +- SD per lambda; m-o -> two panels, very low
and very high q, theory and simulation for the mean and deviation, red line at 0: "how quickly the bulk converges to being above 0";
r: "show q as in i"; "make the figure a 3 x something"): 3 rows x 6; later 4 x 6.  11-12: 4 x 5 (John: "we cant get q^* curves.  Lets
remove panels i o and q and make the figure a 4x5.  Also lets add R=2 to panel k").
11-13 (John: "adjust the (a), (b), etc style to how i do it in the paper ... put the bold row titles in the center with a bit more
spacing"): the letters left the titles.  As in the paper's figures (his Inkscape letters, e.g. learning_curves_2x3_b), "(a)" stands in
plain sans-serif (DejaVu Sans, the title's size) centred under its panel, below the axis label, and the panel title is centred over it.
Row titles: centred over the block of panels, their baseline 0.23 in above the panel titles' (0.17 before) and their box 0.15-0.18 in
clear of the letters above.  Every x-axis label on one baseline (XLAB_Y), so each letter is as far under its label as the others; the
Theory / Simulation key at the top right, on the first row title's baseline (KEY_ROW).  11.50 x 9.18 in (7.85 in high before).
11-13 later (John: "can we make the figure a bit thinner, without cluttering the text.  If we can make better use of space that is
also great, right now the figure renders a bit small and cluttered.  An alternative strategy is to make the figure a 7 x 3, moving
columns 4 and 5 down to become 3 new rows?"): 5 ROWS x 4 (LAYOUT; the 4 x 5 is kept as LAYOUT_4x5).  At the paper's 5.5-in text width a
figure prints at 5.5 / its width: four columns print at 60% (the 4 x 5 at 48%), and five rows are then 6.67 in tall, which with a
caption of about 200 words fills one page exactly.  A 7 x 3 would print at 79% but 12.7 in tall (the page is 9 in); shrunk to fit a page
with its caption it would be at 42%, smaller than the 4 x 5.  Rows 2-4 keep their three panels by third of q and take one panel of the
old columns 4-5 each (across lambda, growth rate, synergy); the last row gathers the four panels on dips of averages (the toy's critical
step first).  0.02 in came off each vertical gap (TOP, the letter line, GAP; FOOT 0.01): 9.23 x 11.20 in.
LETTERS: 5 x 4 (now) <- 4 x 5 (the letters used by THE PANELS below and by the panel docstrings): a-d <- a-d; q <- e; e-g <- f-h; h <- i;
l <- j; i-k <- k-m; p <- n; r <- o; m-o <- p-r; s <- s; t <- t.  `numbers` and the theory text take their letters from LAYOUT.
11-13 night (John: "what is the difference between the 'toy example' and 'Cognitive gridworld'?  Just the world parameters?  Could we
simulate with the toy example params and have simulation data for everything?  Then just specify the params in the figure?"; then "yes
please rebuild row 1 and panel q this way.  I think it looks best to avoid having to write 'toy' example."): NO TOY ANY MORE.  Panels
a-d and q are the COGNITIVE GRIDWORLD ITSELF with one observable and R = 3 (sw_* panels; fr_theory_additions.build_small): tables from
the paper's generator, where a history is one count and every expectation an exact sum, picked by a stated rule (seed 3131: set 59, the
first interaction set with no trap at lambda = 1, 2 and 3, for a, c; set 1, the first with exactly one trap at lambda = 2, for b; of
2,000 other sets 5.0% have no trap and 6.5% one), with exact lines AND simulation markers (100,000 episodes per table; q: 2,000
averages per N).  c: the trap-free set at lambda = 1, 2, 3 on log-log axes (delta .0012 / .031 / .125, peak at step 7,079 / 224 / 40) in
place of three hand-built tables: the peak time is roughly, not exactly, proportional to 1 / delta (peak step x delta = 8.7 / 6.8 / 5.0).
d, q: mixtures of the two sets, q* = .00324 at t* = 435 (the toy: .0041 at 152).  a, b run to 500 steps.  Row titles name each world by
its parameters; the key is "Theory / Simulation" (mean +- 2 SEM is in the caption: the long form ran into the first row title).  The
hand-built panels and their caches are kept (LAYOUT_TOY, LAYOUT_4x5).
11-13 late night (John: "simplify the figure text ... we dont need 'Cognitive Gridworld' anywhere anymore.  And we can just write the
embedding dim instead of saying 'Five observables' ... The 'Lambda = 2 unless [varied]' can go in the caption, and other 'all except...'
rules can go in the caption.  The caption is the place for these single panel hyperparam specifics.  We also don't need so much
repetition, like 'step of a trapped episode' when it's already in the title."): LESS TEXT.  A row title says what its panels share and
gives the world by its symbols (d_o = number of observables, R = realizations per variable); in rows 2-4 it is centred over the three
panels by third of q that it describes (LAYOUT's third entry, the span), whose own titles are only "q = 0.26" etc., and the fourth
panel of the row keeps its own title.  One y label per triplet; "P(dip)" in the last row; no key in (e) (the row title says mean +-
s.d.); one-entry keys in (m) and (t).  What holds panel by panel is in the CAPTION (theory text v17): lambda = 2 except in (c, h); d_o =
5 and R = 10 in (e-p, r-t) except (l), which varies both; d_o = 1 and R = 3 in (a-d, q).  TITLES_LONG keeps the long panel titles.
11-13, later still (John: "I would like to make the figure a bit larger still.  Do you think we can reduce the width (so it renders
larger) without hurting the readability?"): NARROWER AND SHORTER, SAME TYPE.  With its caption the figure fills the page top to bottom,
so it prints larger only if it loses height in the same proportion as width: 7.92 x 9.74 in (9.23 x 11.20 before), 69% at the paper's
text width instead of 60% (7-9 pt type prints at 4.9-6.2 pt, 4.2-5.4 before), 6.76 in tall there, and every panel is at least as wide in
print as before (1.04 in; 0.72 in high in rows 2-5, 0.74 before, and 0.86 in row 1).  What made room (see the geometry section):
  * panels 1.50 in wide, not 1.7175; a y label only on the first and the fourth panel of a row (b as a; c is the expected curve of the
    row title; r, s as q), so the gaps before columns 2 and 3 hold tick labels alone (0.36 in; 0.53 before column 4);
  * rows 2-4: the bold row title stands on the panel-title line, over the three panels it describes, and each of these says its q inside
    (qtag; CTX set by make()): one line of text less per row;
  * rows 2-5 are 1.04 in high; row 1 keeps 1.245 in for the keys of the anatomy and its inset;
  * shorter keys: c = a small table, each lambda over its delta (the phrase "pull of the weakest distractor" is in the caption and the
    Details); d = "q*/2: dips", "2q*: never dips"; i-k = "decreases" over a line (the law: P(X < 0)) and a marker (simulated share) with
    their percentages, in place of the words theory / simulation; p = E[FR_t], Syn_t; q, s = one row of values (multiples of q*; q, as
    the title says); t = "Chernoff", y label "episodes N".
The 9.23 x 11.20 in version (script, figure and its theory text v17, as sent on 11-13) is kept in main/DATA/experimental/fr_theory/layout_9x11.
11-14 (John: "cut the theory block in half or more ... keep the math and new text as minimal and bootstrapped off existing
literature as possible"; "the theory figure caption would maybe do better to list the non-main-text regime panels"): the SHORT theory text (FR_theory_block_v20.tex: four propositions, one proof for the time course) has
one identity for the expected curve, E[FR_t] = t E[Delta] + N~_t - Lambda_t, and panels a, b now stack exactly these three terms
(_sw_anatomy): Joint term -Lambda_t, Naive term N~_t, linear term t E[Delta], in place of the distraction and trap terms of the old
Prop. 1(b).  Nothing else in the figure changed.  The caption starts with the panels that are NOT in the main text's setting.
11-13 night (John: "in the caption, can you please clarify when a panel is the setting of the paper?  For example, do we see anywhere
that the probability of a dip is vanishingly small in the paper's regime?  Maybe panel t?"): THE MAIN TEXT'S REGIME IS MARKED (MAIN):
dashed vertical lines at its batch of 8,000 trajectories in (s) (x axis to 10^4; every band is at zero there) and at its 30 steps in
(t) (up to the Chernoff guarantee, 519 episodes; 375 give 99%), as at its five observables in (l).  The caption (theory text v19) names
the panels with the main text's setting and the dashed lines.  The dips panels start at step 10,000; from the FIRST step, the pool of
fr_theory_additions (1,002,000 episodes of 250 steps) has no dip in 400 averages for N from 1,000 to 30,000 (`numbers`).

11-14 evening (John rewrote the theory text: "I know I made some changes that need to be reflected in the plot (e.g. Episodes is 'E') ... please add
references to the figure panels in order that they are shown (if you want to change the order that they are referenced, that is fine, just
change the order they are shown, but keep the clean organization of the figure)"): THE FIGURE FOLLOWS HIS TEXT (FR_theory_block_v23.tex).
  * the number of episodes averaged is E in every title and label (N in the code, the caches and the notes above);
  * his text writes the terms of the expected curve out (no Lambda_t, N~_t) and has no k: the keys of the first two panels say "Joint term",
    "Naive term", the titles "No trap", "One trap";
  * the text cites the panels in the order a ... t, and the synergy part comes last, so the synergy panel is the LAST panel.  Row 4 = the
    step of an average (three thirds of q) + the average at the critical step of the mixtures (sw_critical, titled by the panel of those
    mixtures); row 5 = dips within T steps, by q, episodes needed (one row title over the three, each with its own title: "stacked") +
    synergy.  LETTERS now <- before: p <- q; q, r, s <- r, s, t; t <- p (a-o unchanged).  The third panel of row 5 has no room for a y
    label (the gap holds tick labels only): its title names the axis ("Episodes E ...").

TRIM by editing LAYOUT (rows of panel names; the letters follow the reading order).  Every panel is drawn at its print size, the
panel of the 9-in rotated figures (four per row reproduce their scale), so any subset can be laid out again without rescaling.
TITLES holds every panel title.
THE CONVENTION: lines and shaded bands = analytical, markers = simulation (mean +- 2 SEM).
THE PANELS (4 x 5; in brackets the letter in the 4 x 6 figure of 11-11 / 11-12 morning, which the notes of those days use)
  a-e       toy, exact (d at q = 0, q*/2, q*, 2q*; e = Corollary 2 at the critical step)
  f-h       mean +- s.d. of FR_t; k-m [l-n] the step of a trapped episode; p-r [r-t] the step of an N-average: one column per third of q
            (q = .26 / .49 / .71), the SAME 800 interaction sets per third throughout (fr_theory.third_tables; build_thirds_more); one
            y-range per row, red line at 0.  Theory from the third's tables; simulation of those sets.
  i [j]     E[FR_t] across lambda = 1, 2, 3 against t E[Delta] (fig_fr_theory e; 11-11 late, the fourth try: "look back at past plots")
  j [k]     growth rate E[Delta] vs. observables, R = 2, 3, 4, 5 realizations per variable (11-12, John: "add R=2 to panel k", then "can
            we try 2,3,4,5?"; before: 5, 10, 20).  R = 2, 3, 4 from fr_theory_additions.build_opt_more, R = 5 (and 10, 20, not drawn:
            OBS_RS) from fr_theory.build_optimum; see p_observables
  n [p]     Proposition 3, Factorization Regret vs synergy in the population: synergy .19 > E[FR_1] .09, then it vanishes (Lambda_t ->
            0) while E[FR_t] grows like t E[Delta]: neither bounds the other
  o [u]     dips within T steps, T = 1, 10, 10^2, 10^4 (moved up from row 4 for the 4 x 5); s [v] dips within 30 steps by five bands of
            q, .2 / .35 / .5 / .65 / .8 (fr_theory_additions.build_qbands).  The markers of o and t come from fr_theory_dipsim.py (groups
            over 10^4 steps; settled episodes by the exact closed-form step, checked against the full update to 1.3e-7 nats a step).
            John 11-11 night: "if an analytical line does not have enough numerical points across it, then we need to drop the line":
            T = 10^8 went from o; 99.9 / 99.99% and T > 10^4 from t.
  t [w]     N for a chance P of NO dip within T steps, P = 10 / 50 / 90 / 99% over T = 1 ... 10^4; grows like ln T (fr_theory_horizon.py),
            under the Chernoff bound ln(T / (1 - P)) / I (drawn for 99%).  N on a linear axis: evenly spaced straight lines (the square
            log-log version put five levels within 0.4 decades of N)
  MARKERS 11-12 (John: "all the numerical simulation scatters the same size ... some panels have too many numerical scatters ... ideally
            ... equidistant"): every simulation marker is SIM_MS = 4.4 pt, keys included; on log axes the markers are thinned to an even
            log grid (on_log_grid; the theory lines keep every point): j one per doubling (d_o = 1, 2, 4, 8, 15, 30), n two per decade, t
            three (T = 1, 2, 5, 10, 22, 46 ...), o six (N = 10, 15, 22 ... 681: fr_theory_dipsim.py on 24 N, 12 per decade).  Already
            even: f-h and i (every 25 steps), k-m (every third bin), p-r and s (N = 1, 2, 5, 10 ...).  Theory lines are thin in k-m, o, t.
  (the lambda versions of f-h and k-m, p_meansd_* and p_step_*, are kept: put them back in LAYOUT to compare)
  DROPPED 11-12 (their functions and caches are kept: put the names back in LAYOUT)
    grid_mixture [i]  the Gridworld's simulated untrapped and trapped curves U_t, W_t MIXED at made-up trapped fractions q = 0, q*/2, q*,
            2q* (q* = .003).  It is not the Gridworld's own curve (q = .47, ~150 q*: it never dips), and the panel did not say so: John,
            "very misleading".  It can have no theory line: q* = F / (F + E[Delta | trapped]), F the steepest fall per step of U_t, and
            U_t, the transient of the untrapped episodes, has no formula (John: "so we cant get q^* curves").  Scratch simulations of
            11-12 (300 sets x 400 episodes, not cached): the Gridworld's own curve does dip with few realizations and many observables
            (R = 3, d_o = 15: q = .020 < q* = .061), never in the paper's setting.
    accuracy [o]      Proposition 4, the Joint - Naive accuracy gap -> q (gap at 10^9 steps .257 / .492 / .714 vs q .257 / .491 / .711)
    dips_step [q]     P(an average of N episodes dips at step t) against its limiting law: reached by about step 15
  DROPPED earlier (John: not understood): the Gridworld threshold q*_t vs q, dips of Gridworld averages in the first 250 steps, toy dips
  in 3,000 steps (Corollary 2 stays in e).  Their caches (grid, pool, toy_sim, toy_fine) are still on disk.  Tried in [j] and replaced
  (11-11 late): growth rate vs trapped fraction (the three R share one line, E[Delta] / q = .19 / .18 / .16), trapped fraction vs
  observables (John: "not a good plot"; q .76 / .48 / .18 at d_o = 1 / 5 / 30, R = 10), single episodes against their lines t Delta(r)
  (John: "I dont like this j either").
"""
import os, pickle, sys
import numpy as np

ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))))   # this checkout (12-17: was the desktop's)
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION", "claude_plots")]
os.environ.setdefault("MPLBACKEND", "Agg"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import matplotlib                                                                          # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                            # noqa: E402
from matplotlib.colors import to_rgb                                                       # noqa: E402
from matplotlib.lines import Line2D                                                        # noqa: E402
from matplotlib.legend_handler import HandlerTuple                                         # noqa: E402
from matplotlib.patches import Patch                                                       # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter, NullLocator      # noqa: E402
import fr_theory as F                                                                      # noqa: E402
import fr_theory_additions as A                                                            # noqa: E402
import fr_theory_additions_plot as AP                                                      # noqa: E402

OUT = os.path.join(ROOT, "main", "DATA", "experimental", "fr_theory")
NAME = "fig_fr_theory_all"

LAYOUT = [    # (row title, panels[, span[, "stacked"]]): 5 rows x 4.  The bold title is centred over its first `span` panels (default: all of them) and says
              # what they share, parameters included; a panel beyond the span stands alone under its own title (John 11-13 night: "simplify the
              # figure text ... we dont need 'Cognitive Gridworld' anywhere ... write the [observation] dim instead of saying 'Five
              # observables' ... 'Lambda = 2 unless varied' can go in the caption ... we also don't need so much repetition, like 'step of a
              # trapped episode' when it's already in the title").  "stacked": the spanned panels differ in what they show, so each keeps
              # its own title under the row title (as in a row whose title spans every panel)
    (r"Exact expected curve ($d_o=1$, $R=3$)", ["sw_anatomy_k0", "sw_anatomy_k1", "sw_time_scale", "sw_mixture"]),
    (r"Mean $\pm$ s.d. of $\mathrm{FR}_t$ ($d_o=5$, $R=10$)", ["qsd_0", "qsd_1", "qsd_2", "linear"], 3),
    (r"Step of a trapped episode ($d_o=5$, $R=10$)", ["qstep_0", "qstep_1", "qstep_2", "observables"], 3),
    (r"Step of an average over $E$ episodes ($d_o=5$, $R=10$)", ["avg_lo", "avg_mid", "avg_hi", "sw_critical"], 3),
    (r"Dips of averages over $E$ episodes ($d_o=5$, $R=10$)", ["dips_T", "dips_q", "horizon", "synergy"], 3, "stacked"),
]
LAYOUT_TOY = [                                       # the 5 x 4 of 11-13 evening, with the hand-built toy tables in row 1 and in the first dips panel (kept)
    ("Toy example (exact)", ["anatomy_k0", "anatomy_k1", "time_scale", "toy_mixture"]),
    (r"Cognitive Gridworld ($\lambda=2$ unless varied): the expected curve, and the spread of single episodes", ["qsd_0", "qsd_1", "qsd_2", "linear"]),
    ("Cognitive Gridworld: one step of a trapped episode, and the growth rate", ["qstep_0", "qstep_1", "qstep_2", "observables"]),
    ("Cognitive Gridworld: one step of an average over $E$ episodes, and synergy", ["avg_lo", "avg_mid", "avg_hi", "synergy"]),
    ("Dips of averages over $E$ episodes: toy example (left) and Cognitive Gridworld", ["toy_critical", "dips_T", "dips_q", "horizon"]),
]
LAYOUT_4x5 = [                                       # the figure of 11-12 / 11-13 morning (4 rows of 5: 11.50 x 9.18 in), kept: make(C, LAYOUT_4x5, NAME + "_4x5")
    ("Toy example (exact)", ["anatomy_k0", "anatomy_k1", "time_scale", "toy_mixture", "toy_critical"]),
    (r"Cognitive Gridworld ($\lambda=2$ unless varied): the expected curve, and the spread of single episodes", ["qsd_0", "qsd_1", "qsd_2", "linear", "observables"]),
    ("Cognitive Gridworld: one step, synergy, and dips of averages", ["qstep_0", "qstep_1", "qstep_2", "synergy", "dips_T"]),
    ("Cognitive Gridworld: averages over $E$ episodes, and their dips", ["avg_lo", "avg_mid", "avg_hi", "dips_q", "horizon"]),
]
LAYOUT_4x4 = [   # John 11-15 19:15 FL: "can we try a version where we remove f, j, n, p. Put panel t after h, panel s before l and then q and r
                 # after o? Making it a 4 x4" (f, j, n = the middle third q = .49 of rows 2-4; p = the dip at the critical step).  Rows 2-4: the bold
                 # title over the two q panels, then two panels under their own titles; `python fr_theory_figure.py 4x4` (the 5 x 4 stays as it is)
    (r"Exact expected curve ($d_o=1$, $R=3$)", ["sw_anatomy_k0", "sw_anatomy_k1", "sw_time_scale", "sw_mixture"]),
    (r"Mean $\pm$ s.d. of $\mathrm{FR}_t$ ($d_o=5$, $R=10$)", ["qsd_0", "qsd_2", "linear", "synergy"], 2),
    (r"Step of a trapped episode ($d_o=5$, $R=10$)", ["qstep_0", "qstep_2", "horizon", "observables"], 2),
    (r"Step of an average over $E$ episodes ($d_o=5$, $R=10$)", ["avg_lo", "avg_hi", "dips_T", "dips_q"], 2),
]


def letters_of(layout=None):
    """Panel name -> its letter (reading order), and g(first[, last]) -> "e" or "e-g", for texts that must follow LAYOUT."""
    names = [n for r in (layout or LAYOUT) for n in r[1]]; lt = dict(zip(names, "abcdefghijklmnopqrstuvwxyz"))
    return lt, (lambda a, b=None: lt[a] if b is None else f"{lt[a]}-{lt[b]}")


# (kept, to put back in LAYOUT: the lambda versions of f-h and k-m, p_meansd_1..3 and p_step_1..3, and the panels dropped 11-12,
#  grid_mixture, accuracy, dips_step)
TITLES = dict(
    anatomy_k0=r"$k=0$: no trap", anatomy_k1=r"$k=1$: one trap", time_scale=r"$k=0$: time scale $\propto 1/\delta$",
    toy_mixture="Monotone vs. eventually monotone", toy_critical=r"Toy example: dip at the critical step $t^*$",
    sw_anatomy_k0="No trap", sw_anatomy_k1="One trap", sw_time_scale=r"No trap: time scale $\sim 1/\delta$",
    sw_mixture="Monotone vs. eventually monotone", sw_critical=r"Dip at the critical step $t^*$",
    meansd_1=r"Mean $\pm$ s.d. of $\mathrm{FR}_t$, $\lambda=1$", meansd_2=r"Mean $\pm$ s.d. of $\mathrm{FR}_t$, $\lambda=2$",
    meansd_3=r"Mean $\pm$ s.d. of $\mathrm{FR}_t$, $\lambda=3$",
    observables="Growth rate vs. observables", linear=r"Expected curve across $\lambda$", grid_mixture=r"Expected curve, varying $q$",
    step_1=r"Step of a trapped episode, $\lambda=1$", step_2=r"Step of a trapped episode, $\lambda=2$", step_3=r"Step of a trapped episode, $\lambda=3$",
    avg_lo=lambda C: rf"Step of an average, $q={C['D']['fan3'][0]['q']:.2f}$", avg_mid=lambda C: rf"Step of an average, $q={C['D']['fan3'][1]['q']:.2f}$",
    avg_hi=lambda C: rf"Step of an average, $q={C['D']['fan3'][2]['q']:.2f}$",
    qsd_0=lambda C: rf"Mean $\pm$ s.d. of $\mathrm{{FR}}_t$, $q={C['D']['by_q'][0]['q']:.2f}$", qsd_1=lambda C: rf"Mean $\pm$ s.d. of $\mathrm{{FR}}_t$, $q={C['D']['by_q'][1]['q']:.2f}$",
    qsd_2=lambda C: rf"Mean $\pm$ s.d. of $\mathrm{{FR}}_t$, $q={C['D']['by_q'][2]['q']:.2f}$",
    qstep_0=lambda C: rf"Step of a trapped episode, $q={C['D']['by_q'][0]['q']:.2f}$", qstep_1=lambda C: rf"Step of a trapped episode, $q={C['D']['by_q'][1]['q']:.2f}$",
    qstep_2=lambda C: rf"Step of a trapped episode, $q={C['D']['by_q'][2]['q']:.2f}$",
    accuracy=r"Joint $-$ Naive accuracy $\to q$", synergy="Factorization Regret vs. synergy", horizon=r"Episodes for a $P$ chance of no dip",
    dips_step=r"Dip at step $t$ vs. its limit", dips_T=r"Dips within $T$ steps", dips_q=r"Dips within 30 steps, by $q$")

TITLES_LONG = dict(TITLES)   # as until 11-13 night, each panel title repeating its row's subject: make(C, LAYOUT_TOY, name, titles=TITLES_LONG) for the kept layouts
_q = lambda key, k: (lambda C: rf"$q={C['D'][key][k]['q']:.2f}$")
TITLES.update(qsd_0=_q("by_q", 0), qsd_1=_q("by_q", 1), qsd_2=_q("by_q", 2), qstep_0=_q("by_q", 0), qstep_1=_q("by_q", 1), qstep_2=_q("by_q", 2), avg_lo=_q("fan3", 0),
              avg_mid=_q("fan3", 1), avg_hi=_q("fan3", 2), observables=r"Growth rate vs. $d_o$", dips_T=r"Within $T$ steps", dips_q=r"Within 30 steps, by $q$",
              sw_critical=lambda C: f"Dip at the critical step of ({CTX['letters'].get('sw_mixture', 'd')})", horizon=r"Episodes $E$ for a $P$ chance of no dip")

# ---------------------------------------------------------------- geometry (inches): the panel of the 9-in two-row theory figures
# 11-13 (John: "make the figure a bit larger still ... reduce the width (so it renders larger) without hurting the readability"): the page is
# full top to bottom, so a narrower figure prints larger only if it is also shorter in the same proportion.  Same type, less white:
# panels 1.50 in wide (1.7175 before, the panel of the 9-in two-row figures); only the first and the fourth panel of a row keep a y label,
# so the gaps before columns 2 and 3 hold tick labels alone (GXS); in a row whose title spans its first panels only (rows 2-4) that
# title stands on the panel-title line and the q of each panel inside it (CTX); rows 2-5 are 1.04 in high, row 1 keeps 1.245 (its
# panels hold the keys of the anatomy and its inset).  7.92 x 9.74 in: 69% at the paper's text width, where the 9.23 x 11.20 in figure
# was at 60%; in print every panel is as wide as before (1.04 in) and rows 2-5 are 3% lower (0.72 in; row 1 0.86 in).
PW, PH = 1.50, 1.04                              # panel width; panel height (rows in PH_ROW: their own)
PH_ROW = {0: 1.245}
LM, GX, RM = 0.52, 0.55, 0.15                    # left margin, gap between panels with a y label (other layouts), right margin
GXS = (0.36, 0.36, 0.53)                         # four columns: the gaps before columns 2, 3 (tick labels only) and 4 (a y label too)
TITLE_PAD, MERGED_PAD = F.RC["axes.titlepad"], 4.5   # points from the axes to the baseline of a panel title; of the titles of a merged row (a bold
                                                 # row title with its brackets needs a little more air over the panels)
CTX = dict(inlabel=False, ylab=True, letters={})  # set by make(): inlabel where the panel has no title and names itself inside; ylab where the gap to its
                                                 # left has room for a y label (four columns: the first and the fourth panel of a row); letters of the layout drawn
# a row, top to bottom (John 11-13: the letters "how i do it in the paper"; "the bold row titles in the center with a bit more spacing"):
# TOP above the axes holds the row title (baseline HEAD_Y up) over the panel titles; BOT below them holds the tick labels, the axis label
# (baseline XLAB_Y down in EVERY panel, so that each letter sits the same distance under its label: left to matplotlib, the labels of the
# log axes sit 0.04 in lower than the others, under the empty depth of the boxes of their 10^k tick labels, whose ink ends where plain
# digits do) and the panel letter (baseline LETTER_Y down); GAP between a row's letters and the next row's title; FOOT under the last row
TOP, HEAD_Y, BOT, XLAB_Y, LETTER_Y, GAP, FOOT = 0.42, 0.275, 0.505, 0.28, 0.48, 0.08, 0.03   # (0.44, ., 0.525, ., 0.50, 0.10, 0.04 until the 5 x 4 layout:
                                                 # 0.02 in off each gap, so that the figure and a caption of about 200 words fill exactly one page of the paper)
LETTER = dict(fontfamily="DejaVu Sans", fontsize=F.FS["title"], ha="center", va="baseline")   # as in the paper's figures: "(a)" in plain sans-serif under its panel
KEY_ROW = 0                                      # the row title line with the Theory / Simulation key at its right end (rows from 0; on row 2's
                                                 # line, where it was, that row's centred title ends 0.3 in before it)

# ---------------------------------------------------------------- colours (fr_theory.py's ramps; ROSES3 new: same OKLab lightness steps)
ROSES3 = ["#e977bb", "#aa3680", "#5c1143"]                                            # N, the number of episodes averaged (dips_step)
GOLD = "#b08a00"                                                                       # synergy (n): a hue no other quantity uses
QCOL = {0.0: F.BLUES5[0], 0.5: F.BLUES5[1], 1.0: F.INK, 1.1: F.BLUES5[2], 2.0: F.BLUES5[3], 27.0: F.BLUES5[4]}   # q as a multiple of q*
DASH = dict(ls=(0, (3, 1.6)), lw=F.LW * 1.1)                                          # the threshold q* itself
RED = "#d62839"                                                                        # zero: below it a step is a decrease (f-h, k-m, p-r)
LAMS = F.CFG["LAMS_FULL"]
LAM_LABELS = [rf"$\lambda={LAMS[0]:g}$"] + [rf"${lam:g}$" for lam in LAMS[1:]]


# ============================================================================================================
# helpers
# ============================================================================================================
THIN, SIM_MS = F.LW * 0.5, F.MS * 1.3      # John 11-12: thin theory lines in k-m, o, t; ONE size for every simulation marker (4.4 pt)
SIM_MEW, RED_LW = 0.5, 1.0                 # the markers' white ring; the red zero line
DECLUTTER = False                          # John 12-19 ("still looks very very cluttered ... ease the cognitive load (without removing
                                           # any content)"): no background grid, smaller simulation markers with thinner rings, legend
                                           # keys as colour lines (the Theory / Simulation key says what a marker is), thinner zero lines,
                                           # every second decade labelled on crowded log axes; every curve, marker, label and key kept
XTHIN = ("sw_time_scale", "sw_mixture", "synergy", "horizon")   # DECLUTTER: their log x axes labelled every second decade
CAPS19 = {"step $t$": "Step $t$", r"episodes averaged, $E$": r"Episodes averaged, $E$",   # DECLUTTER 19: the labels it capitalizes
          r"observables $d_o$": r"Observables $d_o$", "density": "Density"}           # ("nats", "nats/step": units, unchanged)
DECLUTTER_SIZES = (3.2, 0.35, 0.6)         # DECLUTTER: SIM_MS, SIM_MEW, RED_LW (4.4, 0.5, 1.0 otherwise)
KEY_LW = 1.6                               # DECLUTTER: the least width of a legend key's line
PRINT_AXES = False                         # print every panel's y range and ticks (layout work)
MAIN_LINE_0 = None                         # (set below: the published dashed line, restored when DECLUTTER < 3)
MAIN_LINE_3 = dict(color="#e8741a", lw=0.6, ls=(0, (2.6, 1.6)), zorder=1)   # DECLUTTER 3 (John 12-19: "pick a better color for the
                                           # vertical dashed lines so they stand out a bit more ... more thin"): the main text's settings
YT3 = dict(sw_anatomy_k0=[-1.0, 0.0, 0.5], sw_mixture=[0.0, 0.4], qsd_0=[0, 100], qsd_2=[0, 100], linear=[0, 40], synergy=[1e-4, 1e2],
           horizon=[0, 1000], observables=[0.0, 0.08], dips_T=[0.0, 1.0], dips_q=[0.0, 1.0])
                                           # DECLUTTER 3 (John: "y-axis ticks only at the min and max so that the y-label can be pushed
                                           # closer"): these panels' y ticks; zero stays where a red line marks it (e, f) and in (a),
                                           # whose point is the return to 0
SHARE3 = ("qsd_2", "qstep_2", "avg_hi", "dips_q")   # DECLUTTER 3: the second of a pair on its neighbour's y scale: no tick labels
YT4 = dict(YT3, sw_anatomy_k0=[-1.0, 0.0], qstep_0=[0, 2], qstep_2=[0, 2])   # DECLUTTER 4 (John 12-19, his list): (a) without its inset
                                           # on a shorter y range; (i, j) without the "decreases" keys
DFR = r"$\mathbb{E}[\Delta\mathrm{FR}]$ (nats)"   # DECLUTTER 4: the y label of (l), (m, n) (John: "is E[Delta FR] a better ylabel?")
LEG4_W = 0.30                              # DECLUTTER 4: (p) narrower by this (in), its key in a column to its right
PAIR_GAP5 = 0.10                           # DECLUTTER 5 (John 12-19: "combine the labels ... for a and b, e and f, i and j, and m and n
                                           # ... tighten the spacing between the pairs and increase spacing between columns"): one letter and
                                           # one x label per pair; in rows 2-4 the pair this close (no tick labels between), the room saved
                                           # before the third column (columns 3 and 4 stay where they are)
C5_DLAB = ((True, (0, 3), "center"), (False, (-1, 3), "right"), (False, (-1, 6), "right"))   # DECLUTTER 5, (c): each bump's delta (lambda
                                           # 1, 2, 3: right, middle, left bump): written in full ("delta = ...") or as the value alone,
                                           # its offset from the peak (pt) and alignment: above the right bump, above-left of the other two
                                           # (the bumps stand too close for three full labels side by side)
A5_YLIM = (-0.25, 0.125)                   # DECLUTTER 5, (a): y range (John 12-19: "tighten the ylim more and emphasize the bump")
H5_YTOP = 1450                             # DECLUTTER 5, (k): y top, the key's second row clear of the dotted Chernoff line
KEY_GAP5 = 0.2                             # DECLUTTER 5: least room (in) between row 1's title and the Theory / Simulation key
C5_MSD = (900, -0.3, "right")              # DECLUTTER 5, (m): where "mean +- s.d." stands (E, nats, alignment): under the band, at the right
PROB5 = 1.6                               # DECLUTTER 5: (o), (p) full width, their keys inside on two rows (John: "squeeze the legends inside
                                           # the panels so that the visuals are not thinner than others")
YT5 = dict(YT4, sw_anatomy_k0=[-0.2, 0.0, 0.1], sw_anatomy_k1=[-1.0, 0.0, 2.0], sw_time_scale=[1e-4, 1e0], avg_lo=[-0.4, 0.0, 0.6],
           avg_hi=[-0.4, 0.0, 0.6])        # DECLUTTER 5: fewer ticks where a y label "nats" goes between them
YT6 = dict(YT5)
YT9 = dict(YT6, horizon=[0, 500, 1000])
YT11 = dict(YT9, avg_lo=[-0.4, 0.0, 1.0], avg_hi=[-0.4, 0.0, 1.0])
YT12 = dict(YT11, avg_lo=[-0.4, 1.0], avg_hi=[-0.4, 1.0])   # DECLUTTER 12: (m, n) "nats/step" between its ticks (0: the red line)   # DECLUTTER 11: (m, n) up to 1.05, "nats" between 0 and 1    # DECLUTTER 9: (k) with a middle tick  # DECLUTTER 6: (a) right on its shorter range
GAP_A6 = 0.24                              # DECLUTTER 6 (John 12-20: "have the width of panel a align with the widths of those below"):
                                           # row 1's pair spans what the pairs below span, its two panels this far apart (in; room for
                                           # the second's y tick labels, written as integers) and narrower by as much
LIN6 = "key2"                              # DECLUTTER 6, (a) right: "key2", the key on two lines; "along", the band named inside it
K1_YLIM6 = (-1.25, 2.05)                    # DECLUTTER 6, (a) right: y range (the Joint term's first steps below it, as on the left)
LIN6_AT, LIN6_OFF = 0.62, 2.4              # DECLUTTER 6, (a) right: "linear term t E[Delta]" centred at this share of the steps, this far (pt)
                                           # under the E[FR_t] line, inside the blue band
KEY_GAP6 = 0.3                             # DECLUTTER 6 (John 12-20: the Theory / Simulation key "to the left instead of the right"): least
                                           # room (in) between it and row 1's title
G7_COL2 = 0.42                             # DECLUTTER 7 (John 12-20: "make the figure width a bit smaller, we dont need so much space between
                                           # the first and second column"): the gap (in) between the pairs and the next column; the figure
                                           # narrower by as much as it shrinks
PROB7 = 1.33                               # DECLUTTER 7 (John 12-20: "polish the formatting and spacing of panels k and l a good bit more"):
                                           # (o), (p) with one row of key above 1 (T in its colours; q as the strip of its colours)
RM9 = 0.13                                 # DECLUTTER 9: right margin (in): room for (p)'s longer title
D9_MSD = (0.035, 0.76)                     # DECLUTTER 9, (e) left (John 12-20: "panel d could match panel j ... put the mean +- sd into the
                                           # panel"): "mean +- s.d." under the q tag (axes fraction, its top left)
PROB10, K10_XHI = 1.05, 3000               # DECLUTTER 10 (John 12-20: "flipping the legends vertical again (within the panels) so we can tighten
                                           # the ylim"): (o), (p) up to just above 1, their keys in a column at the right; (o)'s x axis to 3,000
                                           # for its column (its curves end by 700)
P10_KX, P10_MAIN = 0.985, 0.35             # DECLUTTER 10, (p): its key's right edge (axes fraction); the dashed line at 8,000 up to this P,
                                           # under the key (as in (k), (l): a mark where the curves are, not a wall)
P10_UNUSED = 0.915                             # DECLUTTER 10, (p): its key's right edge (axes fraction), left of the dashed line at 8,000
H11_COLS = ["#ed549d", "#c01588", "#840178", "#56006d"]   # DECLUTTER 11 (John 12-20: "for panel h maybe we could use a color gradient and
                                           # borrow the legend style from panel k"): p = 10, 50, 90, 99% light to dark (RdPu; no other panel
                                           # uses magenta: blue is q, green T, violet lambda, grey R; the lightest 3.3:1 on white as text)
H11_YTOP = 1300                            # DECLUTTER 11, (k): y top (its key on two rows, as text)
J11_TOP = 1.05                              # DECLUTTER 11, (m, n): y top, room for q at the upper left as in (e, f) and (i, j) (John 12-20:
                                           # "make consistent the location of the q label in d, g, j")
L11_XHI, L11_KX = 2.5e5, 0.995             # DECLUTTER 11, (p) (John 12-20: "change the xlim so we can put the legend on the right of the
                                           # vertical bar so we can keep it going to the top"): x to 1.5e5, its key's right edge (axes fraction)
NOTE11 = r"(a{c): $d_o=1$, $R=3$" + "      " + r"(d{h, j{l): $d_o=5$, $R=10$"   # ("{" is cmr10's en dash: TeX's encoding)   # DECLUTTER 11 (John 12-20: "put all of the d_o, R
                                           # specificity at the top"): the top line, right of the Theory / Simulation key; (i) varies both
NOTE12 = r"(a{c): $d_o=1$, $R=3$" + "   " + r"(d{h, j{l): $d_o=5$, $R=10$"   # DECLUTTER 12 (John 12-20: "bring the top annotation closer
                                           # together")
RM12, H12_YTOP, L12_XHI = 0.17, 1150, 1e5  # DECLUTTER 12: right margin (room for (f)'s longer title); (k)'s y top, its key on one row; (p)'s x
                                           # axis (its key in a column of values, narrower than the strip)
UNIT12 = "nats/step"                       # DECLUTTER 12 (John 12-20: "for the Delta FR units, should we make it nats / t?"): Delta FR is a
                                           # change per step (i, j, l)
LM13, RM13, G13_COL2, G13_COL3 = 0.34, 0.15, 0.33, 0.36   # DECLUTTER 13 (John 12-20: "make sure we dont have any extra space on the left
                                           # side ... reduce the width of the figure even further"): margins and the gaps before columns 3, 4
                                           # (the room their tick labels, y labels and the titles above need); the PDF cropped to its ink
A13 = dict(joint="#2a8f86", naive="#f2d9a8", linear="#c9dbe9")   # DECLUTTER 13 (John 12-20: "make the colors in panel a more aesthetically
                                           # pleasing"): the Joint term's line, the Naive and linear terms' bands
B13_TOP = 10 ** 1.4                        # DECLUTTER 13, (c): y top, room for its key at the upper left (as (g))
G14_COL2, G14_COL3 = 0.40, 0.43            # DECLUTTER 14 (John 12-20: "a y-tick label looks like it could be from either the left or right panel
                                           # ... the 10^- messes with the spacing"): the gaps before columns 3, 4 wide enough that a wide tick label
                                           # (10^-4 in (c), (h)) stands clearly nearer its own axis than its neighbour's last points
A15 = dict(joint="#3a6fb0", naive="#f3c1bc", linear="#cfe6cf")   # DECLUTTER 15 (John 12-20, from the options sheet: no. 4, "naive term
                                           # reddish, joint term a more appealing blue and the linear term a more appealing green")
MAIN_LINE_15 = dict(color="#e8741a", lw=0.95, ls=(0, (3.2, 1.8)), zorder=2.5)   # DECLUTTER 15 (John 12-20: "stylistic consistency the dashed
                                           # paper setting lines, it looks too thin in some places"): one weight everywhere, over the bands
                                           # (under the curves: cut by them it read thinner in (k), (l) than alone in (p))
PW17, G17_COL2, G17_COL3 = 1.0055, 0.47, 0.50   # DECLUTTER 17 (John 12-20: "add a bit more space between the 3 columns, or make the individual
                                           # panels a bit wider"): both, the figure back to the text width (5.5 in): panels 0.99 in wide (0.91),
                                           # the gaps before columns 3, 4 a little wider
PROB_TOP2 = 1.3                            # DECLUTTER 2 (John 12-19: "a deeper polish pass"): (o), (p) with one row of key above 1
LAB = dict(fontsize=F.FS["key"], ha="right", va="bottom")   # DECLUTTER 2: a curve's name written beside it (g, h: no key box)
GRID_DEV = []                              # how far the markers chosen by on_log_grid sit from their even grid (decades)


def theory(ax, x, y, color, lw=F.LW, **kw):
    """Analytical curve: always a line."""
    return ax.plot(x, y, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=3, **kw)


def simulated(ax, x, y, yerr, color, filled=True, ms=None, clip=False):
    """Simulation: always a marker (+- 2 SEM bar; the white ring keeps it legible on its own theory line)."""
    ms = SIM_MS if ms is None else ms
    if yerr is not None: ax.errorbar(x, y, yerr=yerr, fmt="none", ecolor=color, elinewidth=0.7, capsize=0, zorder=4)
    return ax.plot(x, y, ls="none", marker="o", ms=ms, mfc=color if filled else "white", mec="white" if filled else color,
                   mew=SIM_MEW if filled else 0.8, zorder=5, clip_on=clip)


def fcols():
    """(a, b): the colours of E[FR_t] and of the Joint term (DECLUTTER 16, John 12-20: "swap the colors of E[FR_t] and Joint")"""
    return (acols()["joint"], F.INK) if DECLUTTER >= 16 else (F.INK, acols()["joint"] if DECLUTTER >= 13 else F.AQUA)


def acols():
    """DECLUTTER 13+: the colours of (a, b): the Joint term's line, the Naive and linear terms' bands"""
    return A15 if DECLUTTER >= 15 else A13


def colour_key(ax, lead, items, sep=3.4, loc="upper left"):
    """DECLUTTER 7: a key on one row, its values written in their curves' colours (no handles): lead (black), then (text, colour)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
    tp = lambda c: dict(fontsize=F.FS["key"], color=c)
    box = HPacker(children=[TextArea(lead, textprops=tp(F.INK))] + [TextArea(t, textprops=tp(c)) for t, c in items], align="baseline", pad=0, sep=sep)
    ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.0, borderpad=0.25, frameon=False); ax.add_artist(ab); return ab


def strip_key(ax, left, cols, right, seg=3.6, gap=1.0, loc="upper left"):
    """DECLUTTER 7: a key on one row for an evenly spaced, ordered family: left, a short dash in each curve's colour, right."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
    fs = F.FS["key"]; tp = dict(fontsize=fs, color=F.INK); w = len(cols) * seg + (len(cols) - 1) * gap; da = DrawingArea(w, 0.7 * fs, 0, 0)
    for i, c in enumerate(cols): da.add_artist(Line2D([i * (seg + gap), i * (seg + gap) + seg], [0.35 * fs] * 2, color=c, lw=KEY_LW, solid_capstyle="butt"))
    box = HPacker(children=[TextArea(left, textprops=tp), da, TextArea(right, textprops=tp)], align="center", pad=0, sep=2.6)
    ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.0, borderpad=0.25, frameon=False); ax.add_artist(ab); return ab


def colour_key_v(ax, head, items, loc="upper right", bbox=None, sep=0.7):
    """DECLUTTER 10: a key in a column, a black head over values written in their curves' colours (no handles)."""
    from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
    tp = lambda c: dict(fontsize=F.FS["key"], color=c)
    box = VPacker(children=[TextArea(head, textprops=tp(F.INK))] + [TextArea(t, textprops=tp(c)) for t, c in items], align="left", pad=0, sep=sep)
    kw = dict(bbox_to_anchor=bbox, bbox_transform=ax.transAxes) if bbox else {}
    ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.0, borderpad=0.25, frameon=False, **kw); ax.add_artist(ab); return ab


def colour_key_grid(ax, head, items, ncol=2, loc="upper left", bbox=None, sep=3.4, vsep=0.7):
    """DECLUTTER 11: a key as text in its curves' colours on ncol columns (read row by row), a black head before the first row."""
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
    tp = lambda c: dict(fontsize=F.FS["key"], color=c)
    cols = [VPacker(children=[TextArea(t, textprops=tp(c)) for t, c in items[j::ncol]], align="left", pad=0, sep=vsep) for j in range(ncol)]
    box = HPacker(children=[TextArea(head, textprops=tp(F.INK))] + cols, align="top", pad=0, sep=sep)
    kw = dict(bbox_to_anchor=bbox, bbox_transform=ax.transAxes) if bbox else {}
    ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.0, borderpad=0.25, frameon=False, **kw); ax.add_artist(ab); return ab


def strip_key_v(ax, head, cols, top, bottom, seg=6.0, pitch=3.4, gap=1.6, lab_w=9.6, loc="upper right", bbox=None):
    """DECLUTTER 10: a key in a column for an evenly spaced, ordered family: a head over a short dash in each curve's colour, top to
    bottom, the first and last named beside them."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, TextArea, VPacker
    from matplotlib.text import Text
    fs = F.FS["key"]; n = len(cols); Hd = (n - 1) * pitch + fs; da = DrawingArea(seg + gap + lab_w, Hd, 0, 0)
    for i, c in enumerate(cols):
        y = Hd - fs / 2 - i * pitch; da.add_artist(Line2D([0, seg], [y, y], color=c, lw=KEY_LW, solid_capstyle="butt"))
    for y, t in ((Hd - fs / 2, top), (fs / 2, bottom)): da.add_artist(Text(seg + gap, y, t, fontsize=fs, color=F.INK, va="center", ha="left"))
    box = VPacker(children=[TextArea(head, textprops=dict(fontsize=fs, color=F.INK)), da], align="left", pad=0, sep=0.8)
    kw = dict(bbox_to_anchor=bbox, bbox_transform=ax.transAxes) if bbox else {}
    ab = AnchoredOffsetbox(loc=loc, child=box, pad=0.0, borderpad=0.25, frameon=False, **kw); ax.add_artist(ab); return ab


def on_log_grid(x, step, base=1.0):
    """Markers evenly spaced on a log axis (John 11-12: "ideally equidistant"): of the x, the one nearest in log to each base * 10^(k step)
    that some x rounds to.  A boolean mask: the markers are thinned, the theory lines keep every x."""
    lx = np.log10(np.asarray(x, float) / base); mask = np.zeros(len(lx), bool)
    for k in np.unique(np.round(lx / step)):
        i = int(np.argmin(np.abs(lx - k * step))); mask[i] = True; GRID_DEV.append(abs(lx[i] - k * step))
    return mask


DOUBLING = np.log10(2.0)                                                               # one marker per doubling: integers can sit on it exactly


def h_both(color, label, lw=F.LW, ms=None): return Line2D([], [], color=color, lw=lw, marker="o", ms=SIM_MS if ms is None else ms, mfc=color, mec="white", mew=SIM_MEW, label=label)
def h_line(color, label, **kw): return Line2D([], [], color=color, lw=kw.pop("lw", F.LW), label=label, **kw)
def h_dot(color, label, filled=True):
    return Line2D([], [], ls="none", marker="o", ms=SIM_MS, mfc=color if filled else "white", mec="white" if filled else color, mew=SIM_MEW if filled else 0.8, label=label)
def pastel(c): return tuple(0.30 * np.array(to_rgb(c)) + 0.70)                        # the anatomy bands, opaque: they meet without a seam
def decimals(ax, d, axis="y"): (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(FuncFormatter(lambda v, _: f"${v:.{d}f}$"))
def se_p(p, n): return np.sqrt(np.maximum(p * (1 - p), 1.0 / n) / n)                 # binomial SEM (floored at one count)


def pr(a, b):
    """b in the camera-ready 4 x 4 (PRINT_4x4: drawn at its printed size, every panel 0.91 in wide), a everywhere else"""
    return b if CTX.get("print") else a


def rowwise(h, ncol):
    """handles in the order that makes a legend of ncol columns (filled column by column) read row by row (print: two-row keys)"""
    if not CTX.get("print"): return h
    nrow = -(-len(h) // ncol); cols = [[h[r * ncol + c] for r in range(nrow) if r * ncol + c < len(h)] for c in range(ncol)]
    return [x for col in cols for x in col]


def axsize(ax):
    """Width and height of an axes in inches (rows differ in height: PH_ROW)."""
    f = ax.figure; b = ax.get_position(); return b.width * f.get_figwidth(), b.height * f.get_figheight()


def qtag(ax, q, right=False):
    """The trapped fraction of a panel, written inside it where the row title stands on the panel-title line (CTX, set by make())."""
    if CTX["inlabel"]: ax.text(0.965 if right else 0.035, 0.955, rf"$q={q:.2f}$", transform=ax.transAxes, ha="right" if right else "left", va="top",
                               fontsize=F.FS["key"] if DECLUTTER >= 13 else F.FS["title"], color=F.INK)   # (13: John, "all in panel legends and text the same fontsize")


def qlab(r, first=False):
    """q as a multiple of the threshold q*."""
    s = {0.0: "0", 0.5: r"q^*\!/2", 1.0: r"q^*"}.get(r, f"{r:g}" + r"q^*")
    return f"$q={s}$" if first else f"${s}$"


PROB_TOP = 1.30                                                                        # (q-s): one row of key above a probability


def prob_axis(ax, top=1.0):
    """A probability on y: ticks 0, 0.5, 1 (headroom above 1 holds the key)."""
    ax.set_ylim(0, top); ax.set_yticks([0, 0.5, 1.0] if top > 1 else [0, 0.2, 0.4]); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:.1f}$"))


def log_n_axis(ax, lo, hi, every=1):
    """Episodes averaged, on a log axis with powers of ten (every `every`-th one labelled)."""
    ax.set_xscale("log"); ax.set_xlim(lo, hi); e0, e1 = int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi)))
    ax.set_xticks([10.0 ** e for e in range(e0, e1 + 1)]); ax.set_xticklabels([rf"$10^{{{e}}}$" if (e - e0) % every == 0 else "" for e in range(e0, e1 + 1)])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlabel(r"episodes averaged, $E$")


# ============================================================================================================
# data: the caches of fr_theory.py and fr_theory_additions.py, read only
# ============================================================================================================
class _ReadOnly(F.Store):
    """fr_theory.py's cache store, reading only: the figure must not start a build (cf. the --out mishap of 11-11)."""
    def get(self, name, signature, builder, fresh=False):
        path = self.path(name)
        if name == "row1" and os.path.exists(path):
            with open(path, "rb") as fh: sig, data = pickle.load(fh)
            if sig == signature: return data
        raise SystemExit(f"fr_theory cache '{name}' is missing or stale (the derived quantities no longer match the configuration): "
                         "run `python fr_theory.py figure --rederive` (or `all`) in main/DATA/experimental/fr_theory first")


def load():
    cfg = F.CFG; row1, summary, D = F.load_all(cfg, _ReadOnly(OUT, quick=False))
    sig_o = (F.OPT_VERSION, F.env_fingerprint(cfg), tuple(cfg["OPT_RS"]), tuple(cfg["OPT_DOS"]), cfg["OPT_NZ"], cfg["OPT_NEP"], cfg["OPT_T1"],
             cfg["OPT_T2"], tuple(cfg["OPT_TACC"]), cfg["LAM_MAIN"])                  # as in fr_theory.load_all (checked, not trusted)
    with open(os.path.join(OUT, "fr_theory_cache", "optimum.pkl"), "rb") as fh: sig, opt = pickle.load(fh)
    if sig != sig_o: raise SystemExit("fr_theory cache 'optimum' is stale: run fr_theory.py first")
    add = {}
    for name, keys in A.KEYS.items():
        path = os.path.join(A.OUT, f"{name}.pkl"); want = repr([(k, A.CFG[k]) for k in keys])
        if not os.path.exists(path): raise SystemExit(f"fr_theory_additions cache '{name}' is missing: run `python fr_theory_additions.py data`")
        with open(path, "rb") as fh: sig, data = pickle.load(fh)
        if sig != want: raise SystemExit(f"fr_theory_additions cache '{name}' is stale: run `python fr_theory_additions.py data`")
        add[name] = data
    return dict(cfg=cfg, row1=row1, summary=summary, D=D, opt_sets={R_: opt[(R_, 5)] for R_ in cfg["OPT_RS"]}, A=add)


# THE PAPER'S 4 x 4 WITHOUT THE CACHES (12-17): the caches above lived on a desktop that is no longer available.  PAPER_VALUES holds
# exactly what the 4 x 4 draws (the C of make(), minus cfg), recovered from the paper's vector figure; it is light, so DATA_light keeps
# it (in main/DATA/experimental/fr_theory after `python main/data_tools.py light-restore`).  `fr_theory_figure.py 4x4` reads it when
# the caches are absent (no fr_theory_cache/row1.pkl, the first cache load() reads); real caches take precedence.  Its "provenance"
# entry says how it was recovered, how exact each part is, and what each field holds.
PAPER_VALUES = "fr_theory_4x4_paper_values.json"


def load_paper_values(path=None):
    """C for the 4 x 4 from PAPER_VALUES: lists of numbers -> arrays (ints stay ints), lists of records -> lists, keys "free|1.0" ->
    ("free", 1.0), "2|5" -> (2, 5), "1.0" -> 1.0; cfg = fr_theory.CFG (code, not data)."""
    import json

    def num(s):
        for cast in (int, float):
            try: return cast(s)
            except ValueError: pass
        return s

    def dec(v):
        if isinstance(v, dict): return {(tuple(num(p) for p in k.split("|")) if "|" in k else num(k)): dec(x) for k, x in v.items()}
        if isinstance(v, list): return [dec(x) for x in v] if v and all(isinstance(x, dict) for x in v) else np.asarray(v)
        return v
    with open(path or os.path.join(OUT, PAPER_VALUES)) as fh: J = json.load(fh)
    J.pop("provenance", None)
    return dict(cfg=F.CFG, **dec(J))


def load_4x4():
    """the caches when they are here, else PAPER_VALUES (the paper's 4 x 4 needs nothing else but DATA_light's horizon / dip npz)"""
    if os.path.exists(os.path.join(OUT, "fr_theory_cache", "row1.pkl")): return load()
    print(f"   fr_theory caches not found: drawing the 4 x 4 from {PAPER_VALUES} (values recovered from the paper's figure, 12-17)")
    return load_paper_values()


# ============================================================================================================
# panels: one function per panel, drawing into its axes (titles and letters are added by the layout)
# ============================================================================================================
# ---------------------------------------------------------------- row 1: toy example, exact (environment-independent)
def _anatomy(ax, C, k):
    r = C["row1"][k]; an, st = r["an"], r["st"]; t = np.arange(F.T_ANATOMY + 1); base = -an["Lam"]; mid = base + an["D"]
    ax.axhline(0, color=F.AXIS, lw=0.6, zorder=1)
    ax.fill_between(t, base, mid, color=pastel(F.ORANGE), lw=0, zorder=2)
    if st["k"]: ax.fill_between(t, mid, an["FR"], color=pastel(F.BLUE), lw=0, zorder=2)
    theory(ax, t, base, F.AQUA); theory(ax, t, an["FR"], F.INK, lw=F.LW * 1.15)
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats"); ax.set_xlim(0, F.T_ANATOMY); ax.set_xticks([0, 100, 200, 300]); decimals(ax, 1)
    return an


def p_anatomy_k0(ax, C):
    """E[FR_t] = Joint term + distraction term (Proposition 1(b)) for the trap-free table; inset: E[FR_t] magnified."""
    an = _anatomy(ax, C, "a"); ax.set_ylim(-1.15, 0.95); ax.set_yticks([-1.0, -0.5, 0.0, 0.5])
    ax.legend(handles=[h_line(F.INK, r"$\mathbb{E}[\mathrm{FR}_t]$ = sum of"), h_line(F.AQUA, r"Joint term $-\Lambda_t$"),
                       Patch(color=pastel(F.ORANGE), lw=0, label=r"distraction $\mathbb{E}[\mathcal{D}_t]$")], loc="upper right")
    SQ = 0.50; ins = ax.inset_axes([1 - SQ / PW - 0.03, 0.045, SQ / PW, SQ / PH]); ins.grid(False)       # a square in the empty lower right
    theory(ins, np.arange(F.T_ANATOMY + 1), an["FR"], F.INK)
    ins.set_xlim(0, F.T_ANATOMY); ins.set_ylim(0, 0.065); ins.set_xticks([0, 100, 200, 300]); ins.set_xticklabels([]); ins.set_yticks([0, 0.05])
    ins.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:.2f}".lstrip("0")))
    ins.tick_params(length=1.6, pad=1.0, labelsize=F.FS["tick"])
    for sp in ins.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)


def p_anatomy_k1(ax, C):
    """As (a) for the table with one trapped joint realization: the trap term grows linearly."""
    _anatomy(ax, C, "b"); ax.set_ylim(-1.25, 2.25); ax.set_yticks([-1, 0, 1, 2])
    ax.legend(handles=[Patch(color=pastel(F.BLUE), lw=0, label=r"trap term $\mathbb{E}[\mathcal{T}_t]$")], loc="upper left")


def p_time_scale(ax, C):
    """No trap: E[FR_t] returns to 0 on a time scale set by the pull delta of the weakest distractor."""
    T2 = F.T_DISTRACTORS; t = np.arange(T2 + 1)
    for e, col in zip(C["row1"]["d"], F.ORANGES3): theory(ax, t, e["efr"][:T2 + 1], col)
    ax.legend(handles=[h_line(col, f"{e['st']['delta']:.2f}") for e, col in zip(C["row1"]["d"], F.ORANGES3)], title=r"Pull $\delta$ of the weakest distractor",
              loc="upper right", ncol=3, handlelength=1.1, columnspacing=0.7, alignment="left")
    ax.set_ylim(0, 0.1); ax.set_yticks([0, 0.02, 0.04, 0.06, 0.08]); decimals(ax, 2); ax.set_xlim(0, T2); ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)")


def _toy_qstar(C):
    E0, E1 = C["row1"]["a"]["efr"], C["row1"]["b"]["efr"]; share = C["row1"]["b"]["st"]["k"] / C["row1"]["b"]["ell"].size
    w_star, t_star = F.mixture_threshold(E0, E1); q_star = w_star * share
    assert np.isclose(q_star, C["A"]["toy_theory"]["q_star"]) and t_star == C["A"]["toy_theory"]["t_star"], "the two scripts disagree on q*"
    return E0, E1, share, q_star


def p_toy_mixture(ax, C):
    """Corollary 1: a fraction q of the episodes from table (b), the rest from (a); the expected curve dips iff q < q*."""
    E0, E1, share, q_star = _toy_qstar(C); t = np.arange(len(E0)); hnd = []
    labels = {0.0: r"$q=0$: returns to 0", 0.5: r"$q^*\!/2$: dips, then rises", 1.0: r"$q^*$", 2.0: r"$2q^*$: rises from $t=0$"}
    for r in (0.0, 0.5, 1.0, 2.0):
        w = r * q_star / share; kw = DASH if r == 1.0 else {}
        theory(ax, t[1:], ((1 - w) * E0 + w * E1)[1:], QCOL[r], **kw); hnd.append(h_line(QCOL[r], labels[r], **dict(kw)))
    ax.set_xscale("log"); ax.set_xlim(1, F.T_MIXTURE); ax.set_ylim(-0.006, 0.28); ax.set_yticks([0, 0.1, 0.2]); decimals(ax, 1)
    ax.xaxis.set_major_locator(LogLocator(numticks=5)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.axhline(0, color=F.AXIS, lw=0.6, zorder=1)
    ax.legend(handles=hnd, loc="upper left", alignment="left", handlelength=1.6, borderaxespad=0.15)
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)")


def p_toy_critical(ax, C):
    """Corollary 2 at the critical step t* (where q*_t is largest): P(an average of N episodes decreases there), exact law of the
    increment (FFT up to 10^6 episodes, saddlepoint beyond): -> 1 below q*, 1/2 at q*, -> 0 above, slower the closer q is to q*."""
    th = C["A"]["toy_theory"]; hnd = []
    for k, r in enumerate((0.5, 1.0, 1.1, 2.0)):
        kw = DASH if r == 1.0 else {}
        theory(ax, th["Ns"], th["p_star"][th["ratios"].index(r)], QCOL[r], **kw); hnd.append(h_line(QCOL[r], qlab(r, k == 0), **dict(kw)))
    log_n_axis(ax, 1e3, 1e8, every=2); prob_axis(ax, 1.36)
    ax.legend(handles=hnd, loc="upper left", ncol=2, columnspacing=0.9, handlelength=1.5, borderaxespad=0.1)
    ax.set_ylabel(r"P(dip at step $t^*$)")


# ---------------------------------------------------------------- row 1 since 11-13 night: the Cognitive Gridworld with ONE observable, exact AND simulated
# (John: "yes please rebuild row 1 and panel q this way.  I think it looks best to avoid having to write 'toy' example."  The tables come
#  from the paper's generator at R = 3 with one observable, picked by a stated rule: fr_theory_additions.build_small.)
def _sw_anatomy(ax, C, key):
    """E[FR_t] as the stack of the three terms of Proposition 1(a) of the SHORT theory text (v20, 11-14), in the one-observable
    Gridworld: E[FR_t] = t E[Delta] + N~_t - Lambda_t, with Lambda_t the Joint observer's log loss on the optimal action (line -Lambda_t),
    N~_t the Naive observer's log loss on the action it converges to (orange band) and t E[Delta] the linear term (blue band, absent
    without a trap).  Until v19 the bands were the distraction and trap terms of the old Prop. 1(b) (the same Naive log loss on the
    optimal action, split differently; cache keys D, T): without a trap N~_t = E[D_t], so (a) is unchanged.  Exact sums; markers:
    100,000 simulated episodes, on the two LINES (the bands are differences of the lines): E[FR_t] every tenth of the axis, the Joint
    term on the log steps of its rise (22, 46, 100, 215, 464: on the flat part it would sit under the markers of E[FR_t])."""
    S = C["A"]["small"]; e = S["an"][key]; an, st = e["an"], e["st"]; T = len(an["FR"]) - 1; t = np.arange(T + 1); base = -an["Lam"]; mid = base + an["N"]
    assert np.abs(an["FR"] - (t * st["Delta"].mean() + an["N"] - an["Lam"])).max() < 1e-9, "E[FR_t] = t E[Delta] + N~_t - Lambda_t fails"
    ax.axhline(0, color=F.AXIS, lw=0.6, zorder=1)
    cj, cn, cl = (acols()["joint"], acols()["naive"], acols()["linear"]) if DECLUTTER >= 13 else (F.AQUA, pastel(F.ORANGE), pastel(F.BLUE))   # (13: new palette)
    cf, cj = fcols()                                                                       # (16: E[FR_t] in the Joint term's colour, and back)
    ax.fill_between(t, base, mid, color=cn, lw=0, zorder=2)
    if st["k"]: ax.fill_between(t, mid, an["FR"], color=cl, lw=0, zorder=2)
    theory(ax, t, base, cj); theory(ax, t, an["FR"], cf, lw=F.LW * 1.15)
    sm = S["sims"][("free" if key == "a" else "one", S["lam"])]; ts = S["ts"]; mf = np.isin(ts, S["t_lin"]); mj = np.isin(ts, S["t_log"]) & (ts >= 20) & (ts <= T // 2)
    simulated(ax, ts[mj], -sm[mj, 2], 2 * sm[mj, 3], cj); simulated(ax, ts[mf], sm[mf, 0], 2 * sm[mf, 1], cf)
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats" if key == "a" else ""); ax.set_xlim(0, T); ax.set_xticks(np.arange(0, T + 1, 200) if DECLUTTER >= 12 else np.linspace(0, T, 5)); decimals(ax, 1)   # (b): as (a); 12: round hundreds
    return S, an, sm, mf


def p_sw_anatomy_k0(ax, C):
    """The trap-free interaction set (lambda = 2): E[FR_t] = Naive term - Joint term (N~_t - Lambda_t); it peaks at .097 nats at step 220 and is back at
    .072 at step 500, .031 at 1,000, 1e-3 at 3,000 (the return to zero is on the log axes of the third and fourth panels; 500 steps keep
    the two terms, which resolve within 200 steps, legible).  Inset: E[FR_t] magnified, with every second marker."""
    S, an, sm, mf = _sw_anatomy(ax, C, "a"); ax.set_ylim(-1.15, pr(0.95, 1.65)); ax.set_yticks([-1.0, -0.5, 0.0, 0.5]); T = len(an["FR"]) - 1
    if DECLUTTER >= 4:                                                                     # John 12-19: no inset, the key at the lower
        ax.set_ylim(*(A5_YLIM if DECLUTTER >= 5 else (-1.15, 0.3)))                  # right, a shorter y range (5: the bump larger,
                                                                                           # the Joint term's first steps below the axis)
        eq = DECLUTTER >= 5                                                                # 5: the sum as an equation (narrower: the key
        c13 = DECLUTTER >= 13
        if DECLUTTER >= 17:                                                                # 17 (John 12-20: "put naive term above joint term,
            ax.legend(handles=[h_both(fcols()[0], r"$\mathbb{E}[\mathrm{FR}_t]$"), Patch(color=acols()["naive"], lw=0, label="Naive term"),   # ... we dont
                               h_both(fcols()[1], "Joint term")], loc="lower right", handlelength=0.75, handletextpad=0.3, borderaxespad=0.05,   # need the
                      labelspacing=0.16)                                                   # '=' or '+'")
        else: ax.legend(handles=[h_both(fcols()[0], r"$\mathbb{E}[\mathrm{FR}_t]$ =" if eq else r"$\mathbb{E}[\mathrm{FR}_t]$ = sum of"), h_both(fcols()[1], "Joint term"),
                           Patch(color=acols()["naive"] if c13 else pastel(F.ORANGE), lw=0, label="+ Naive term" if eq else "Naive term")], loc="lower right", handlelength=0.75,
                  handletextpad=0.3, borderaxespad=0.05 if eq else 0.1, labelspacing=0.16 if eq else None)                                    # clear of the Joint term's first steps)
        if eq:                                                                             # markers beyond the shorter y range left out
            lo_, hi_ = A5_YLIM                                                             # (they are drawn unclipped)
            for ln in ax.lines:
                if ln.get_marker() == "o" and not ln.get_clip_on():
                    x_, y_ = (np.asarray(v, float) for v in ln.get_data()); keep = (y_ >= lo_) & (y_ <= hi_); ln.set_data(x_[keep], y_[keep])
        return
    ax.legend(handles=[h_both(F.INK, r"$\mathbb{E}[\mathrm{FR}_t]$ = sum of"), h_both(F.AQUA, "Joint term"),
                       Patch(color=pastel(F.ORANGE), lw=0, label="Naive term")], loc="upper right",
              handlelength=0.75 if DECLUTTER >= 3 else pr(1.7, 1.3), handletextpad=0.3 if DECLUTTER >= 3 else None,
              borderaxespad=0.05 if DECLUTTER >= 3 else None)                                  # (3: clear of the y axis)
    w, h = axsize(ax); IW, IH = pr((0.70, 0.50), (0.42, 0.24)); ins = ax.inset_axes([1 - IW / w - 0.03, 0.045, IW / w, IH / h]); ins.grid(False)       # in the empty lower right
    theory(ins, np.arange(T + 1), an["FR"], F.INK); m2 = mf & (S["ts"] % (2 * S["t_lin"][0]) == 0); simulated(ins, S["ts"][m2], sm[m2, 0], 2 * sm[m2, 1], F.INK)
    tick = float(f"{an['FR'].max():.1g}"); ins.set_xlim(0, T); ins.set_ylim(0, 1.3 * max(an["FR"].max(), tick)); ins.set_xticks(np.linspace(0, T, 5)); ins.set_xticklabels([]); ins.set_yticks([0, tick])
    ins.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "0" if v == 0 else f"{v:g}".lstrip("0")))
    ins.tick_params(length=1.6, pad=1.0, labelsize=F.FS["tick"])
    for sp in ins.spines.values(): sp.set_visible(True); sp.set_linewidth(0.5)


def p_sw_anatomy_k1(ax, C):
    """The interaction set with one trapped joint realization of nine (lambda = 2): the linear term t E[Delta] (Delta = .0335 at the
    trapped realization: E[Delta] = .0037 nats a step)."""
    S, an, sm, mf = _sw_anatomy(ax, C, "b"); top = an["FR"].max(); ax.set_ylim(-1.25, (1.08 if DECLUTTER >= 4 else pr(1.22, 1.5)) * top)
    if DECLUTTER >= 5: ax.set_ylim(*(K1_YLIM6 if DECLUTTER >= 6 else (-1.25, 2.05))); ax.set_ylabel("nats")   # (John 12-19: "nats" into the
                                                                                           # tick region, as (a); 6: the band taller for its label)
    ax.set_yticks(np.arange(-1, top + 0.5, 1.0)); decimals(ax, 0 if DECLUTTER >= 6 else 1)   # (6: integers, narrower: row 1's pair closer)
    if DECLUTTER >= 6 and LIN6 == "key2":                                                  # the key on two lines (the panel is narrower)
        ax.legend(handles=[Patch(color=acols()["linear"] if DECLUTTER >= 13 else pastel(F.BLUE), lw=0, label=("" if DECLUTTER >= 18 else "linear term " if DECLUTTER >= 17 else "linear term\n")   # (17: John,
                                 + r"$t\,\mathbb{E}[\Delta]$")], loc="lower right", borderaxespad=0.1, handlelength=0.75, handletextpad=0.3,   # "make the linear term
                  **(dict(handleheight=2.2) if 16 <= DECLUTTER < 17 else {}))                       # legend 1 line": the panels are wider)   # (16: John, "the label
                                                                                           # looks a little wonky": the swatch as tall as its two lines)
        return
    if DECLUTTER >= 6:                                                                     # the band named inside it, along E[FR_t] (its
        T = len(an["FR"]) - 1; (x1, y1), (x2, y2) = ax.transData.transform([(0.4 * T, an["FR"][int(0.4 * T)]), (0.9 * T, an["FR"][int(0.9 * T)])])   # top edge; the
        ang = np.arctan2(y2 - y1, x2 - x1); t0 = int(LIN6_AT * T); off = LIN6_OFF * np.array([np.sin(ang), -np.cos(ang)])   # key no longer fits the
        ax.annotate(r"linear term $t\,\mathbb{E}[\Delta]$", (t0, an["FR"][t0]), xytext=tuple(off), textcoords="offset points", color=F.INK,   # narrower panel)
                    fontsize=F.FS["key"], ha="center", va="top", rotation=np.degrees(ang), rotation_mode="anchor", gid="inband")
        return
    ax.legend(handles=[Patch(color=pastel(F.BLUE), lw=0, label=r"linear term $t\,\mathbb{E}[\Delta]$")],
              loc="lower right" if DECLUTTER >= 4 else "upper left", borderaxespad=0.1 if DECLUTTER >= 4 else None,   # (4: as (a))
              handlelength=0.75 if DECLUTTER >= 4 else None, handletextpad=0.3 if DECLUTTER >= 4 else None)


def p_sw_time_scale(ax, C):
    """KEY: a table, each lambda over its delta (the pull of the weakest distractor: caption and Details); no y label (as d).
    No trap: the interaction set of the first panel at three likelihood temperatures.  The bump of E[FR_t] comes later the smaller the
    pull delta of the weakest distractor: delta = .0012 / .031 / .125 at lambda = 1 / 2 / 3, peak at step 7,079 / 224 / 40 (peak step x
    delta = 8.7 / 6.8 / 5.0; the hand-built tables it replaces: 4.9-5.3 by design).  Log-log: the bumps are .26 / .097 / .013 nats high.
    Markers: 100,000 simulated episodes per temperature, three steps per decade, where above the axis floor and above 2 SEM.
    The title says "~", not "proportional to" (independent check 11-13): the peak step goes as delta^-1.12 over the 102-fold range of
    delta, and the temperature changes the height of the bump too, so the panel cannot isolate delta as the hand-built tables did."""
    S = C["A"]["small"]; hnd = []; floor = 1e-4; dl = lambda d: f"{d:.1g}" if d < 0.01 else f"{d:.2f}"
    for i, (lam, col) in enumerate(zip(S["lams"], F.VIOLETS3)):
        T_ = S["temp"][lam]; theory(ax, S["tl"], np.maximum(T_["efr"], 1e-300), col); sm = S["sims"][("free", lam)]
        m = np.isin(S["ts"], S["t_log"]) & (sm[:, 0] > 2 * sm[:, 1]) & (sm[:, 0] > floor); simulated(ax, S["ts"][m], sm[m, 0], 2 * sm[m, 1], col, clip=True)
        hnd += ([h_both(col, (r"$\lambda=" if i == 0 else "$") + f"{lam:g}$" + (r", $\delta=" if i == 0 else ", $") + dl(T_["st"]["delta"]) + "$")] if CTX.get("print") else
                [h_both(col, (r"$\lambda=" if i == 0 else "$") + f"{lam:g}$"), Line2D([], [], ls="none", label=(r"$\delta=" if i == 0 else "$") + dl(T_["st"]["delta"]) + "$")])
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.8, 1.3 * S["tl"][-1]); ax.set_ylim(floor, pr(40, 3e3)); ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1e0])
    ax.xaxis.set_major_locator(LogLocator(numticks=6)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    if CTX.get("print"):                                                                   # a grid line every decade, a label every second (as h)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$\mathdefault{{10^{{{int(round(np.log10(v)))}}}}}$" if round(np.log10(v)) % 2 == 0 else ""))
    ax.legend(handles=hnd, loc="upper left", ncol=pr(3, 1), handlelength=1.1, columnspacing=1.0, handletextpad=0.3, labelspacing=0.12)   # a table: each lambda over its
    ax.set_xlabel("step $t$")                                                              # delta, the pull of the weakest distractor (caption, Details); y as (d)
    if DECLUTTER >= 13:                                                                    # 13 (John 12-20: "panel b can borrow the legend style
        ax.get_legend().remove(); ax.set_ylim(floor, B13_TOP); ax.set_ylabel("nats")        # from panel e"): delta in a column, top to bottom as
        items = sorted(((S["temp"][lam]["efr"].max(), rf"${dl(S['temp'][lam]['st']['delta'])}$", col) for lam, col in zip(S["lams"], F.VIOLETS3)), reverse=True)
        colour_key_v(ax, r"$\delta$", [(t_, c_) for _, t_, c_ in items], loc="upper left")   # the bumps stand (the highest first)
        return
    if DECLUTTER >= 5:                                                                     # John 12-19 ("polish the ylabel and yticks ...
        ax.get_legend().remove(); ax.set_ylim(floor, 10); ax.set_ylabel("nats")             # improve the legend ... do we need delta"): each
        for i, (lam, col) in enumerate(zip(S["lams"], F.VIOLETS3)):                        # bump named by its delta (the margin of the
            efr = S["temp"][lam]["efr"]; k = int(np.argmax(efr))                            # distractors; lambda in the caption, colours as
            full, off, ha = C5_DLAB[i]; d = dl(S['temp'][lam]['st']['delta'])           # in (g))
            ax.annotate(rf"$\delta={d}$" if full else rf"${d}$", (S["tl"][k], efr[k]), xytext=off, textcoords="offset points",
                        color=col, fontsize=F.FS["key"], ha=ha, va="bottom")
        return
    if DECLUTTER >= 4 and CTX["ylab"]:                                                     # (John 12-19: "panel c needs a ylabel"),
        ax.set_ylabel(r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)")                              # ((b)'s key moved down out of its way)


def p_sw_mixture(ax, C):
    """Corollary 1: a fraction q of the episodes is trapped (a fraction 9 q of them in the one-trap interaction set, the rest in the
    trap-free one); the expected curve dips iff q < q* = .00324 (critical step 435; the dip of q*/2 spans steps 264-971).  Markers: the
    two sets' simulated means (100,000 episodes each) mixed in the same proportions, so the four rows of markers share their noise."""
    S = C["A"]["small"]; tl = S["tl"]; E0, E1 = S["temp"][S["lam"]]["efr"], S["E1l"]; sa, sb = S["sims"][("free", S["lam"])], S["sims"][("one", S["lam"])]
    xmax = 10 ** 4; m = np.isin(S["ts"], S["t_log"]) & (S["ts"] >= 2) & (S["ts"] <= xmax); hnd = []
    labels = {0.0: r"$q=0$: returns to 0", 0.5: r"$q^*\!/2$: dips", 1.0: r"$q^*$", 2.0: r"$2q^*$: never dips"}
    if CTX.get("print"): labels = {0.0: r"$q=0$", 0.5: r"$q^*\!/2$", 1.0: r"$q^*$", 2.0: r"$2q^*$"}   # (the title: "Dips only if q < q*")
    for r in (0.0, 0.5, 1.0, 2.0):
        w = r * S["w_star"]; kw = dict(DASH) if r == 1.0 else dict(lw=F.LW)
        theory(ax, tl, (1 - w) * E0 + w * E1, QCOL[r], **kw)
        simulated(ax, S["ts"][m], (1 - w) * sa[m, 0] + w * sb[m, 0], 2 * np.hypot((1 - w) * sa[m, 1], w * sb[m, 1]), QCOL[r], clip=True)
        hnd.append(Line2D([], [], color=QCOL[r], marker="o", ms=SIM_MS, mfc=QCOL[r], mec="white", mew=0.5, label=labels[r], **kw))
    ax.set_xscale("log"); ax.set_xlim(0.8, 1.3 * xmax); ax.set_ylim(-0.012, 0.52); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4]); decimals(ax, 1)
    ax.xaxis.set_major_locator(LogLocator(numticks=6)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.axhline(0, color=F.AXIS, lw=0.6, zorder=1)
    ax.legend(handles=hnd[::-1] if DECLUTTER >= 11 else hnd, loc="upper left", alignment="left", handlelength=1.9, borderaxespad=0.15)   # (11: kept: its dashed q* needs a line
                                                                                           # sample, and a black q* read as the key's head;
                                                                                           # top to bottom as the curves stand, as every key)
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats" if DECLUTTER >= 5 else r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)")   # (5: the row title names it)


def p_sw_critical(ax, C):
    """Corollary 2 at the critical step t* of the mixtures of the previous panel: P(an average of N episodes decreases there).  Exact law
    of the average increment (FFT up to 10^6 episodes, saddlepoint beyond; the two agree to five decimals at 10^6): -> 1 below q*, 1/2
    at q*, -> 0 above, slower the closer q is to q*.  Markers: 2,000 simulated averages per N, the N episodes of an average drawn as the
    numbers that fall on each outcome (one multinomial draw; checked against episode-by-episode simulation at N = 1,000); 52 markers,
    |z| <= 2.2."""
    S = C["A"]["small"]; hnd = []; ms = S["sim_Ns"] >= 1e3
    for k, r in enumerate((0.5, 1.0, 1.1, 2.0)):
        i = S["ratios"].index(r); kw = dict(DASH) if r == 1.0 else dict(lw=F.LW)
        theory(ax, S["Ns"], S["p_star"][i], QCOL[r], **kw); simulated(ax, S["sim_Ns"][ms], S["sim"][i][ms], 2 * S["sim_se"][i][ms], QCOL[r], clip=True)
        hnd.append(Line2D([], [], color=QCOL[r], marker="o", ms=SIM_MS, mfc=QCOL[r], mec="white", mew=0.5, label=qlab(r), **kw))
    log_n_axis(ax, 7e2, 1.5e9, every=2); prob_axis(ax, PROB_TOP)
    ax.legend(handles=hnd, loc="upper center", ncol=4, columnspacing=0.6, handlelength=0.8, handletextpad=0.3, borderaxespad=0.1)   # q, as multiples of q*
    ax.set_ylabel("P(dip)")


# ---------------------------------------------------------------- row 2: Cognitive Gridworld, the expected curve
def _meansd(ax, C, lam):
    """Propositions 1(c) and 2(c): mean and s.d. of FR_t across episodes.  Theory (tables alone, at the simulated episodes' own joint
    realizations): t E[Delta] and sqrt(t^2 Var(Delta) + t E[v]) (the line omits the bounded remainder of eq. fr_linear, a fraction of a
    nat).  Simulation: mean and mean +- s.d. over 2,000 sets x 50 episodes (2 SEM by resampling sets)."""
    SP = C["D"]["spread"][lam]; col = F.VIOLETS3[LAMS.index(lam)]; t = np.r_[0, SP["t"]]; m = np.r_[0, SP["mean_th"]]; s = np.r_[0, SP["th"]]
    ax.axhline(0, color=RED, lw=RED_LW, zorder=2.6)
    ax.fill_between(t, m - s, m + s, color=col, alpha=0.15, lw=0, zorder=2)
    for e in (m - s, m + s): theory(ax, t, e, col, lw=F.LW * 0.5)
    theory(ax, t, m, col)
    simulated(ax, SP["tm"], SP["mean_m"], 2 * SP["mean_se"], col)
    for v, e in (("lo_m", "lo_se"), ("hi_m", "hi_se")): simulated(ax, SP["tm"], SP[v], 2 * SP[e], col)
    ext = [(S["mean_th"] + S["th"]).max() for S in C["D"]["spread"].values()] + [S["hi_m"].max() for S in C["D"]["spread"].values()]
    low = [(S["mean_th"] - S["th"]).min() for S in C["D"]["spread"].values()] + [S["lo_m"].min() for S in C["D"]["spread"].values()]
    top, bot = max(ext), min(low)                                                      # shared by the three panels (John 11-11)
    ax.set_xlim(0, C["cfg"]["T"]); ax.set_xticks(np.arange(0, C["cfg"]["T"] + 1, 100)); ax.set_ylim(bot - 0.06 * (top - bot), top + 0.06 * (top - bot))
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"$\mathrm{FR}_t$ (nats)")
    if lam == LAMS[0]:
        ax.legend(handles=[h_both(col, "mean"), (Patch(facecolor=col, alpha=0.15, edgecolor=col, lw=0.5), h_dot(col, ""))], labels=["mean", r"mean $\pm$ s.d."],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="upper left", handlelength=2.2, borderaxespad=0.15)


def p_meansd_1(ax, C): _meansd(ax, C, LAMS[0])
def p_meansd_2(ax, C): _meansd(ax, C, LAMS[1])
def p_meansd_3(ax, C): _meansd(ax, C, LAMS[2])


# THE MAIN TEXT'S REGIME (John 11-13: "in the caption, can you please clarify when a panel is the setting of the paper?  For example, do we
# see anywhere that the probability of a dip is vanishingly small in the paper's regime?  Maybe panel t?").  The manuscript's environment
# (its Environment Hyperparameters): d_o = 5, R = 10, lambda = 2, T = 30 steps; its test batches hold 8,000 trajectories (caption of its
# learning-dynamics figure; the comparison of the two observers, compare_sanity.py, uses 10,000): the "episodes" of this figure.  Marked
# by dashed vertical lines: d_o in (l), the batch in (r), the horizon in (s) (letters of the 11-14 layout).  At N = 8,000 the Chernoff bound on a dip within 30 steps
# is 30 exp(-N I) = 7e-53, and every band of (s) is at zero in theory (q = .2: 2e-10 at N = 10^4) and simulation.
MAIN = dict(d_o=5, N=8000, T=30)
MAIN_LINE = dict(color=F.MUTED, lw=0.9, ls=(0, (2, 1.6)), zorder=1)                    # (0.6 pt until the marks of s and t: too faint at 69%)
MAIN_LINE_0 = dict(MAIN_LINE)


OBS_RS = (2, 3, 4, 5)        # (j): realizations per variable drawn (John 11-12: "can we try 2,3,4,5?"; 10 and 20 are in the caches too)


def p_observables(ax, C):
    """E[Delta] (tables) against late simulated slopes, by number of observables d_o, for OBS_RS realizations per variable (10,000
    interaction sets x 100 episodes per point, slope between steps 10,000 and 20,000).  R = 5, 10, 20: fr_theory.build_optimum; R = 2, 3,
    4 (John 11-12: "add R=2", then "can we try 2,3,4,5?" in place of 2, 5, 10, 20): fr_theory_additions.build_opt_more, the same point
    function.  E[Delta] peaks at d_o = 1 / 2 / 2 / 3 for R = 2 / 3 / 4 / 5 (.0061 / .025 / .041 / .054 nats a step) and falls with more
    observables: .0017 / .018 / .036 / .051 at d_o = 5, 0 / .0004 / .0067 / .019 at d_o = 30.  Fewer realizations, fewer traps: the sets
    without any trap are 88 / 36 / 7% at d_o = 5 for R = 2 / 3 / 4, and with R = 2 no set of the 10,000 has one from d_o = 25 on.
    Simulated slopes: within 1.7% of E[Delta] wherever E[Delta] > .001 (43 of the 52 points) and within 0.7 s.e. at every point (largest
    relative deviation 4%, at R = 2, d_o = 20, where E[Delta] = 1.2e-5 +- 0.6e-5).  Dashed vertical line: the Gridworld's five observables."""
    xs = np.array(C["cfg"]["OPT_DOS"]); OP = {**C["A"]["opt_more"], **C["D"]["opt"]}; OP = {k: v for k, v in OP.items() if k[0] in OBS_RS}
    assert sorted({k[0] for k in OP}) == sorted(OBS_RS) and len(OBS_RS) == len(GRAYS4)
    xm = xs[on_log_grid(xs, DOUBLING)]                                                # markers at d_o = 1, 2, 4, 8, 15, 30
    for R_, col in zip(OBS_RS, GRAYS4):
        theory(ax, xs, [OP[(R_, d)]["ed"][0] for d in xs], col)
        simulated(ax, xm, [OP[(R_, d)]["slope"][0] for d in xm], [2 * OP[(R_, d)]["slope"][1] for d in xm], col)
    top_l = 1.5 if DECLUTTER >= 2 else pr(1.32, 1.6)                                     # DECLUTTER 2: the key in the empty upper right, the line as high
    ax.axvline(MAIN["d_o"], ymax=pr(0.84, 0.6) * pr(1.32, 1.6) / top_l, **MAIN_LINE)     # the main text's five observables (ends under the key)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10, 30]); ax.set_xticklabels(["1", "2", "5", "10", "30"]); ax.set_xlim(0.9, 33)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, top_l * max(max(v["ed"][0], v["slope"][0]) for v in OP.values()))  # from the curves drawn
    if DECLUTTER >= 2:
        ax.set_yticks([0, 0.05]); decimals(ax, 2)
        if DECLUTTER >= 11:                                                                # 11: as (k): R's values in their colours, the top
            if DECLUTTER >= 12: colour_key(ax, r"$R=$", [(f"${R_}$", col) for R_, col in list(zip(OBS_RS, GRAYS4))[::-1]], loc="upper right")   # 12: one row
            else: colour_key_grid(ax, r"$R=$", [(f"${R_}$", col) for R_, col in list(zip(OBS_RS, GRAYS4))[::-1]], ncol=2, loc="upper right")   # curve first
        else: ax.legend(handles=rowwise([h_line(col, (r"$R=" if i == 0 else "$") + f"{R_}$", lw=KEY_LW) for i, (R_, col) in enumerate(zip(OBS_RS, GRAYS4))], 2), loc="upper right", ncol=2,
                  columnspacing=0.6, handlelength=0.9, handletextpad=0.3, borderaxespad=0.05)
    else:
        ax.legend(handles=rowwise([h_both(col, (r"$R=" if i == 0 else "$") + f"{R_}$") for i, (R_, col) in enumerate(zip(OBS_RS, GRAYS4))], 2), loc=pr("upper center", "upper right"), ncol=pr(4, 2),
                  columnspacing=0.7, handlelength=1.2, handletextpad=0.3, borderaxespad=0.1)
    ax.set_xlabel(r"observables $d_o$")
    ax.set_ylabel(UNIT12 if DECLUTTER >= 12 else "nats" if DECLUTTER >= 5 else (DFR if DECLUTTER >= 4 else pr(r"$\mathbb{E}[\Delta]$ (nats / step)", "nats / step")))   # (5: the title names it)


def p_linear(ax, C):
    """Proposition 1(c): E[FR_t] follows t E[Delta] (theory: tables alone) at every lambda; simulation: 2,000 sets x 50 episodes per
    lambda (fig_fr_theory e, back as j 11-11 late: John, after two other j's, "look back at past plots for an idea of something good")."""
    D, S, T = C["D"], C["summary"], C["cfg"]["T"]; tt = D["tt"]; tm = np.arange(T // 10, T + 1, T // 10) - 1; pts = []; top = 0.0
    for lam, col in zip(LAMS, F.VIOLETS3):
        cv = D["curve"][lam]; line = np.r_[0, tt] * S[lam]["EDelta"]
        theory(ax, np.r_[0, tt], line, col); simulated(ax, tt[tm], cv["mean"][tm], 2 * cv["se"][tm], col)
        pts += [np.c_[np.r_[0, tt], line], np.c_[tt[tm], cv["mean"][tm] + 2 * cv["se"][tm]]]; top = max(top, cv["mean"][-1] + 2 * cv["se"][-1], T * S[lam]["EDelta"])
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats" if DECLUTTER >= 4 else r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)"); ax.set_xlim(0, T)   # (4: the title
    ax.set_xticks(np.arange(0, T + 1, 100))                                                # names E[FR_t])
    if DECLUTTER >= 12:                                                                    # 12: as (o): a column at the upper left, top to
        colour_key_v(ax, r"$\lambda$", [(rf"${lam:g}$", col) for lam, col in list(zip(LAMS, F.VIOLETS3))[::-1]], loc="upper left")   # bottom as the lines
        ax.set_ylim(0, 1.07 * top)
        return {}
    if DECLUTTER >= 2:                                                                     # each line named at its end, above it
        for lam, col in zip(LAMS, F.VIOLETS3):
            ax.annotate(rf"$\lambda={lam:g}$", (0.97 * T, 0.97 * T * S[lam]["EDelta"]), xytext=(0, 3.5), textcoords="offset points", color=col, **LAB)
        ax.set_ylim(0, 1.2 * top)
        return {}
    leg = ax.legend(handles=[h_both(col, s) for s, col in zip(LAM_LABELS, F.VIOLETS3)], loc="upper left", ncol=3, columnspacing=0.8, handlelength=1.3)
    ax.set_ylim(0, 1.07 * top)
    return dict(headroom=([leg], pts))


def p_grid_mixture(ax, C):
    """DROPPED 11-12 (John: "very misleading"): NOT the Gridworld's own expected curve (its q = .47 never dips) but its simulated untrapped
    (U) and trapped (W) curves mixed at made-up trapped fractions, as the toy of (d): (1 - q) U_t + q W_t, lambda = 2,
    for q relative to the simulated threshold q* (windows of 3 grid steps) and the Gridworld's own q."""
    G = C["A"]["grid"][C["cfg"]["LAM_MAIN"]]; Cm = A.components(G); TS = np.asarray(G["TS"]); qs = AP.window_threshold(G, AP.WINDOW)["q_star"]; hnd = []
    sh = on_log_grid(TS, DOUBLING)                                                     # t = 1, 2, 4 ... 7943 (of 70 simulated steps)
    for k, (r, q) in enumerate([(0.0, 0.0), (0.5, 0.5 * qs), (1.0, qs), (2.0, 2 * qs)]):
        col = QCOL[r]; m = (1 - q) * Cm["U"] + q * Cm["W"]; se = np.hypot((1 - q) * Cm["U_se"], q * Cm["W_se"])
        simulated(ax, TS[sh], m[sh], 2 * se[sh], col, filled=r != 1.0, clip=True)
        hnd.append(h_dot(col, qlab(r, k == 0) if r != 1.0 else rf"$q^*\approx{qs:.1g}$", filled=r != 1.0))
    ax.set_xscale("log"); ax.set_xlim(1, A.CFG["GRID_TMAX"]); ax.xaxis.set_major_locator(LogLocator(numticks=5)); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.25); ax.set_yticks([0, 0.5, 1.0]); decimals(ax, 1)
    ax.legend(handles=[hnd[0], hnd[2], hnd[1], hnd[3]], loc="upper left", ncol=2, columnspacing=0.8, handletextpad=0.25, borderaxespad=0.1)   # row-wise order
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"$\mathbb{E}[\mathrm{FR}_t]$ (nats)")


# ---------------------------------------------------------------- row 3: one step of single episodes and of averages
def _step(ax, C, lam):
    """Proposition 2(a): the law of one step X of a trapped episode (tables alone) against the first simulated step after step 10,000
    (2,000 interaction sets x 150 episodes, its trapped episodes), shared bins and axes across lambda; red: zero, where a step is a decrease."""
    ST = C["D"]["step_lam"][lam]; ed = ST["edges"]; mid = 0.5 * (ed[1:] + ed[:-1]); col = F.VIOLETS3[LAMS.index(lam)]
    ax.stairs(ST["dens"], ed, fill=True, color=col, alpha=0.14, lw=0, zorder=2); ax.stairs(ST["dens"], ed, color=col, lw=F.LW, zorder=3)
    simulated(ax, mid, ST["sim"], ST["sim_2se"], col)
    ax.axvline(0, color=RED, lw=RED_LW, zorder=2.6); ax.set_xlim(-ST["xmax"], ST["xmax"])
    top = max(max(S["dens"].max(), S["sim"].max()) for S in C["D"]["step_lam"].values()); ax.set_ylim(0, 1.12 * top)
    ax.text(0.97, 0.97, f"decreases:\n{100 * ST['p_pred']:.0f}% theory\n{100 * ST['p_sim']:.0f}% simulation", transform=ax.transAxes,
            va="top", ha="right", linespacing=1.15, fontsize=F.FS["key"], color=F.INK)
    ax.set_xlabel(r"$\mathrm{FR}_{t+1}-\mathrm{FR}_t$ (nats)"); ax.set_ylabel("density")


def p_step_1(ax, C): _step(ax, C, LAMS[0])
def p_step_2(ax, C): _step(ax, C, LAMS[1])
def p_step_3(ax, C): _step(ax, C, LAMS[2])


def _avg(ax, C, k):
    """Proposition 2(b): the one-step change X-bar_N of an average of N episodes (from step 10,000), interaction sets in the k-th third
    of the trapped fraction (q = that third's share of trapped joint realizations).  Theory (tables alone): mean +- s.d. of X-bar_N =
    mu +- sigma / sqrt(N), mu and sigma the exact moments of one step X; the bulk is above zero once N > (sigma / mu)^2.  Simulation:
    mean +- s.d. over independent groups of N simulated episodes (2 SEM by bootstrap over groups)."""
    FN = C["D"]["fan3"][k]; col = F.BLUES3[k]; mu, sg = FN["mean"], FN["sigma"]; Nf = np.logspace(0, np.log10(1300), 300)
    ax.axhline(0, color=RED, lw=RED_LW, zorder=2.6)
    ax.fill_between(Nf, mu - sg / np.sqrt(Nf), mu + sg / np.sqrt(Nf), color=col, alpha=0.16, lw=0, zorder=2)
    for e in (mu - sg / np.sqrt(Nf), mu + sg / np.sqrt(Nf)): theory(ax, Nf, e, col, lw=F.LW * 0.8)
    for j in (0, 1): simulated(ax, FN["Ns"], FN["msd"][:, j], 2 * FN["msd_se"][:, j], col)
    log_n_axis(ax, 1.0 if DECLUTTER >= 9 else 0.8, 1300); ax.set_ylim(-0.5, J11_TOP if DECLUTTER >= 11 else 0.72)   # (9: John, "remove that empty space at the beginning")
    if DECLUTTER >= 9 and k: ax.set_xticklabels([""] + [t.get_text() for t in ax.get_xticklabels()][1:])   # (its 10^0 would meet the 10^3 of the first); ax.set_yticks([-0.4, -0.2, 0, 0.2, 0.4, 0.6]); decimals(ax, 1)
    ax.set_ylabel((UNIT12 if DECLUTTER >= 12 else "nats" if DECLUTTER >= 5 else DFR if DECLUTTER >= 4 else pr(r"$\widehat{\mathrm{FR}}_{t+1}-\widehat{\mathrm{FR}}_t$ (nats)", "step (nats)"))
                  if k == 0 else "")
    if 5 <= DECLUTTER < 12 and k == 0:                                                     # John 12-19: no key box: the band named beside it (12: title)
        ax.text(*C5_MSD[:2], r"mean $\pm$ s.d.", transform=ax.transData, color=F.INK2, fontsize=F.FS["key"], ha=C5_MSD[2], va="center")
    elif k == 0 and DECLUTTER < 12:                                                        # band = theory, markers = simulation: the figure's key says so
        ax.legend(handles=[(Patch(facecolor=col, alpha=0.16, edgecolor=col, lw=0.8), h_dot(col, ""))], labels=[r"mean $\pm$ s.d."],
                  handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)}, loc="lower right", handlelength=2.2, borderaxespad=0.2)
    qtag(ax, FN["q"], right=DECLUTTER < 11)                                                # (the band is widest at the left; 11: left, as (e, f), (i, j))


def p_avg_lo(ax, C): _avg(ax, C, 0)
def p_avg_mid(ax, C): _avg(ax, C, 1)
def p_avg_hi(ax, C): _avg(ax, C, 2)


# ---------------------------------------------------------------- dips of averaged curves
def p_dips_step(ax, C):
    """P(an average of N episodes decreases at step t) against t, simulated (lambda = 2), against its limiting law (tables alone):
    reached by about step 15; before that dips are rarer."""
    S = C["A"]["steps"]; ts = np.asarray(S["TS"]); sh = on_log_grid(ts, 1 / 3)     # t = 1, 2, 5, 10, 22 ... 10^4 (of 24 simulated steps)
    for i, (N, col) in enumerate(zip(S["Ns"], ROSES3)):
        theory(ax, [0.5, 2e4], [0.5 * (S["law_lo"][i] + S["law_hi"][i])] * 2, col); simulated(ax, ts[sh], S["sim"][i][sh], 2 * S["se"][i][sh], col)
    ax.set_xscale("log"); ax.set_xlim(0.8, 1.3e4); ax.xaxis.set_major_locator(LogLocator(numticks=5)); ax.xaxis.set_minor_formatter(NullFormatter())
    prob_axis(ax, 0.5)
    ax.legend(handles=[h_both(col, (r"$E=" if i == 0 else "$") + f"{N}$") for i, (N, col) in enumerate(zip(S["Ns"], ROSES3))], loc="upper left", ncol=3,
              columnspacing=0.8, handlelength=1.3, borderaxespad=0.1)
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"P(dip at step $t$)")


U_TS = (1, 10, 100, 10 ** 4)                                                           # (o): horizons (John 11-11: only lines the simulation covers)
GREENS4U = ["#4fb886", "#2a9566", "#11704a", "#044a30"]                                  # = fr_theory.GREENS4


def _cloglog_curve(Ns, P, Nf):
    """P(N) between the N of the theory grid, linear on the complementary log-log scale (as _n_at)."""
    return 1 - np.exp(-np.exp(np.interp(np.log(Nf), np.log(Ns), _cloglog(P))))


def p_dips_T(ax, C):
    """The probability that an average of N episodes decreases within the next T steps, from step 10,000, all interaction sets
    (lambda = 2).  Theory (tables alone; fr_theory_horizon.py): 1 - E_rho[(1 - p_rho)^T].  Simulation (fr_theory_dipsim.py, the same
    population): 2,000 groups for each of 24 N from 10 to 825 (12 per decade), followed for 10^4 steps, the first dip of each kept; every
    second N drawn (six per decade, evenly spaced: John 11-12), where 0 < P < 1 (elsewhere every group dipped, or none, as the lines say).
    John 11-11 night: "a lot more numerical points ... if an analytical line does not have enough numerical points across it, then we
    need to drop the line": T = 10^8 (no simulation reaches it) is dropped.
    N at P = 1/2: 67, 182, 433 for T = 10, 10^2, 10^4."""
    Z = np.load(os.path.join(A.OUT, "horizon_scaling.npz")); Zt = list(Z["Ts"]); S = np.load(os.path.join(A.OUT, "dip_sim.npz")); St = list(S["Ts"])
    Nf = np.logspace(np.log10(8), np.log10(1500), 400); sh = on_log_grid(S["Ns"], 1 / 6, base=10)   # N = 10, 15, 22 ... 681: every second simulated N
    for T_, col in zip(U_TS, GREENS4U):
        theory(ax, Nf, _cloglog_curve(Z["Ns"], Z["Pd"][:, Zt.index(T_)], Nf), col, lw=F.LW if DECLUTTER >= 10 else THIN)   # (10: as (p))
        k = St.index(T_); m = sh & (S["P"][:, k] > 0) & (S["P"][:, k] < 1)
        simulated(ax, S["Ns"][m], S["P"][m, k], 2 * S["se"][m, k], col)
    log_n_axis(ax, 8, 1500); prob_axis(ax, 1.05 if DECLUTTER >= 4 else PROB_TOP)          # (DECLUTTER 2: as published; one row of key fits
    lab = lambda T_: "1" if T_ == 1 else ("10" if T_ == 10 else rf"10^{{{int(np.log10(T_))}}}")   # here but not in (p), and the two share a scale)
    if DECLUTTER >= 10:                                                                    # 10: a column at the right, T in its colours
        log_n_axis(ax, 8, K10_XHI); prob_axis(ax, PROB10)                                 # (top to bottom as the curves stand)
        colour_key_v(ax, r"$T$", [(rf"$10^{{{int(round(np.log10(T_)))}}}$" if DECLUTTER >= 12 else "$" + lab(T_) + "$", col) for T_, col in list(zip(U_TS, GREENS4U))[::-1]])   # (12: 10^x all)
        if CTX["ylab"]: ax.set_ylabel("P(Dip)")
        return
    if DECLUTTER >= 7:                                                                     # 7: one row, T in its colours
        prob_axis(ax, PROB7)
        colour_key(ax, r"$T=$", [("$" + lab(T_) + "$", col) for T_, col in zip(U_TS, GREENS4U)])
        if CTX["ylab"]: ax.set_ylabel("P(Dip)" if DECLUTTER >= 9 else "probability" if DECLUTTER >= 8 else "P(dip)")   # (8: the title names
                                                                                           # P(dip); 9: John, "fit the ylabel into the panel")
        return
    if DECLUTTER >= 5:                                                                     # full width, the key inside on two rows
        prob_axis(ax, PROB5)
        ax.legend(handles=rowwise([h_line(col, (r"$T=" if i == 0 else "$") + lab(T_) + "$", lw=KEY_LW) for i, (T_, col) in enumerate(zip(U_TS, GREENS4U))], 2),
                  loc="upper right", ncol=2, columnspacing=0.5, handlelength=0.6, handletextpad=0.2, borderaxespad=0.1)
        if CTX["ylab"]: ax.set_ylabel("P(dip)")
        return
    if DECLUTTER >= 4:                                                                     # John 12-19: "shrink the ylim down to near 1,
        ax.legend(handles=[h_line(col, "$" + lab(T_) + "$", lw=KEY_LW) for T_, col in zip(U_TS, GREENS4U)], title=r"$T$", loc="upper left",
                  bbox_to_anchor=(1.03, 1.0), ncol=1, handlelength=0.8, handletextpad=0.3, labelspacing=0.12, borderaxespad=0.0, alignment="left")
        if CTX["ylab"]: ax.set_ylabel("P(dip)")                                            # and make the legend a column legend"
        return
    ax.legend(handles=rowwise([h_both(col, (r"$T=" if i == 0 else "$") + lab(T_) + "$", lw=THIN) for i, (T_, col) in enumerate(zip(U_TS, GREENS4U))], 2), loc="upper right", ncol=pr(4, 2),
              columnspacing=0.6, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1)
    if CTX["ylab"]: ax.set_ylabel("P(dip)")                                                                   # (the next panel shares it)


def p_dips_q(ax, C):
    """As (o) for T = 30, by band of the trapped fraction q of the interaction set (John 11-11 late: more curves, a broader range, evenly
    spaced, structured values): 200 sets per band |q - c| < .03, c = .2, .35, .5, .65, .8 (fr_theory_additions.build_qbands; the thirds
    of q = .26 / .49 / .71 before).  Theory (the band's tables): 1 - E_R[(1 - p_R)^30]; simulation: 2,000 episodes per set from step
    10,000, in as many independent groups of N as they allow.  Labels: the band centres; pooled q .205 / .345 / .499 / .650 / .796.
    N at P = 1/2: 839, 258, 112, 53, 22 (0.5, 0.36, 0.33, 0.38 decades apart).  Theory and simulation within 2 SEM except at small N in
    the low bands (q = .2: .918 vs .899 at N = 10, .994 vs .990 at N = 20; q = .35: .988 vs .984 at N = 10): there groups made only of
    untrapped episodes are common ((1 - q)^N = .10 at N = 10), and some untrapped episodes have not settled by step 10,000 (their FR still
    falls, by up to ~2 nats a step), so such a group can dip; the asymptotic theory (Proposition 2: X = 0 at an untrapped joint
    realization) counts it as flat.
    DASHED: the main text's batch of 8,000 (MAIN); the theory lines run to N = 10^4, the simulation to 5,000."""
    hnd = []
    for i, (B, col) in enumerate(zip(C["A"]["qbands"]["bands"], F.BLUES5)):
        theory(ax, B["Nth"], B["theory"], col); simulated(ax, B["Ns"], B["sim"], 2 * B["se"], col)
        hnd.append(h_both(col, ("$q=" if CTX.get("print") and i == 0 else "$") + f"{B['center']:g}$"))   # q (the title says so; print: the key)
    if DECLUTTER >= 10:                                                                    # 10: a column left of the dashed line, q from
        xhi, mtop, kx = (L12_XHI if DECLUTTER >= 12 else L11_XHI, 0.96, L11_KX) if DECLUTTER >= 11 else (1.3e4, P10_MAIN, P10_KX)   # its lightest curve (top) to its darkest
        log_n_axis(ax, 8, xhi); prob_axis(ax, PROB10); ax.axvline(MAIN["N"], ymax=mtop / PROB10, **MAIN_LINE)   # (11: right of the line)
        B = C["A"]["qbands"]["bands"]; cs = list(F.BLUES5)[:len(B)]
        if DECLUTTER >= 12: colour_key_v(ax, r"$q$", [(rf"${b['center']:g}$", c) for b, c in zip(B, cs)], bbox=(kx, 1.0), sep=0.2)   # 12 (John: "the same style
        else: strip_key_v(ax, r"$q$", cs, rf"${B[0]['center']:g}$", rf"${B[-1]['center']:g}$", bbox=(kx, 1.0), **(dict(seg=4.6, gap=1.3, lab_w=9.4) if DECLUTTER >= 11 else {}))   # as in k")
        if CTX["ylab"]: ax.set_ylabel("P(Dip)")
        return
    if DECLUTTER >= 7:                                                                     # 7: one row, q from its darkest curve (left)
        log_n_axis(ax, 8, 1.3e4); prob_axis(ax, PROB7); ax.axvline(MAIN["N"], ymax=0.96 / PROB7, **MAIN_LINE)   # to its lightest
        B = C["A"]["qbands"]["bands"]; cs = list(F.BLUES5)[:len(B)]
        strip_key(ax, rf"$q={B[-1]['center']:g}$", cs[::-1], rf"${B[0]['center']:g}$")
        if DECLUTTER >= 8 and CTX["ylab"]: ax.set_ylabel("P(Dip)" if DECLUTTER >= 9 else "probability")   # 8: its own y label, tick labels
        return
    if DECLUTTER >= 5:                                                                     # full width, the key inside on two rows
        log_n_axis(ax, 8, 1.3e4); prob_axis(ax, PROB5); ax.axvline(MAIN["N"], ymax=0.96 / PROB5, **MAIN_LINE)
        for h in hnd: h.set_marker("None"); h.set_linewidth(KEY_LW)
        ax.legend(handles=rowwise(hnd, 3), loc="upper center", ncol=3, columnspacing=0.3, handlelength=0.55, handletextpad=0.15, borderaxespad=0.1)
        return
    if DECLUTTER >= 4:                                                                     # as (o); narrower, its key in its own column
        b = ax.get_position(); ax.set_position([b.x0, b.y0, b.width - LEG4_W / ax.figure.get_figwidth(), b.height])
        log_n_axis(ax, 8, 1.3e4); prob_axis(ax, 1.05); ax.axvline(MAIN["N"], ymax=0.96 / 1.05, **MAIN_LINE)
        ax.legend(handles=[h_line(col, f"${B['center']:g}$", lw=KEY_LW) for B, col in zip(C["A"]["qbands"]["bands"], F.BLUES5)], title=r"$q$",
                  loc="upper left", bbox_to_anchor=(1.03, 1.0), ncol=1, handlelength=0.8, handletextpad=0.3, labelspacing=0.12, borderaxespad=0.0,
                  alignment="left")
        return
    log_n_axis(ax, 8, 1.3e4); prob_axis(ax, PROB_TOP)                                      # to 10^4: the theory lines end there
    ax.axvline(MAIN["N"], ymax=pr(0.80, 0.62), **MAIN_LINE)                               # the main text's batch (ends under the key): no dips left
    ax.legend(handles=rowwise(hnd, 3), loc="upper center", ncol=pr(5, 3), columnspacing=0.4, handlelength=0.7, handletextpad=0.2, borderaxespad=0.1)   # y as (q)


# ---------------------------------------------------------------- 11-11 latest: by third of q (the sets of o-q), accuracy, synergy, horizon
def _qsd(ax, C, k):
    """Propositions 1(c), 2(c) for the k-th third of q (800 interaction sets, lambda = 2): mean and s.d. of FR_t across episodes.  Theory
    (tables alone, at the simulated episodes' own joint realizations): t E[Delta] and sqrt(t^2 Var(Delta) + t E[v]).  Simulation: 50
    episodes per set from step 0 (2 SEM by resampling sets).  One y-range for the three thirds; red: zero.  No key: the row title says
    "Mean +- s.d. of FR_t" (thick line: the mean; thin lines and band: mean +- s.d.)."""
    Q = C["D"]["by_q"][k]; col = F.BLUES3[k]; t = np.r_[0, Q["t"]]; m = np.r_[0, Q["mean_th"]]; s = np.r_[0, Q["sd_th"]]
    ax.axhline(0, color=RED, lw=RED_LW, zorder=2.6)
    ax.fill_between(t, m - s, m + s, color=col, alpha=0.16, lw=0, zorder=2)
    for e in (m - s, m + s): theory(ax, t, e, col, lw=F.LW * 0.5)
    if DECLUTTER < 12:                                                                     # 12: the band and its edges, as (m, n)
        theory(ax, t, m, col)
        simulated(ax, Q["tm"], Q["mean_m"], 2 * Q["mean_se"], col)
    for v, e in (("lo_m", "lo_se"), ("hi_m", "hi_se")): simulated(ax, Q["tm"], Q[v], 2 * Q[e], col)
    allq = C["D"]["by_q"]; top = max(max((P["mean_th"] + P["sd_th"]).max(), P["hi_m"].max()) for P in allq); bot = min(min((P["mean_th"] - P["sd_th"]).min(), P["lo_m"].min()) for P in allq)
    ax.set_xlim(0, C["cfg"]["T"]); ax.set_xticks(np.arange(0, C["cfg"]["T"] + 1, 100)); ax.set_ylim(bot - 0.06 * (top - bot), top + 0.06 * (top - bot))
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats" if DECLUTTER >= 5 else r"$\mathrm{FR}_t$ (nats)")   # (5: the row title names FR_t)
    if k: ax.set_ylabel("")                                                            # one y label per triplet: the three panels share the range
    qtag(ax, C["D"]["by_q"][k]["q"])
    if 9 <= DECLUTTER < 12 and k == 0 and CTX["inlabel"]:                                  # 9: the band named in the panel, as in (m) (12: the title)
        ax.text(*D9_MSD, r"mean $\pm$ s.d.", transform=ax.transAxes, color=F.INK2, fontsize=F.FS["key"], ha="left", va="top")


def p_qsd_0(ax, C): _qsd(ax, C, 0)
def p_qsd_1(ax, C): _qsd(ax, C, 1)
def p_qsd_2(ax, C): _qsd(ax, C, 2)


def _qstep(ax, C, k):
    """Proposition 2(a) for the k-th third of q: the law of one step X of a trapped episode (the third's tables) against the first
    simulated step after step 10,000 (800 sets x 150 episodes, its trapped episodes); shared bins and axes; red: zero (a decrease).
    NEXT TO ZERO the simulated density lies above the law in the two thirds with the fewer traps (bins [-.1, 0) and [0, .1): +3.7 and
    +6.9 SEM at q = .26, +1.9 and +4.6 at .49, +1.1 and +1.0 at .71; found by the independent check of 11-13).  Checked on the caches
    thirds.pkl / thirds_more.pkl: 1.8 / 1.2 / 0.8% of the trapped episodes have |step| < 1e-3, against 0.16 / 0.23 / 0.36% under the law
    of X, and at step 10,000 the limiting walk (mean t Delta, variance t v) of 2.2 / 1.2 / 0.7% of the trapped joint realizations is
    still below zero: weak traps, at which the Naive belief has not yet left r_g, so FR does not move.  DIRECT TEST (11-13, 900 fresh
    sets x 150 episodes at lambda = 2, the Naive answer read at step 10,000; scratch near_zero_cause.py): the Naive belief is still on
    r_g in 2.1 / 1.2 / 0.6% of the trapped episodes of sets in the three thirds of q, and of the steps with |step| < 1e-3, 93 / 80 / 45%
    are theirs (median Delta of those episodes .0015 against .053 for all trapped ones).  The shares of decreases are unaffected
    (44.3 / 44.0, 38.9 / 38.9, 34.1 / 34.0%).  Said in the Details of the theory text.
    KEY "decreases": the line is the law's P(X < 0), the marker the share of simulated steps below zero (the figure's Theory /
    Simulation key; the words "theory" and "simulation" were as wide as half a 1.5-in panel and ran into the peak)."""
    ST = C["D"]["by_q"][k]["step"]; ed = ST["edges"]; mid = 0.5 * (ed[1:] + ed[:-1]); col = F.BLUES3[k]
    ax.stairs(ST["dens"], ed, fill=True, color=col, alpha=0.16, lw=0, zorder=2); ax.stairs(ST["dens"], ed, color=col, lw=THIN, zorder=3)
    sh = _thin(mid); simulated(ax, mid[sh], ST["sim"][sh], ST["sim_2se"][sh], col)                  # every third bin: the law stays visible
    ax.axvline(0, color=RED, lw=RED_LW, zorder=2.6); ax.set_xlim(-ST["xmax"], ST["xmax"])
    top = max(max(P["step"]["dens"].max(), P["step"]["sim"].max()) for P in C["D"]["by_q"]); ax.set_ylim(0, (1.12 if DECLUTTER >= 4 else pr(1.12, 1.6)) * top)
    if DECLUTTER < 4:                                                                      # (4, John 12-19: "we dont need the 'decreases x %' legend")
        ax.legend(handles=[h_line(col, "", lw=F.LW * 0.8), h_dot(col, "")], labels=[f"{100 * ST['p_pred']:.0f}%", f"{100 * ST['p_sim']:.0f}%"], title="decreases",
                  loc="upper right", handlelength=1.1, handletextpad=0.4, borderaxespad=0.2)   # line: the law; marker: simulation (the figure's key)
    ax.set_xlabel(r"$\mathrm{FR}_{t+1}-\mathrm{FR}_t$" + (f" ({UNIT12})" if DECLUTTER >= 12 else " (nats)")); ax.set_ylabel("density")
    if k: ax.set_ylabel("")
    qtag(ax, C["D"]["by_q"][k]["q"])


def _thin(mid, every=3):
    """Every `every`-th bin outward from the two bins next to zero (so the markers sit symmetrically and include the peak)."""
    i0 = int(np.searchsorted(mid, 0.0)); k = np.arange(len(mid)); return ((k >= i0) & ((k - i0) % every == 0)) | ((k < i0) & ((i0 - 1 - k) % every == 0))


def p_qstep_0(ax, C): _qstep(ax, C, 0)
def p_qstep_1(ax, C): _qstep(ax, C, 1)
def p_qstep_2(ax, C): _qstep(ax, C, 2)


def p_accuracy(ax, C):
    """Proposition 4: the Joint - Naive accuracy gap tends to the trapped fraction q (lines: q of each third, tables alone; markers: the
    third's 800 sets x 100 episodes, counts drawn binomially up to 10^9 steps, 2 SEM over sets)."""
    hnd = []
    for k, (Q, col) in enumerate(zip(C["D"]["by_q"], F.BLUES3)):
        A = Q["acc"]; sh = on_log_grid(A["t"], 1.0)                                    # one marker per decade (of four simulated)
        theory(ax, [0.7, 2e9], [Q["q"]] * 2, col); simulated(ax, np.asarray(A["t"])[sh], np.asarray(A["gap"])[sh], 2 * np.asarray(A["gap_se"])[sh], col)
        hnd.append(h_both(col, (r"$q=" if k == 0 else "$") + f"{Q['q']:.2f}$"))
    ax.set_xscale("log"); ax.set_xlim(0.7, 2e9); ax.set_xticks([1e0, 1e3, 1e6, 1e9]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(LogLocator(numticks=12, subs=[1.0])); ax.set_ylim(0, 0.95); ax.set_yticks([0, 0.25, 0.5, 0.75]); decimals(ax, 2)
    ax.legend(handles=hnd, loc="upper left", ncol=3, columnspacing=0.55, handlelength=1.0, handletextpad=0.3, borderaxespad=0.1)
    ax.set_xlabel("step $t$"); ax.set_ylabel(r"Joint $-$ Naive accuracy")


def p_synergy(ax, C):
    """Proposition 3 and 'When does Factorization Regret bound synergy?': in the Gridworld's population (2,000 sets x 50 episodes,
    lambda = 2) the synergy I(r_g; r_c | o_1:t) exceeds E[FR_t] at the first step, then vanishes (it is at most Lambda_t -> 0) while
    E[FR_t] grows like t E[Delta] (line: tables alone).  Simulated synergy is drawn where it is above 2 SEM.  Key: the symbols of the
    theory text (Syn_t = I(r_g; r_c | o_1:t)); the title names them."""
    S = C["D"]["syn"]; t = np.asarray(S["t"]); col_f, col_s = F.VIOLETS3[1], GOLD; sh = on_log_grid(t, 0.5)   # t = 1, 3, 10, 32 ... 10^4
    theory(ax, [0.8, 1.3e4], np.array([0.8, 1.3e4]) * S["EDelta"], col_f); simulated(ax, t[sh], S["FR"][sh], 2 * S["FR_se"][sh], col_f, clip=True)
    ok = sh & (S["Syn"] > 2 * S["Syn_se"]); simulated(ax, t[ok], S["Syn"][ok], 2 * S["Syn_se"][ok], col_s, clip=True)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.8, 1.3e4); ax.set_ylim(1e-4, 3e3); ax.set_yticks([1e-4, 1e-2, 1e0, 1e2])
    ax.xaxis.set_major_locator(LogLocator(numticks=6)); ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    if DECLUTTER >= 2:                                                                     # each series named beside it: the line above
        xl = 80 if DECLUTTER >= 3 else 30                                                  # (3: clear of the y axis)
        ax.annotate(r"$\mathbb{E}[\mathrm{FR}_t]$", (xl, xl * S["EDelta"]), xytext=(-3, 3), textcoords="offset points", color=col_f, **LAB)   # its middle,
        k = int(np.argmin(np.abs(t - 100)))                                                # the synergy right of its marker at t = 100
        ax.annotate(r"$\mathrm{Syn}_t$", (t[k], S["Syn"][k]), xytext=(4, 0), textcoords="offset points", color=col_s, fontsize=F.FS["key"], ha="left", va="center")
    else:
        ax.legend(handles=[h_both(col_f, r"$\mathbb{E}[\mathrm{FR}_t]$"), h_dot(col_s, r"$\mathrm{Syn}_t$")], loc="upper left", handlelength=1.3, borderaxespad=0.15)
    ax.set_xlabel("step $t$"); ax.set_ylabel("nats")


def _cloglog(p): return np.log(-np.log1p(-np.clip(p, 1e-12, 1 - 1e-12)))


def _n_at(Ns, P, X):
    """N at which P(N), decreasing, crosses X, interpolated between the two bracketing N on the complementary log-log scale ln(-ln(1 - P)),
    on which P(dip within T) = 1 - exp(-T p_N), p_N ~ e^{-N I}, is linear in N; None unless two N with 0 < P < 1 bracket X."""
    for i in range(len(Ns) - 1):
        a, b = P[i], P[i + 1]
        if a >= X > b and 0 < b and a < 1:
            return float(Ns[i] + (_cloglog(X) - _cloglog(a)) * (Ns[i + 1] - Ns[i]) / (_cloglog(b) - _cloglog(a)))
    return None


HORIZON_P = (0.1, 0.5, 0.9, 0.99)                                                      # (t): chances of NO dip within T steps (John 11-11 night: only levels
GRAYS4 = ["#a8a7a0", "#767570", "#45443f", "#0b0b0b"]                                   # the simulation covers across T); colours: green would read as T


def p_horizon(ax, C):
    """How many episodes must be averaged for a chance P that the average does NOT dip within T steps?  Theory (tables alone;
    fr_theory_horizon.py, the population of o): the N at which P(no dip within T) = P, for P = 10, 50, 90, 99% (lines, evaluated at the
    T of the theory grid), and the Chernoff + union bound N = ln(T / (1 - P)) / I for 99% (dotted: beyond it P(no dip) >= 99%).  Simulation
    (fr_theory_dipsim.py, the groups of o: 2,000 per N, 24 N from 10 to 825): the N at which the simulated chance crosses P, at 13
    horizons, three per decade (T = 1, 2, 5, 10, 22 ... 10^4: evenly spaced, John 11-12), where two simulated N bracket it (bars: the
    crossing of P -+ 2 SEM; an independent run on 41 N gave the same crossings within the bars).  John 11-11 night: every line needs simulated points
    across it, else it goes: T stops at 10^4 (the simulated horizon) and 99.9 / 99.99% went (only 100,000-group runs over a few steps
    reach them; there the simulation lies 5-20 episodes above the asymptotic theory: episodes not settled at step 10,000, see
    fr_theory_dipsim.py).  N on a linear axis: the lines are straight in ln T (N at T = 10^4: 311, 433, 576, 733)."""
    Z = np.load(os.path.join(A.OUT, "horizon_scaling.npz")); Ns, Ia = Z["Ns"], float(Z["Ia"]); S = np.load(os.path.join(A.OUT, "dip_sim.npz"))
    keepT = Z["Ts"] <= 10 ** 4; Ts, Pd = Z["Ts"][keepT].astype(float), Z["Pd"][:, keepT]; Tf = np.logspace(0, 4, 60); hnd = []
    hcols = H11_COLS if DECLUTTER >= 11 else GRAYS4; lw_h = F.LW if DECLUTTER >= 11 else THIN   # (11: a colour gradient; the lines as in (o, p))
    for P, col in zip(HORIZON_P, hcols):
        X = 1 - P                                                                       # the matching chance of a dip
        n = np.array([_n_at(Ns, Pd[:, j], X) or np.nan for j in range(len(Ts))]); ok = np.isfinite(n); theory(ax, Ts[ok], n[ok], col, lw=lw_h)
        if P == max(HORIZON_P): theory(ax, Tf, np.log(Tf / X) / Ia, col, lw=F.LW * 0.85 if DECLUTTER >= 11 else THIN * 1.3, ls=(0, (1, 1.4)))   # its guarantee
        xs, ys, lo, hi = [], [], [], []
        for j in np.flatnonzero(on_log_grid(S["Ts"], 1 / 3)):                         # T = 1, 2, 5, 10, 22 ... 10^4
            T_ = S["Ts"][j]; y, e = S["P"][:, j], 2 * S["se"][:, j]; c = _n_at(S["Ns"], y, X)
            if c is None: continue
            a, b = _n_at(S["Ns"], y - e, X), _n_at(S["Ns"], y + e, X); xs.append(T_); ys.append(c); lo.append(c - (a if a is not None else c)); hi.append((b if b is not None else c) - c)
        if xs: simulated(ax, xs, ys, np.abs(np.vstack([lo, hi])), col)
        hnd.append(h_both(col, (r"$P=$" if P == max(HORIZON_P) else "") + f"{100 * P:g}%", lw=THIN))
    ax.set_xscale("log"); ax.set_xlim(0.7, 1.5e4); ax.set_xticks([1e0, 1e1, 1e2, 1e3, 1e4]); ax.xaxis.set_minor_formatter(NullFormatter())
    ytop = H12_YTOP if DECLUTTER >= 12 else H11_YTOP if DECLUTTER >= 11 else H5_YTOP if DECLUTTER >= 5 else 1300 if DECLUTTER >= 2 else pr(1150, 1500); ax.set_ylim(0, ytop); ax.set_yticks([0, 250, 500, 750, 1000])
    if 9 <= DECLUTTER < 11: ax.yaxis.set_minor_locator(FixedLocator([250, 750]))          # (11: John, "yticks without numbers ... wonky": none)                # John 12-20: "a few more yticks without pushing the
                                                                                           # ylabel out": 0, 500, 10^3 and minor 250, 750
    if 8 <= DECLUTTER < 13:                                                                # John 12-20: "change the 1000 to 10^3" (13: back to 1000:
                                                                                           # 10^x only on log axes, so the notation says the scale)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "$0$" if v == 0 else rf"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-9 else f"${v:g}$"))
    if DECLUTTER < 16: ax.axvline(MAIN["T"], ymax=np.log(MAIN["T"] / (1 - max(HORIZON_P))) / Ia / ytop, **MAIN_LINE)   # the main text's horizon, up to the
                                                                                           # guarantee (16: John, "remove the vertical dashed line from h")
    if DECLUTTER >= 11:                                                                    # 11: the key as text in the curves' colours, row
        if DECLUTTER >= 12:                                                                # 12 (John: "make the legends 1 line", "back to P ="):
            kv = list(zip(HORIZON_P, hcols))[::-1]                                         # one row, the % once, after the last
            colour_key(ax, r"$P=$", [(f"{100 * P:g}" + ("%" if i == len(kv) - 1 else ""), c) for i, (P, c) in enumerate(kv)], sep=3.0)
        else: colour_key_grid(ax, r"$p=$", [(f"{100 * P:g}%", c) for P, c in list(zip(HORIZON_P, hcols))[::-1]], ncol=2, loc="upper left")   # by row
        yb = lambda T_: np.log(T_ / (1 - max(HORIZON_P))) / Ia; (x1, y1), (x2, y2) = ax.transData.transform([(10.0, yb(10.0)), (100.0, yb(100.0))])
        ax.annotate("Chernoff", (10 ** 1.15, yb(10 ** 1.15)), xytext=(0, 2.2), textcoords="offset points", color=hcols[-1], fontsize=F.FS["key"],
                    ha="center", va="bottom", rotation=np.degrees(np.arctan2(y2 - y1, x2 - x1)), rotation_mode="anchor")   # (the 99% guarantee: its colour)
        ax.set_xlabel(r"$T$" if DECLUTTER >= 12 else r"$T$ (steps)"); ax.set_ylabel(r"$E$" if CTX["ylab"] else "")   # (John 12-20: "take out 'horizon'";
                                                                                           # 12: "drop the (steps)", as E; t a step, T a number of steps)
        return
    leg = ax.legend(handles=[hnd[3], hnd[1], hnd[2], hnd[0]], loc="upper left", ncol=2, columnspacing=0.5 if DECLUTTER >= 5 else 0.7,
                    handlelength=0.8 if DECLUTTER >= 5 else 1.2, handletextpad=0.35, borderaxespad=0.15)   # (5: within the panel)                                # row-wise: 99, 90 / 50, 10%
    if DECLUTTER >= 2:                                                                     # the Chernoff bound named along its dotted line
        yb = lambda T_: np.log(T_ / (1 - max(HORIZON_P))) / Ia                             # (a row of key less): above it, at its slope,
        (x1, y1), (x2, y2) = ax.transData.transform([(10.0, yb(10.0)), (100.0, yb(100.0))])   # under the key
        ax.annotate("Chernoff", (10 ** 1.15, yb(10 ** 1.15)), xytext=(0, 2.2), textcoords="offset points", color=F.INK2, fontsize=F.FS["key"],
                    ha="center", va="bottom", rotation=np.degrees(np.arctan2(y2 - y1, x2 - x1)), rotation_mode="anchor")
        ax.set_xlabel(r"horizon $T$ (steps)"); ax.set_ylabel((r"$E$" if DECLUTTER >= 4 else r"episodes $E$") if CTX["ylab"] else "")
        return
    ax.add_artist(leg); fig = ax.figure; fig.draw_without_rendering()                      # the Chernoff key: a third row right under that key, clear of
    bb = leg.get_window_extent(fig.canvas.get_renderer()).transformed(ax.transAxes.inverted())   # every line and marker (John 11-12: at the lower
    rc = plt.rcParams; fs = leg.get_texts()[0].get_fontsize()                              # right the 10% markers covered its dotted sample)
    up = (2 * rc["legend.borderpad"] - rc["legend.labelspacing"]) * fs / 72 / (ax.get_position().height * fig.get_figheight())   # same row spacing
    ax.legend(handles=[Line2D([], [], color=GRAYS4[-1], lw=THIN * 1.3, ls=(0, (1, 1.4)), label="Chernoff")], loc="upper left",
              bbox_to_anchor=(bb.x0, bb.y0 + up), handlelength=1.6, handletextpad=0.35, borderaxespad=0.0)
    ax.set_xlabel(r"horizon $T$ (steps)"); ax.set_ylabel((r"$E$" if DECLUTTER >= 4 else r"episodes $E$") if CTX["ylab"] else "")   # (4: John, "just write E")


PANELS = {k[2:]: v for k, v in globals().items() if k.startswith("p_") and callable(v)}


# ============================================================================================================
# layout, checks, output
# ============================================================================================================
def headroom(fig, ax, artists, pts, pad=0.03):
    """Raise (never lower) the upper y-limit just enough for the data to pass `pad` (axes fraction) below each artist above them."""
    R = fig.canvas.get_renderer(); inv = ax.transAxes.inverted()
    P = inv.transform(ax.transData.transform(np.vstack(pts))); f = 1.0
    for a in artists:
        b = a.get_window_extent(R).transformed(inv); m = (P[:, 0] > b.x0 - 0.015) & (P[:, 0] < b.x1 + 0.015)
        if m.any() and b.y0 - pad > 0.1: f = max(f, P[m, 1].max() / (b.y0 - pad))
    ax.set_ylim(0, ax.get_ylim()[1] * f)


def ink_rows(ink, dpi, x0, x1, y0, y1):
    """The runs of rows holding ink in a box of a rendered page (inches from its left and top; ink: boolean pixels) -> (first, last + 1) in inches."""
    dark = np.r_[False, ink[int(y0 * dpi):int(y1 * dpi), int(x0 * dpi):int(x1 * dpi)].any(1), False]
    return int(y0 * dpi) / dpi + np.flatnonzero(dark[1:] != dark[:-1]).reshape(-1, 2) / dpi


def line_checks(fig, rows, pad_pt=0.5):
    """DECLUTTER 5: a panel's words (keys, labels written in it) over one of its curves, markers or bands; a key reaching past its panel."""
    from matplotlib.collections import PolyCollection
    fig.draw_without_rendering(); R = fig.canvas.get_renderer(); pt = fig.dpi / 72; n = 0
    for row in rows:
        for ax in row:
            name = ax.letter.get_text() if ax.letter is not None else "?"; ab = ax.bbox
            texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
            from matplotlib.offsetbox import AnchoredOffsetbox
            from matplotlib.text import Text as _Text
            for ob in [a for a in ax.artists if isinstance(a, AnchoredOffsetbox)]:              # (7: the one-row keys)
                texts += [t for t in ob.findobj(_Text) if t.get_text().strip()]; lb = ob.get_window_extent(R)
                over = max(ab.x0 - lb.x0, lb.x1 - ab.x1, ab.y0 - lb.y0, lb.y1 - ab.y1) / fig.dpi
                if over > 0.005: print(f"   check: {name} key reaches {over:.3f} in past its panel"); n += 1
                for ln in [l for l in ob.findobj(Line2D) if l not in ax.lines]:                 # its dashes clear of the curves
                    bb_ = ln.get_window_extent(R).padded(1.0 * pt)
                    for cl in ax.lines:
                        xy = cl.get_transform().transform(np.column_stack([np.asarray(v, float) for v in cl.get_data()])); xy = xy[np.isfinite(xy).all(1)]
                        if len(xy) > 1 and cl.get_linestyle() not in ("None", "", " "):         # (every 0.5 px of the curve)
                            xy = np.vstack([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) * 2))) for a, b in zip(xy[:-1], xy[1:])])
                        if len(xy) and ((xy[:, 0] > bb_.x0) & (xy[:, 0] < bb_.x1) & (xy[:, 1] > bb_.y0) & (xy[:, 1] < bb_.y1)).any():
                            print(f"   check: {name} key dash over a curve"); n += 1; break
            lg = ax.get_legend()
            if lg is not None:
                texts += [t for t in lg.get_texts() if t.get_text().strip()]; lb = lg.get_window_extent(R)
                over = max(ab.x0 - lb.x0, lb.x1 - ab.x1, ab.y0 - lb.y0, lb.y1 - ab.y1) / fig.dpi
                if over > 0.005: print(f"   check: {name} key reaches {over:.3f} in past its panel"); n += 1
            for t in texts:
                rot = t.get_rotation() % 360; xy0 = np.asarray(t._get_xy_display(), float)
                if rot:                                                                    # rotated: its unrotated box, every point turned back about its anchor
                    t.set_rotation(0); bb = t.get_window_extent(R).padded(-pad_pt * pt); t.set_rotation(rot); c, s_ = np.cos(np.radians(-rot)), np.sin(np.radians(-rot))
                    back = lambda q: xy0 + (q - xy0) @ np.array([[c, s_], [-s_, c]])
                else:
                    bb = t.get_window_extent(R).padded(-pad_pt * pt); back = lambda q: q
                for ln in ax.lines:
                    if not ln.get_visible(): continue
                    xy = ln.get_transform().transform(np.column_stack([np.asarray(v, float) for v in ln.get_data()])); xy = xy[np.isfinite(xy).all(1)]
                    inside = lambda q: (q[:, 0] >= ab.x0) & (q[:, 0] <= ab.x1) & (q[:, 1] >= ab.y0) & (q[:, 1] <= ab.y1)
                    hit = False
                    if ln.get_linestyle() not in ("None", "", " ") and len(xy) > 1:                  # the line, every 0.5 px
                        seg = [np.linspace(a, b, max(2, int(np.hypot(*(b - a)) * 2))) for a, b in zip(xy[:-1], xy[1:])]
                        q = np.vstack(seg); q = back(q[inside(q)])
                        hit = bool(((q[:, 0] > bb.x0) & (q[:, 0] < bb.x1) & (q[:, 1] > bb.y0) & (q[:, 1] < bb.y1)).any())
                    if not hit and ln.get_marker() not in ("None", "", " ", None):                   # the markers, as discs
                        r = 0.5 * ln.get_markersize() * pt; q = back(xy[inside(xy)])
                        dx = np.maximum(0, np.maximum(bb.x0 - q[:, 0], q[:, 0] - bb.x1)); dy = np.maximum(0, np.maximum(bb.y0 - q[:, 1], q[:, 1] - bb.y1))
                        hit = bool((np.hypot(dx, dy) < r).any())
                    if hit: print(f"   check: {name} {t.get_text()!r} over a curve or its markers ({ln.get_label()!r})"); n += 1
                for pc in ax.collections if t.get_gid() != "inband" else []:                   # (a label meant to stand in its band)
                    if isinstance(pc, PolyCollection) and pc.get_visible():
                        for path in pc.get_paths():
                            P = path.transformed(pc.get_transform())
                            corners = np.array([(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y1), ((bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2)])
                            if rot: corners = xy0 + (corners - xy0) @ np.linalg.inv(np.array([[c, s_], [-s_, c]]))   # the box turned to the display
                            if any(P.contains_point(c_) for c_ in corners):
                                print(f"   check: {name} {t.get_text()!r} over a band"); n += 1; break
    print(f"   line checks: {n} problem(s)")


def text_checks(fig, rows, heads, merged=None):
    """Print text that overlaps other text or leaves the figure, and panel titles that come too close (as fr_theory.finish_figure); the
    clearances of the panel letters (under the axis labels) and of the row titles (over the panel titles, under the letters above)."""
    from matplotlib.text import Text
    fig.draw_without_rendering(); R = fig.canvas.get_renderer(); boxes = []; pooled = set(); drawn = []; own = set()
    for ax in fig.findobj(lambda o: hasattr(o, "xaxis") and hasattr(o, "yaxis")):
        own |= {(id(ax.xaxis.label), id(tk.label1)) for tk in ax.xaxis.majorTicks + ax.xaxis.minorTicks}   # an x label and its own tick labels: the ink
        for axis in (ax.xaxis, ax.yaxis):                                                                  # check of make() (their boxes are deeper than their ink)
            pooled |= {id(lb) for tk in axis.majorTicks + axis.minorTicks for lb in (tk.label1, tk.label2)}
            lo_, hi_ = sorted(axis.get_view_interval())
            for locs, ticks in ((axis.get_majorticklocs(), axis.get_major_ticks), (axis.get_minorticklocs(), axis.get_minor_ticks)):
                drawn += [tk.label1 for tk, loc in zip(ticks(len(locs)), locs) if lo_ - 1e-9 <= loc <= hi_ + 1e-9 and tk.label1.get_visible()]
    for t in [t for t in fig.findobj(Text) if id(t) not in pooled] + drawn:
        if t.get_visible() and t.get_text().strip() and t.figure is not None:
            bb = t.get_window_extent(R)
            if bb.width > 0: boxes.append((t.get_text(), bb, id(t)))
    n = 0
    for s, bb, _ in boxes:
        if bb.x0 < fig.bbox.x0 - 0.5 or bb.y0 < fig.bbox.y0 - 0.5 or bb.x1 > fig.bbox.x1 + 0.5 or bb.y1 > fig.bbox.y1 + 0.5: print(f"   check: text outside the figure: {s!r}"); n += 1
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            (s1, b1, i1), (s2, b2, i2) = boxes[i], boxes[j]
            if (i1, i2) in own or (i2, i1) in own: continue
            if b1.overlaps(b2) and min(b1.x1, b2.x1) - max(b1.x0, b2.x0) > 1 and min(b1.y1, b2.y1) - max(b1.y0, b2.y0) > 1:
                print(f"   check: texts overlap: {s1!r} / {s2!r}"); n += 1
    for row in rows:
        for l, r in zip(row[:-1], row[1:]):
            gap = (r.title.get_window_extent(R).x0 - l.title.get_window_extent(R).x1) / fig.dpi
            if gap < 0.06: print(f"   check: only {gap:.2f} in between the titles {l.get_title()!r} and {r.get_title()!r}"); n += 1
    ext = lambda t: t.get_window_extent(R); inch = lambda px: px / fig.dpi
    under = [inch(ext(a.xaxis.label).y0 - ext(a.letter).y1) for row in rows for a in row]             # axis label -> its panel letter
    merged = merged or [False] * len(rows)                                                            # merged: the row title is on the panel-title line
    over = [inch(ext(h).y0 - max(ext(a.title).y1 for a in row)) for h, row, m in zip(heads, rows, merged) if not m]   # panel titles -> their row title
    for h, row, m in zip(heads, rows, merged):                                                        # a merged row title and the next panel title
        nxt = [a for a in row if a.get_title()]
        if m and nxt and inch(ext(nxt[0].title).x0 - ext(h).x1) < 0.15: print(f"   check: the row title {h.get_text()!r} runs into the title {nxt[0].get_title()!r}"); n += 1
    above = [inch(min(ext(a.letter).y0 for a in up) - ext(h).y1) for h, up in zip(heads[1:], rows[:-1])]   # the letters above -> the row title
    print(f"   clearances (in): panel letters {min(under):.3f}-{max(under):.3f} under the axis labels; row titles {min(over):.3f}-{max(over):.3f} over the panel "
          f"titles" + (f" and {min(above):.3f}-{max(above):.3f} under the letters above" if above else ""))
    if min(under) < 0.03 or (over and min(over) < 0.06): print("   check: a panel letter or a row title is too close to its neighbours"); n += 1
    print(f"   text checks: {n} problem(s)")


class _geometry:
    """Within `with _geometry(g)`: the module's geometry constants (PW, PH, LM, ... as named in g) take g's values, CTX["print"] is
    g's "print" flag, and LETTER g's letter size; restored on exit.  Empty g: nothing changes (every layout but the camera-ready 4 x 4)."""
    KEYS = ("PW", "PH", "PH_ROW", "LM", "GX", "RM", "TOP", "HEAD_Y", "BOT", "XLAB_Y", "LETTER_Y", "GAP", "FOOT", "MERGED_PAD", "TITLE_PAD", "PROB_TOP")

    def __init__(self, g):
        self.g = g or {}

    def __enter__(self):
        G = globals(); self.saved = {k: G[k] for k in self.KEYS}; self.letter = dict(LETTER)
        for k in self.KEYS:
            if k in self.g: G[k] = self.g[k]
        if "letter" in self.g: LETTER["fontsize"] = self.g["letter"]
        CTX["print"] = bool(self.g.get("print"))

    def __exit__(self, *exc):
        globals().update(self.saved); LETTER.clear(); LETTER.update(self.letter); CTX.pop("print", None)


def make(C, layout=LAYOUT, name=NAME, titles=None, gaps=None, ylab_cols=None, geom=None):
    """gaps: the gaps between the columns (default GXS for four columns); ylab_cols: the columns with room for a y label (default: with
    GXS the first and the last, else all); geom: a geometry for _geometry (PRINT_4x4: the camera-ready 4 x 4), its own gaps and titles"""
    if DECLUTTER >= 4 and geom:                                                            # John 12-19: (g) titled by E[FR_t]; rows 3, 4
        geom = dict(geom, titles=TITLES18 if DECLUTTER >= 18 else TITLES13 if DECLUTTER >= 13 else TITLES12 if DECLUTTER >= 12 else TITLES11 if DECLUTTER >= 11 else TITLES10 if DECLUTTER >= 10 else TITLES9 if DECLUTTER >= 9 else TITLES8 if DECLUTTER >= 8 else TITLES6 if DECLUTTER >= 6 else TITLES5 if DECLUTTER >= 5 else TITLES4,   # renamed (5: row 1, (c), (l) too)
                    headers={**(geom.get("headers") or {}), **HEADERS4, **(HEADERS5 if DECLUTTER >= 5 else {}), **(HEADERS6 if DECLUTTER >= 6 else {}), **(HEADERS9 if DECLUTTER >= 9 else {}), **(HEADERS11 if DECLUTTER >= 11 else {}), **(HEADERS12 if DECLUTTER >= 12 else {})}, **({"LM": LM13, "RM": RM13, **({"PW": PW17} if DECLUTTER >= 17 else {})} if DECLUTTER >= 13 else {"RM": RM12 if DECLUTTER >= 12 else RM9} if DECLUTTER >= 9 else {}))
    with _geometry(geom):
        return _make(C, layout, name, (geom or {}).get("titles", titles), (geom or {}).get("GXS", gaps), ylab_cols, (geom or {}).get("headers"))


def every_other_decade(ax):
    """DECLUTTER: a log x axis with its powers of ten labelled every second decade (the ticks all stay)"""
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: rf"$\mathdefault{{10^{{{int(round(np.log10(v)))}}}}}$"
                                               if v > 0 and abs(np.log10(v) - round(np.log10(v))) < 1e-6 and round(np.log10(v)) % 2 == 0 else ""))


def _declutter(ax, pname):
    """DECLUTTER, after a panel is drawn: its legends' keys as colour lines (no markers on keys that are lines too), crowded log x
    axes labelled every second decade"""
    from matplotlib.legend import Legend
    for lg in [c for c in ax.get_children() if isinstance(c, Legend)]:
        for h in lg.legend_handles:
            if isinstance(h, Line2D) and h.get_linestyle() not in ("None", "", " ") and h.get_marker() not in ("None", "", None, " "):
                h.set_marker("None"); h.set_linewidth(max(h.get_linewidth(), KEY_LW))   # a colour swatch, legible however thin its line
    if pname in XTHIN and ax.get_xscale() == "log":
        every_other_decade(ax)
    if DECLUTTER >= 3:
        yt = YT12 if DECLUTTER >= 12 else YT11 if DECLUTTER >= 11 else YT9 if DECLUTTER >= 9 else YT6 if DECLUTTER >= 6 else YT5 if DECLUTTER >= 5 else (YT4 if DECLUTTER >= 4 else YT3)
        if pname in yt:
            lim = ax.get_ylim(); ax.set_yticks(yt[pname]); ax.set_ylim(*lim)
        if DECLUTTER >= 13:                                                                # 13 (John 12-20: "for all of the log scale axes ... make
            for axis_, sc in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):   # sure that it is clear from the ticks"): a tick at every
                if sc == "log": axis_.set_minor_locator(NullLocator())                     # decade, none between, 10^x labels only on log axes
            if ax.get_yscale() == "log" and pname in yt:
                lo_, hi_ = ax.get_ylim(); lab_ = [np.log10(u) for u in yt[pname]]
                ax.set_yticks([10.0 ** e for e in range(int(np.ceil(np.log10(lo_) - 1e-9)), int(np.floor(np.log10(hi_) + 1e-9)) + 1)]); ax.set_ylim(lo_, hi_)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, L=lab_: rf"$10^{{{int(round(np.log10(v)))}}}$" if v > 0 and min(abs(np.log10(v) - u) for u in L) < 1e-6 else ""))
        if DECLUTTER >= 10 and ax.get_yscale() == "linear" and pname != "horizon":       # 10: one rule for every linear y axis:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}$"))          # no trailing zeros (0, 1, 0.4, -0.2)
        if pname in SHARE3 and not (DECLUTTER >= 8 and pname == "dips_q"):
            ax.tick_params(axis="y", labelleft=False)


def pull_ylabel(ax, pad_pt=1.2):
    """DECLUTTER 3: the y label moved in next to the axis, into the empty stretch between the tick labels (it fits there when the
    ticks are few: YT3), centred on that stretch; left where it is when it does not fit.  -> True if moved"""
    fig = ax.figure; r = fig.canvas.get_renderer(); lab = ax.yaxis.label
    if not lab.get_text() or not lab.get_visible(): return False
    A = ax.get_window_extent(r); L = lab.get_window_extent(r); need = L.height + 2 * pad_pt * fig.dpi / 72
    boxes = sorted((b.y0, b.y1) for t in ax.yaxis.get_ticklabels() if t.get_visible() and t.get_text()
                   for b in [t.get_window_extent(r)] if A.y0 - 2 <= 0.5 * (b.y0 + b.y1) <= A.y1 + 2)
    free, y = [], None                                                                     # only between tick labels: the
    for y0, y1 in boxes:                                                                   # label stays among its numbers
        if y is not None and y0 > y: free.append((y, y0))
        y = y1 if y is None else max(y, y1)
    free = [f for f in free if f[1] - f[0] >= need]
    if not free: return False
    mid = 0.5 * (A.y0 + A.y1); g0, g1 = min(free, key=lambda f: abs(0.5 * (f[0] + f[1]) - mid))
    tick = ax.yaxis.get_major_ticks()[0].tick1line.get_markersize() * fig.dpi / 72
    x = A.x0 - tick - pad_pt * fig.dpi / 72
    ax.yaxis.set_label_coords((x - A.x0) / A.width, (0.5 * (g0 + g1) - A.y0) / A.height)
    return True


def _make(C, layout, name, titles, gaps, ylab_cols, headers=None):
    global SIM_MS, SIM_MEW, RED_LW
    plt.rcParams.update(F.RC); GRID_DEV.clear()
    SIM_MS, SIM_MEW, RED_LW = DECLUTTER_SIZES if DECLUTTER else (F.MS * 1.3, 0.5, 1.0)
    MAIN_LINE.clear(); MAIN_LINE.update(MAIN_LINE_15 if DECLUTTER >= 15 else MAIN_LINE_3 if DECLUTTER >= 3 else MAIN_LINE_0)
    if DECLUTTER: plt.rcParams.update({"axes.grid": False, "figure.dpi": 200, "text.hinting": "no_hinting"})   # (text is measured with the last two: not left to matplotlibrc)
    ncol = max(len(r[1]) for r in layout); nrow = len(layout); titles = titles or TITLES; CTX["letters"] = letters_of(layout)[0]
    if gaps is None: gaps = GXS if len(GXS) == ncol - 1 else (GX,) * (ncol - 1)
    if DECLUTTER >= 7 and len(gaps) == 3: gaps = (PAIR_GAP5, G17_COL2 if DECLUTTER >= 17 else G14_COL2 if DECLUTTER >= 14 else G13_COL2 if DECLUTTER >= 13 else G7_COL2, G17_COL3 if DECLUTTER >= 17 else G14_COL3 if DECLUTTER >= 14 else G13_COL3 if DECLUTTER >= 13 else gaps[2])   # 7: the pairs
                                                                                           # closer to the second column (13: columns 3, 4 closer too)
    if ylab_cols is None: ylab_cols = (0, ncol - 1) if gaps is GXS else tuple(range(ncol))
    xcol = [LM + j * PW + sum(gaps[:j]) for j in range(ncol)]; W = xcol[-1] + PW + RM
    spans = [r[2] if len(r) > 2 else len(r[1]) for r in layout]; merged = [sp < len(r[1]) and "stacked" not in r[3:] for sp, r in zip(spans, layout)]   # merged: the row title
    TB = MERGED_PAD / 72; tops = [TB + TOP - HEAD_Y if m else TOP for m in merged]; phs = [PH_ROW.get(i, PH) for i in range(nrow)]  # on the panel-title line
    H = sum(tops) + sum(phs) + nrow * BOT + (nrow - 1) * GAP + FOOT; y0s = []; y = H
    for tp, ph in zip(tops, phs): y -= tp + ph; y0s.append(y); y -= BOT + GAP
    fig = plt.figure(figsize=(W, H)); rows = []; heads = []; extra = []; letters = iter("abcdefghijklmnopqrstuvwxyz")
    for i, r in enumerate(layout):
        header, names = (headers or {}).get(i, r[0]), r[1]; span = spans[i]; y0, ph = y0s[i], phs[i]; row = []
        xr = xcol; pw = [PW] * ncol                                                        # DECLUTTER 5: rows 2-4 with their pair close
        if DECLUTTER >= 5 and i >= 1 and len(gaps) >= 2:
            gr = (PAIR_GAP5, gaps[0] + gaps[1] - PAIR_GAP5) + tuple(gaps[2:]); xr = [LM + j * PW + sum(gr[:j]) for j in range(ncol)]
        if DECLUTTER >= 6 and i == 0 and len(names) > 2 and len(gaps) >= 2:              # 6: row 1's pair as wide as those (narrower panels)
            pa = 0.5 * (2 * PW + PAIR_GAP5 - GAP_A6); pw = [pa, pa] + [PW] * (ncol - 2); xr = [xcol[0], xcol[0] + pa + GAP_A6] + list(xcol[2:])
        xh = 0.5 * (xr[0] + xr[span - 1] + PW)                                             # the title over the panels it names
        hkw = dict(fontsize=F.FS["title"]) if DECLUTTER >= 9 else dict(fontfamily="cmb10", fontsize=F.FS["header"])   # (9: as the panel titles)
        heads.append(fig.text(xh / W, (y0 + ph + (TB if merged[i] else HEAD_Y)) / H, header, ha="center", va="baseline", **hkw))
        for j, pname in enumerate(names):
            ax = fig.add_axes([xr[j] / W, y0 / H, pw[j] / W, ph / H]); CTX["inlabel"] = merged[i] and j < span; CTX["ylab"] = j in ylab_cols
            out = PANELS[pname](ax, C) or {}
            if DECLUTTER: _declutter(ax, pname)
            tt = titles[pname]; ax.set_title("" if CTX["inlabel"] else (tt(C) if callable(tt) else tt), pad=MERGED_PAD if merged[i] else TITLE_PAD)
            ax.tick_params(which="both", width=0.6); row.append(ax)
            bx = ax.get_position()
            if DECLUTTER >= 5 and j == 0 and len(names) > 1: ax.letter = None                 # the pair's letter comes with its second panel
            elif DECLUTTER >= 5 and j == 1:                                                # one letter, centred under the pair
                b0 = row[0].get_position(); ax.letter = fig.text(0.5 * (b0.x0 + bx.x1), (y0 - LETTER_Y) / H, f"({next(letters)})", **LETTER)
                row[0].letter = ax.letter
            else: ax.letter = fig.text(bx.x0 + 0.5 * bx.width, (y0 - LETTER_Y) / H, f"({next(letters)})", **LETTER)
            if "headroom" in out: extra.append((ax, *out["headroom"]))
        rows.append(row)
    CTX.update(inlabel=False, ylab=True)
    if DECLUTTER >= 19:                                                                    # 19 (John 12-20): axis labels in sentence case, as in
        for ax in (a for row in rows for a in row):                                        # the paper's other figures; units stay lowercase
            for lab in (ax.xaxis.label, ax.yaxis.label):
                lab.set_text(CAPS19.get(lab.get_text(), lab.get_text()))
    key = [Line2D([], [], color=F.INK, lw=F.LW, label="Theory"), h_dot(F.INK, "Simulation")]     # (mean +- 2 SEM: said in the caption; the long form
                                                                                                # ran into the first row title once that named the world)
    if len(layout[0][1]) < ncol:                                                           # an empty slot in row 1 (which has no markers): the key there
        j = len(layout[0][1]); fig.legend(handles=key, loc="center left", bbox_to_anchor=(xcol[j] / W, (y0s[0] + 0.5 * phs[0]) / H), ncol=1,
                                          fontsize=F.FS["label"], handlelength=1.8, labelspacing=0.8, borderpad=0.1, frameon=False)
    else:                                                                                  # else at the right end of a row title's line, on its baseline
        yb = y0s[KEY_ROW] + phs[KEY_ROW] + HEAD_Y; kw = dict(loc="center right", ncol=2, fontsize=pr(F.FS["label"], F.FS["key"]), handlelength=pr(1.8, 1.5), columnspacing=pr(1.4, 0.9),
                                                         borderpad=0.1, frameon=False)
        xk = LM / W if DECLUTTER >= 6 else 1 - RM / W                                      # (6: at the left end, John 12-20)
        if DECLUTTER >= 6: kw["loc"] = "center left"
        lg = fig.legend(handles=key, bbox_to_anchor=(xk, yb / H), **kw); fig.draw_without_rendering(); t = lg.get_texts()[0]
        off = yb - t.get_transform().transform(t.get_position())[1] / fig.dpi; lg.remove()                # how far its text sits from the title's baseline
        lgk = fig.legend(handles=key, bbox_to_anchor=(xk, (yb + off) / H), **kw)
        if DECLUTTER >= 11:                                                                # 11: the worlds' note at the right end of the line (12: closer)
            heads[KEY_ROW].set_ha("right"); heads[KEY_ROW].set_x((xcol[-1] + PW) / W)
        elif DECLUTTER >= 6:                                                               # row 1's title clear of the key, to its right
            fig.draw_without_rendering(); rr = fig.canvas.get_renderer(); kb = lgk.get_window_extent(rr); hd = heads[KEY_ROW]
            over = kb.x1 + KEY_GAP6 * fig.dpi - hd.get_window_extent(rr).x0
            if over > 0: hd.set_x(hd.get_position()[0] + over / (W * fig.dpi))
        elif DECLUTTER >= 5:                                                               # row 1's title (longer now) clear of the key
            fig.draw_without_rendering(); rr = fig.canvas.get_renderer(); kb = lgk.get_window_extent(rr); hd = heads[KEY_ROW]
            over = hd.get_window_extent(rr).x1 - (kb.x0 - KEY_GAP5 * fig.dpi)
            if over > 0: hd.set_x(hd.get_position()[0] - over / (W * fig.dpi))
    for _ in range(2):                                                                     # second pass: tick labels may have changed the layout
        fig.draw_without_rendering()
        for ax, arts, pts in extra: headroom(fig, ax, arts, pts)
    for row, ph in zip(rows, phs):
        for ax in row: ax.xaxis.label.set_verticalalignment("baseline"); ax.xaxis.set_label_coords(0.5, -XLAB_Y / ph)   # one baseline
        if DECLUTTER >= 5 and len(row) > 1 and row[0].get_xlabel() == row[1].get_xlabel():   # one x label under the pair
            b0, b1 = row[0].get_position(), row[1].get_position()
            row[0].xaxis.set_label_coords((0.5 * (b0.x0 + b1.x1) - b0.x0) / b0.width, -XLAB_Y / ph); row[1].set_xlabel("")
    if DECLUTTER >= 3:                                                                     # y labels next to their axes where the
        fig.draw_without_rendering(); moved = [ax.letter.get_text() for row in rows for ax in row if pull_ylabel(ax)]   # ticks leave room
        print(f"   y labels moved in: {' '.join(moved)}")
    if PRINT_AXES:
        for row in rows:
            for ax in row:
                print(f"   axes {ax.letter.get_text()}: ylim {tuple(round(v, 4) for v in ax.get_ylim())} yticks {[round(v, 4) for v in ax.get_yticks()]} "
                      f"ylabel {ax.get_ylabel()!r} yscale {ax.get_yscale()}")
    text_checks(fig, rows, heads, merged)
    if DECLUTTER >= 5: line_checks(fig, rows)
    if GRID_DEV: print(f"   thinned markers: at most {max(GRID_DEV):.3f} decades off their even log grid")
    tight = dict(bbox_inches="tight", pad_inches=0.02) if DECLUTTER >= 13 else {}       # 13: no empty margins
    stem = os.path.join(OUT, name); fig.savefig(stem + ".pdf", **tight); fig.savefig(stem + ".png", dpi=150, **tight)
    try:
        from main.utils import fig_path
        fig.savefig(fig_path(f"{name}.png"), dpi=150, **tight); fig.savefig(fig_path(f"{name}.pdf"), **tight); print("   also saved in figure_bin")
    except Exception as err:
        print(f"   figure_bin copy skipped ({err})")
    from PIL import Image                                                                  # 300-dpi crops per row, for checking by eye
    insp = os.path.join(OUT, "fr_theory_inspect"); os.makedirs(insp, exist_ok=True); big = os.path.join(insp, f"{name}_300dpi.png"); fig.savefig(big, dpi=300)
    im = Image.open(big); Wp, Hp = im.size; ink = np.asarray(im.convert("L")) < 128; gaps = []; bad = []
    for i, row in enumerate(rows):                                                         # the ink under each panel: tick labels, axis label, letter
        groups = [row[:2]] + [[ax] for ax in row[2:]] if DECLUTTER >= 5 and len(row) > 1 else [[ax] for ax in row]   # (5: a pair as one)
        for grp in groups:
            x0, x1 = grp[0].get_position().x0 * W, grp[-1].get_position().x1 * W; yb = H - y0s[i]
            runs = ink_rows(ink, Wp / W, x0 - 0.05, x1 + 0.05, yb + 0.045, yb + BOT + 0.01)
            if len(runs) == 3: gaps.append((runs[1, 0] - runs[0, 1], runs[2, 0] - runs[1, 1]))
            elif any(ax.get_xlabel() for ax in grp) or DECLUTTER >= 5: bad.append(f"{grp[-1].letter.get_text()}: {len(runs)} lines")
    gaps = np.array(gaps).reshape(-1, 2)
    if len(gaps): print(f"   ink at 300 dpi (in): axis labels {gaps[:, 0].min():.3f}-{gaps[:, 0].max():.3f} under their tick labels, panel letters {gaps[:, 1].min():.3f}-"
                        f"{gaps[:, 1].max():.3f} under the axis labels")
    if bad or (len(gaps) and gaps.min() < 0.04): print(f"   check: tick labels, axis label and letter do not stand clear of one another (not three lines of ink: {bad})")
    for i in range(nrow):
        top = int((H - y0s[i] - phs[i] - tops[i] - 0.02) / H * Hp); bot = int(min(H, H - y0s[i] + BOT + 0.02) / H * Hp)
        for part, (x0, x1) in (("left", (0, 0.55)), ("right", (0.45, 1.0))):
            im.crop((int(x0 * Wp), max(top, 0), int(x1 * Wp), min(bot, Hp))).save(os.path.join(insp, f"{name}_row{i + 1}_{part}.png"))
    plt.close(fig); print(f"saved {stem}.pdf/.png ({W:.2f} x {H:.2f} in) and crops in {insp}/")


def cfg_pool(cfg): return cfg["T_POOL"]


def numbers(C):
    """The values behind every statement of the theory text (FR_theory_block_v16.tex: "What the figure shows", "Details", and the
    sentence on synergy in the Gridworld) about a panel of this figure; the letters follow LAYOUT.  Read-only: the caches the figure is
    drawn from, plus the population cache and the dip simulation for what the text says about episodes at step 10,000."""
    cfg, D, S = C["cfg"], C["D"], C["summary"]; p = print; pc = lambda v: f"{100 * v:.1f}%"; _, g = letters_of()
    S_ = C["A"]["small"]; lam0 = S_["lam"]; ts = S_["ts"]; ea, eb = S_["an"]["a"], S_["an"]["b"]; kst = S_["k_stat"]
    p(f"ONE OBSERVABLE, R = {S_['R']} (the paper's generator; every line exact)")
    p(f"  selection: of the interaction sets drawn in order, set {S_['i_free']} is the first with no trap at lambda = {', '.join(f'{l:g}' for l in S_['lams'])} and set {S_['i_one']} the first with "
      f"exactly one at lambda = {lam0:g} ({S_['n_drawn']} sets drawn); of {len(kst):,} other sets at lambda = {lam0:g}, {pc(np.mean(kst == 0))} have no trap and {pc(np.mean(kst == 1))} exactly one")
    p(f"  ({g('sw_anatomy_k0')}, {g('sw_anatomy_k1')}) trapped joint realizations: {ea['st']['k']} and {eb['st']['k']} of {eb['ell'].size}; E[FR_t] without a trap peaks at "
      f"{ea['an']['FR'].max():.3f} nats at step {int(ea['an']['FR'].argmax())}; with one, E[FR_t] / (t Delta / 9) = {eb['an']['FR'][-1] / ((len(eb['an']['FR']) - 1) * eb['st']['Delta'][eb['st']['trapped']][0] / 9):.2f} "
      f"at step {len(eb['an']['FR']) - 1} (Delta = {eb['st']['Delta'][eb['st']['trapped']][0]:.4f}); identity E[FR_t] = t E[Delta] + N~_t - Lambda_t (Prop. 1a of the short text) to "
      f"{max(np.abs(e['an']['FR'] - (np.arange(len(e['an']['FR'])) * e['st']['Delta'].mean() + e['an']['N'] - e['an']['Lam'])).max() for e in (ea, eb)):.0e}; E[Delta] = "
      f"{ea['st']['Delta'].mean():.4f} / {eb['st']['Delta'].mean():.4f}; N~_t at steps 100, 500: {ea['an']['N'][100]:.3f}, {ea['an']['N'][500]:.3f} / {eb['an']['N'][100]:.3f}, {eb['an']['N'][500]:.3f}; "
      f"Lambda_t: {ea['an']['Lam'][100]:.3f}, {ea['an']['Lam'][500]:.4f} / {eb['an']['Lam'][100]:.3f}, {eb['an']['Lam'][500]:.3f}")
    syn, frb = eb["an"]["Syn"], eb["an"]["FR"]; later = np.flatnonzero(frb[1:] <= syn[1:]) + 1
    p(f"      ({g('sw_anatomy_k1')}) 'FR_1 = 0 < Syn_1 ... E[FR_t] > Syn_t for all large t': E[FR_1] = {frb[1]:.1e}, Syn_1 = {syn[1]:.4f}; E[FR_t] > Syn_t from step {int(later.max()) + 1 if len(later) else 1} on "
      f"(to step {len(frb) - 1}: Syn {syn[-1]:.4f}, E[FR] {frb[-1]:.2f})")
    for key, name in ((("free", lam0), g("sw_anatomy_k0")), (("one", lam0), g("sw_anatomy_k1"))):
        sm, an = S_["sims"][key], (ea if key[0] == "free" else eb)["an"]; mf = np.isin(ts, S_["t_lin"]); mj = np.isin(ts, S_["t_log"]) & (ts >= 20) & (ts <= (len(an["FR"]) - 1) // 2)
        p(f"      ({name}) simulation ({S_['n_ep']:,} episodes) - exact at the markers: E[FR_t] at most {np.abs((sm[mf, 0] - an['FR'][ts[mf]]) / sm[mf, 1]).max():.1f} SEM, "
          f"Joint term at most {np.abs((sm[mj, 2] - an['Lam'][ts[mj]]) / sm[mj, 3]).max():.1f} SEM")
    tl = list(S_["tl"])
    for lam in S_["lams"]:
        T_ = S_["temp"][lam]; e = T_["efr"]; j = int(e.argmax()); sm = S_["sims"][("free", lam)]; m = np.isin(ts, S_["t_log"]) & (sm[:, 0] > 2 * sm[:, 1]) & (sm[:, 0] > 1e-4)
        z = [(sm[i, 0] - e[tl.index(ts[i])]) / sm[i, 1] for i in np.flatnonzero(m) if ts[i] in tl]
        p(f"  ({g('sw_time_scale')}) lambda = {lam:g}: traps {T_['st']['k']}; pull delta of the weakest distractor {T_['st']['delta']:.4f}; E[FR_t] peaks at {e[j]:.3f} nats at step {tl[j]:,}; "
          f"peak step x delta = {tl[j] * T_['st']['delta']:.1f}; {len(z)} markers, simulation - exact at most {np.abs(z).max():.1f} SEM")
    E0, E1, w = S_["E0"], S_["E1"], S_["w_star"]
    def dec(r):
        d = np.flatnonzero(np.diff((1 - r * w) * E0 + r * w * E1)[1:] < -1e-13) + 1; return f"{d.min()}-{d.max()}" if len(d) else "none"
    p(f"  ({g('sw_mixture')}) q* = {S_['q_star']:.6f} (a fraction {w:.4f} of the episodes in the one-trap set), critical step t* = {S_['t_star']}; steps at which the expected curve decreases (of "
      f"{len(E0) - 1}): " + "; ".join(f"q = {r:g} q*: {dec(r)}" for r in (0.0, 0.5, 1.0, 2.0)))
    iN = [int(np.argmin(np.abs(S_["Ns"] - N))) for N in (1e3, 1e6, 1e9)]; zq = (S_["sim"] - S_["p_star"][:, [list(np.round(S_["Ns"], 6)).index(round(N, 6)) for N in S_["sim_Ns"]]]) / S_["sim_se"]
    p(f"  ({g('sw_critical')}) P(an average of N episodes decreases at t*) at N = 10^3, 10^6, 10^9: "
      + "; ".join(f"q = {r:g} q*: " + ", ".join(f"{v:.4f}" for v in S_["p_star"][S_["ratios"].index(r)][iN]) for r in S_["ratios"]))
    p("      Fourier transform / saddlepoint at N = 1e+06: " + "; ".join(f"{a_:.5f} / {b_:.5f}" for a_, b_ in S_["both"]) + f" (largest difference {max(abs(a_ - b_) for a_, b_ in S_['both']):.0e}); "
      f"simulation ({S_['paths']:,} averages per N) - exact: at most {np.abs(zq[:, S_['sim_Ns'] >= 1e3]).max():.1f} SEM over {int((S_['sim_Ns'] >= 1e3).sum()) * len(S_['ratios'])} markers")
    p("FIVE OBSERVABLES, R = 10 (the Cognitive Gridworld of the main text)")
    p("  'about half of the joint realizations are trapped at every lambda': q " + ", ".join(f"{S[l]['q']:.3f}" for l in cfg["LAMS_FULL"])
      + f" at lambda = {', '.join(f'{l:g}' for l in cfg['LAMS_FULL'])}; over lambda {min(cfg['LAMS_POOL']):g}-{max(cfg['LAMS_POOL']):g}: {D['numbers']['q_min']:.3f}-{D['numbers']['q_max']:.3f}")
    p("  'almost every interaction set has some': smallest trapped fraction of a simulated set " + ", ".join(f"{D['curve'][l]['min_frac']:.2f}" for l in cfg["LAMS_FULL"]))
    for k, (Q, FN) in enumerate(zip(D["by_q"], D["fan3"])):
        i = len(Q["tm"]) - 1; t = Q["tm"][i]; mt, st_ = Q["mean_th"][t - 1], Q["sd_th"][t - 1]; off = Q["mean_m"] - Q["mean_th"][Q["tm"] - 1]; mu, sg = FN["mean"], FN["sigma"]
        st = Q["step"]; i0 = int(np.searchsorted(st["edges"], 0.0)); z0 = [(st["sim"][j] - st["dens"][j]) / (st["sim_2se"][j] / 2) for j in (i0 - 1, i0)]
        p(f"  third {k + 1} (q = {Q['q']:.3f}, {Q['n_sets']} sets)")
        p(f"    ({g('qsd_0', 'qsd_2')}) step {t}: mean {mt:.2f} theory, {Q['mean_m'][i]:.2f} simulation (simulation - line at the markers: {off.min():.2f} to {off.max():.2f} nats); "
          f"s.d. {st_:.2f} theory, {Q['hi_m'][i] - Q['mean_m'][i]:.2f} simulation; s.d. / mean {st_ / mt:.2f}")
        p(f"    ({g('qstep_0', 'qstep_2')}) decreases: P(X < 0) = {pc(st['p_pred'])} theory, {pc(st['p_sim'])} of {st['n']:,} simulated steps; density in the two bins next to "
          f"zero, simulation - law: {st['sim'][i0 - 1] - st['dens'][i0 - 1]:+.3f}, {st['sim'][i0] - st['dens'][i0]:+.3f} ({z0[0]:+.1f}, {z0[1]:+.1f} SEM)")
        p(f"    ({g('avg_lo', 'avg_hi')}) E[Delta] = {mu:.4f}, sigma = {sg:.4f}: mean > s.d. from N = (sigma / E[Delta])^2 = {(sg / mu) ** 2:.0f}; band edges, simulation - theory: at most "
          f"{np.abs(FN['msd'] - np.c_[mu - sg / np.sqrt(FN['Ns']), mu + sg / np.sqrt(FN['Ns'])]).max():.4f} nats")
    for lam in cfg["LAMS_FULL"]:
        cv = D["curve"][lam]; d = np.diff(np.r_[0, cv["mean"]])
        p(f"  ({g('linear')}) lambda = {lam:g}: E[Delta] = {S[lam]['EDelta']:.4f}; step {cfg['T']}: line {cfg['T'] * S[lam]['EDelta']:.2f}, simulation {cv['mean'][-1]:.2f} +- {cv['se'][-1]:.2f}; "
          f"remainder N-tilde - Lambda there {cv['off'][-1]:.2f}; steps at which the simulated mean decreases: {int((d < 0).sum())} of {len(d)}; "
          f"untrapped episodes: mean FR peaks at {cv['U'].max():.2f} (step {cv['U_peak']}), {cv['U'][-1]:.2f} at step {cfg['T']}")
    OP = {**C["A"]["opt_more"], **D["opt"]}; xs = list(cfg["OPT_DOS"])
    for R_ in OBS_RS:
        ed = np.array([OP[(R_, d)]["ed"][0] for d in xs]); q = np.array([OP[(R_, d)]["q"][0] for d in xs])
        z = [(OP[(R_, d)]["slope"][0] - OP[(R_, d)]["ed"][0]) / OP[(R_, d)]["slope"][1] for d in xs if OP[(R_, d)]["slope"][1] > 0]     # (no trap in any set: both 0)
        p(f"  ({g('observables')}) R = {R_}: E[Delta] largest at d_o = {xs[int(ed.argmax())]}, falling from there on: {bool(np.all(np.diff(ed[int(ed.argmax()):]) <= 0))}; at d_o = 1, 5, 30: E[Delta] "
          + ", ".join(f"{ed[xs.index(d)]:.4f}" for d in (1, 5, 30)) + "; q " + ", ".join(f"{q[xs.index(d)]:.3f}" for d in (1, 5, 30)) + "; E[Delta] / q "
          + ", ".join(f"{ed[xs.index(d)] / q[xs.index(d)]:.3f}" for d in (1, 5)) + (f"; sets without a trap at d_o = 5: {pc(OP[(R_, 5)]['no_trap'])}" if "no_trap" in OP[(R_, 5)] else "")
          + f"; simulated slope - E[Delta]: at most {np.abs(z).max():.1f} s.e.")
    p("      a lower growth rate with fewer realizations at every d_o: " + str(all(OP[(a, d)]["ed"][0] < OP[(b, d)]["ed"][0] for a, b in zip(OBS_RS[:-1], OBS_RS[1:]) for d in xs))
      + "; not drawn, in the caches: R = 10 largest at d_o = " + str(xs[int(np.argmax([D["opt"][(10, d)]["ed"][0] for d in xs]))]) + ", R = 20 at d_o = " + str(xs[int(np.argmax([D["opt"][(20, d)]["ed"][0] for d in xs]))]))
    Sy = D["syn"]; t = np.asarray(Sy["t"]); i3 = int(np.argmin(np.abs(t - 1000))); rem = Sy["FR"] / (t * Sy["EDelta"])
    p(f"  ({g('synergy')}) lambda = {cfg['LAM_MAIN']:g}; step 1: synergy {Sy['Syn'][0]:.3f}, E[FR] {Sy['FR'][0]:.3f}; synergy > E[FR] at the steps {list(t[Sy['Syn'] > Sy['FR']])}; step {t[i3]}: synergy "
      f"{Sy['Syn'][i3]:.5f}, E[FR] {Sy['FR'][i3]:.1f}; E[FR] / line: at most {rem.max():.2f} (step {t[int(rem.argmax())]}), {rem[-1]:.3f} at step {t[-1]}")
    Z = np.load(os.path.join(A.OUT, "horizon_scaling.npz")); Zt = list(Z["Ts"]); Ia = float(Z["Ia"]); at = lambda T_, X: _n_at(Z["Ns"], Z["Pd"][:, Zt.index(T_)], X)
    p(f"  ({g('dips_T')}) N at P(dip within T) = 1/2: " + ", ".join(f"T = {T_}: {at(T_, 0.5):.0f}" for T_ in U_TS[1:]) + f" (T = 1: {Z['Pd'][0, 0]:.2f} at N = {Z['Ns'][0]}, below 1/2 from the start)")
    QB = C["A"]["qbands"]["bands"]
    p(f"  ({g('dips_q')}) N at P(dip within 30 steps) = 1/2: " + ", ".join(f"q = {B['center']:g}: {_n_at(B['Nth'], B['theory'], 0.5):.0f}" for B in QB)
      + "; simulation - theory at N = 10: " + ", ".join(f"{B['sim'][0] - B['theory'][list(B['Nth']).index(B['Ns'][0])]:+.3f}" for B in QB)
      + "; trapped fractions of the sets: " + ", ".join(f"{B['q_sets'].min():.2f}-{B['q_sets'].max():.2f}" for B in QB))
    p(f"  ({g('horizon')}) Chernoff rate I = {Ia:.4f}; N for a 99% chance of no dip within T = 10, 10^2, 10^3, 10^4 steps: " + ", ".join(f"{at(T_, 0.01):.0f}" for T_ in (10, 100, 1000, 10 ** 4))
      + "; the guarantee ln(T / 0.01) / I: " + ", ".join(f"{np.log(T_ / 0.01) / Ia:.0f}" for T_ in (10, 100, 1000, 10 ** 4)))
    jT = Zt.index(MAIN["T"]); PL = C["A"]["pool"]; bq = QB[0]
    p(f"  THE MAIN TEXT'S REGIME (T = {MAIN['T']} steps, batches of N = {MAIN['N']:,}; dashed in ({g('dips_q')}, {g('horizon')})): N for a 10 / 50 / 90 / 99% chance of no dip within {MAIN['T']} steps: "
      + ", ".join(f"{_n_at(Z['Ns'], Z['Pd'][:, jT], 1 - P_):.0f}" for P_ in HORIZON_P) + f"; the guarantee ln(T / 0.01) / I: {np.log(MAIN['T'] / 0.01) / Ia:.0f}; Chernoff bound on a dip within "
      f"{MAIN['T']} steps at N = {MAIN['N']:,}: {MAIN['T'] * np.exp(-MAIN['N'] * Ia):.0e}; ({g('dips_q')}) lowest band q = {bq['center']:g}: theory {bq['theory'][-1]:.0e} at N = {bq['Nth'][-1]:,}, "
      f"simulation {bq['sim'][-1]:.3f} at N = {bq['Ns'][-1]:,}")
    p(f"      from the FIRST step (pool of {PL['n_paths']:,} simulated episodes of {cfg_pool(A.CFG)} steps, trapped fraction {PL['q_nat']:.3f}; {PL['groups']} averages per N, drawn with replacement): share of "
      "averages that decrease at some step: " + ", ".join(f"N = {N_:,}: {v:.2f}" for N_, v in zip(PL["Ns"], PL["curves"][None])))
    with open(os.path.join(OUT, "fr_theory_cache", "population.pkl"), "rb") as fh: _, pop = pickle.load(fh)
    un = np.abs(pop["step"][~pop["trapped"]].astype(float)); Sd = np.load(os.path.join(A.OUT, "dip_sim.npz")); cl = Sd["classes"] / Sd["classes"].sum()
    p(f"  at step {cfg['POP_T0']:,}: untrapped episodes whose FR still changes at a step: {pc(np.mean(un > 1e-6))} (by more than 0.1 nat: {pc(np.mean(un > 0.1))}).  The dip simulation of "
      f"({g('dips_T')}, {g('horizon')}): both beliefs settled (ahead by more than {float(Sd['gap']):g} nats) in {pc(cl[0] + cl[1])} of the episodes, only the Joint one in {pc(cl[2])}, neither in "
      f"{pc(cl[3])}; its shortcuts against the exact update: at most {float(Sd['check_worst']):.1e} nats a step")


GXS_4x4 = (0.36, 0.53, 0.53)                     # LAYOUT_4x4: columns 3 and 4 stand alone (each its own quantity), so both have room for a y label
TITLES_4x4 = dict(TITLES, dips_T=r"Dips within $T$ steps", dips_q=r"Dips within 30 steps, by $q$")   # (no "Dips of averages" row title above them)

# CAMERA-READY 4 x 4 (John 12-17: "polish ... for the camera ready version. Particularly the readability"): the paper prints this figure
# at its 5.5-in text width, and drawn 8.09 in wide it printed at 68%: 7-9 pt type at 4.8-6.1 pt, exponents at 3.3.  PRINT_4x4 draws it
# at 5.5 in, so F.FS prints as written (ticks and keys 7 pt, labels and titles 8, row titles 9; letters 9 pt DejaVu Sans); the margins
# and gaps are about the old ones (they hold type, which keeps its size) and the panels take what is left: 0.91 in wide, 0.69 high.
TITLES_PRINT = dict(TITLES_4x4, sw_time_scale=r"Time scale $\sim 1/\delta$", sw_mixture=r"Dips only if $q<q^*$", synergy="FR vs. synergy",
                    horizon="Episodes for no dip", dips_q="Dips within 30 steps")   # (their long forms were 1.3-1.8 in wide; the caption says the rest)
TITLES4 = dict(TITLES_PRINT, linear=r"$\mathbb{E}[\mathrm{FR}_t]$ across $\lambda$")
HEADERS4 = {2: r"Distribution of $\Delta\mathrm{FR}$ ($d_o=5$, $R=10$)", 3: r"$\mathbb{E}[\Delta\mathrm{FR}]$ averaged over episodes ($d_o=5$, $R=10$)"}
TITLES5 = dict(TITLES4, sw_time_scale=r"Peak time $\sim 1/\delta$", observables=r"$\mathbb{E}[\Delta\mathrm{FR}_t]$ vs. $d_o$")   # (John 12-19: the
HEADERS5 = {0: r"Exact expected curve $\mathbb{E}[\mathrm{FR}_t]$ ($d_o=1$, $R=3$)", 2: r"Distribution of $\Delta\mathrm{FR}_t$ ($d_o=5$, $R=10$)",
            3: r"$\mathbb{E}[\Delta\mathrm{FR}_t]$ over episodes ($d_o=5$, $R=10$)"}   # variable in the title, the units on the axis; FR_t and
                                           # Delta FR_t with their subscript throughout)
TITLES6 = dict(TITLES5, sw_time_scale=r"$\mathbb{E}[\mathrm{FR}_t]$ peaks at $t \sim 1/\delta$", sw_mixture=r"$\mathbb{E}[\mathrm{FR}_t]$ dips if $q<q^*$")
TITLES8 = dict(TITLES6, dips_T=r"P(dip) within $T$ steps", dips_q=r"P(dip) within 30 steps")   # DECLUTTER 8 (John 12-20: "change Dips to P(Dip)
                                           # in the titles"; the y axes then say "probability", both with their tick labels)
TITLES9 = dict(TITLES8, dips_T=r"P(Dip) within $T$ steps", dips_q=r"P(Dip) within 30 steps", horizon=r"P(No dip $\mid$ Episodes, Time)")
HEADERS9 = {0: r"$d_o=1$, $R=3$", 1: r"$\mathbb{E}[\mathrm{FR}_t]$ through time", 2: r"Distribution of $\Delta\mathrm{FR}_t$",
            3: r"$\mathbb{E}[\Delta\mathrm{FR}_t]$ over episodes"}   # DECLUTTER 9 (John 12-20: "remove the (d_o = 5, R = 10) from the titles
                                           # since it's the default ... unbold the titles and remove 'exact expected curve'"; row 2 "E[FR_t]
                                           # through time"): in the panel titles' type (8 pt, not bold); (h): "P(No dip | Episodes, Time)"
TITLES10 = dict(TITLES9, synergy=r"$\mathbb{E}[\mathrm{FR}_t]$ vs. synergy")   # DECLUTTER 10: FR named as everywhere else
TITLES11 = dict(TITLES10, horizon=r"$\mathrm{P}(\mathrm{No\ Dip} \mid E,\,T) = p$")   # DECLUTTER 11 (John 12-20: "make the title 'P(No Dip = p | E, T)'"): the
                                           # level set of P(no dip | E, T) each curve draws, p in its key
HEADERS11 = {0: NOTE11}                    # DECLUTTER 11: the top line holds the worlds of all panels (placed at its right end in _make)
TITLES12 = dict(TITLES11, horizon=r"$\mathrm{P}(\mathrm{No\ Dip} \mid E,\,T)$", synergy=r"$\mathbb{E}[\mathrm{FR}_t]$, synergy vs. time")   # DECLUTTER 12
HEADERS12 = {0: NOTE12, 1: r"$\mathbb{E}[\mathrm{FR}_t]\,\pm\,$s.d. through time", 3: r"$\mathbb{E}[\Delta\mathrm{FR}_t]\,\pm\,$s.d. over episodes"}   # (John 12-20: "in
                                           # panel d can we remove the mean to be consistent with j?  Then ... move the 'mean +- sd' into the title")
TITLES13 = dict(TITLES12, horizon=r"P(No Dip)")   # DECLUTTER 13 (John 12-20: "simplify the title to P(No Dip)")
TITLES18 = dict(TITLES13, observables=r"$\mathbb{E}[\Delta]$ vs. $d_o$")   # DECLUTTER 18 (John 12-20: "why we have a Delta and a Delta FR_t"): (l)
                                           # plots the growth rate, the paper's E[Delta] (the mean of the drift Delta(r) >= 0); Delta FR_t =
                                           # FR_{t+1} - FR_t is one step (the paper's X at late steps), which can be negative: (i, j), (m, n)
HEADERS6 = {0: r"Exact expected curve ($d_o=1$, $R=3$)"}   # DECLUTTER 6 (John 12-20: "put E[FR_t] into the titles of c and d ... removing
                                           # 'only'"): row 1's panels name E[FR_t] themselves (the key of (a) too), so its title as published
PRINT_4x4 = dict(print=True, PW=0.9125, PH=0.69, PH_ROW={0: 0.79}, LM=0.46, RM=0.11, GXS=(0.32, 0.47, 0.49), letter=9, PROB_TOP=1.55,
                 titles=TITLES_PRINT, headers={3: r"Step of an average of $E$ episodes ($d_o=5$, $R=10$)"})   # ("over": 2.83 in, into the title of (o))

if __name__ == "__main__":
    if "numbers" in sys.argv[1:]: numbers(load())
    elif "4x4" in sys.argv[1:]:                    # the paper's figure, camera-ready; "4x4 wide": the 8.09-in drawing of 11-16; "4x4 earlier":
                                                   # 16 panels a-p, as before John's rounds of 12-19 and 12-20 (the exact file of 12-17:
                                                   # this script at commit dbff892)
        if not {"wide", "earlier"} & set(sys.argv[1:]): DECLUTTER = 19   # (12 panels a-l: v19, the delivered one)
        make(load_4x4(), LAYOUT_4x4, NAME + "_4x4", titles=TITLES_4x4, gaps=GXS_4x4, ylab_cols=(0, 2, 3), geom=None if "wide" in sys.argv[1:] else PRINT_4x4)
    else: make(load())

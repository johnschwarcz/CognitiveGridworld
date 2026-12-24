# Rebuilt 2026-12-17 from the transcripts of the Claude Code session that wrote it ("cluster training", 2026-11-15/16):
# every Write and Edit replayed in order. The original is on the local branch zscale-exp of the worktree
# ~/Desktop/cgw_zscale, never pushed and now unreachable. This file's first version in this repository is the rebuilt file
# (no size of the original was recorded); zscale_theory_fig.py draws its panels as the first row of the paper's Var(z)
# figure, and on the published values they redraw the published figure's first row exactly. Since (12-17): sizes from
# zscale_theory_fig.SZ (the camera-ready version), the published values in runs_data and gap_data.
"""What Var(z) does, as a schematic (John 11-15: "Can you also make a schematic showing the effect of embedding dim on
var(Z) and var(Z) on transfer versus trivial (no gap)?"). Three panels:
  (a) the embedding dimension sets Var(z): 1/d_E in the original task (k, q unit vectors in d_E dimensions), held at 1/30
      in the scaled runs; dots = the tested d_E.
  (b) the cost of transfer: training partners needed per embedding dimension, sinh(x)/x with x = 8 pi^2 Var(z) (the law of
      zscale_law.py; nothing fitted); above the curve transfer, below none. Dots = the tested worlds.
  (c) the worth of transfer: goal accuracy of exact Bayes with the true likelihood (Joint) minus that with the likelihood
      averaged over z (z-blind, what a Generator that ignores z_hat converges to), on new pairs of variables. Line =
      zscale_gap_sim.py (d_E 30 world with z scaled to each Var(z), |S| 500, 10,000 novel episodes per value); dots = the
      Var(z) runs' own tests (novel_joint - novel_zblind, mean over every test of every run in that world).
The grey band, in all three panels, is where knowing z is worth less than GAP_TRIVIAL accuracy (Var(z) below ~1/8,000,
d_E above ~8,000 in the original task): every pair has nearly the same likelihood, so transfer is cheap but trivial.
Gap from the simulation: .67 (Var 1/3-1/10), .63 (1/30), .53 (1/90), .35 (1/300), .19 (1/1,000), .09 (1/3,000), .04
(1/10,000), .003 (1/100,000); the logged runs agree within .03 (.65 / .64 / .61 / .55 / .52 at 1/10 / 20 / 30 / 60 / 90).

    python zscale_gap_sim.py 3 5 10 20 30 60 90 300 1000 3000 10000 100000     # the gap curve (~15 s)
    python zscale_tradeoff.py [--pdf]                                          -> figure_bin/zscale_tradeoff.png (+ .pdf)
"""
import os, re, sys, glob, json, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from zscale_theory_fig import (ROOT, BLUE, GREEN, GREY, INK, INK2, RED, SURFACE, TICK, KEY, LABEL, LETTER, dot,  # noqa
                               SZ, tcol)   # 12-17: sizes when drawing (zscale_theory_fig.main fills SZ), text colours

LOGS = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale")
OUT = os.path.join(ROOT, "main", "REPLICATION", "figure_bin", "zscale_tradeoff.png")
GAP_TRIVIAL = .05
DIMS = (10, 20, 30, 60, 90)
V0, V1 = 1e-5, .3                                                 # the Var(z) range of (b) and (c)
BAND = "#ecebe7"


def partners(v):
    x = 8 * np.pi ** 2 * np.asarray(v, dtype=float)
    return np.sinh(x) / x


def logged_gaps():
    """{(arm, d_E): mean novel_joint - novel_zblind over every test of every run in that world}"""
    acc = {}
    for f in glob.glob(os.path.join(LOGS, "joint_S*_d*_s*_z*.jsonl")):
        m = re.search(r"joint_S(\d+)_d(\d+)_s(\d+)_z(none|env)\.jsonl$", f)
        if not m:
            continue
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                if "novel_zblind" in r:
                    acc.setdefault((m[4], int(m[2])), []).append(r["novel_joint"] - r["novel_zblind"])
    return {k: float(np.mean(v)) for k, v in acc.items()}


CACHE = os.path.join(LOGS, "zscale_varz_runs.json")


def key(r):
    return f"joint_S{r['S']}_d{r['d']}_s{r['seed']}_z{r['arm']}"


def run_gap(r):
    """the run's optimal - z-blind accuracy on new pairs, mean over its tests (10,000 episodes each)"""
    for d in (LOGS, os.path.join(ROOT, "runs", "bayes_gen")):
        f = os.path.join(d, key(r) + ".jsonl")
        if os.path.exists(f):
            g = []
            for line in open(f):
                try:
                    x = json.loads(line)
                    g.append(x["novel_joint"] - x["novel_zblind"])
                except (ValueError, KeyError):
                    continue
            return float(np.mean(g))


def measured_var(rows):
    """{run: Var(z) over every ordered pair of distinct variables and every channel of the run's own world}: its true
    embeddings rebuilt from its seed exactly as train_bayes_generator.py draws them (np.random.seed, then the environment,
    whose first random draws are all_K and all_Q); z scaled by the environment's factor under --zscale env. Cached."""
    cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [r for r in rows if key(r) not in cache]
    if todo:
        import torch
        torch.set_num_threads(1)
        from main.CognitiveGridworld import CognitiveGridworld
        for r in todo:
            np.random.seed(r["seed"]); torch.manual_seed(r["seed"])
            env = CognitiveGridworld(mode=None, ctx_num=2, obs_num=5, realization_num=10, state_num=r["S"], KQ_dim=r["d"],
                                     hid_dim=1000, batch_num=8, step_num=30, show_plots=False,
                                     scale_z_env=r["arm"] == "env", z_ref_dim=30.)
            z = np.einsum("iod,jod->ijo", env.all_K, env.all_Q) * env.env_z_scale()
            cache[key(r)] = float(z[~np.eye(r["S"], dtype=bool)].var())
        json.dump(cache, open(CACHE, "w"), indent=0)
    return cache


def runs_data(final_only=True, rows=None):
    """the theory figure's runs (|S| >= 50, verdicts at the 0.3 accuracy cut) with their measured Var(z) and gap; rows
    (12-17): the published values (zscale_theory_fig.load_published), which carry both"""
    from zscale_theory_fig import load, prep
    if rows is not None:
        return [r for r in prep(rows, "acc") if r["final"] or not final_only]
    rows = [r for r in prep(load(), "acc") if r["final"] or not final_only]
    var = measured_var(rows)
    for r in rows:
        r["vz"], r["gap"] = var[key(r)], run_gap(r)
    return rows


def colour(r):
    return BLUE if r["arm"] == "env" and r["d"] != 30 else GREEN


TITLES = (r"$d_E$ sets Var$(z)$", "cost: pairs needed", r"worth: what knowing $z$ adds")      # John 11-15: "pairs"
TITLES_V2 = (r"$d_E$ sets Var$(z)$", "Cost: pairs needed", r"Worth: what knowing $z$ adds")   # 12-20: sentence case
V1_AB = .6                                                     # 12-20: (a), (b) up to .6, room above the 10^-1 runs


def V2(new, old):
    """12-20 camera-ready polish: new in the print preset (SZ["v2"]), old as published (--submitted stays exact)"""
    return new if SZ.get("v2") else old
P10 = ([1e-5, 1e-4, 1e-3, 1e-2, 1e-1], [r"$10^{-5}$", r"$10^{-4}$", r"$10^{-3}$", r"$10^{-2}$", r"$10^{-1}$"])


def gap_data(published=None):
    """(Var(z) values, gaps) of zscale_gap_sim.py, the Var(z) below which the gap is < GAP_TRIVIAL, the logged gaps;
    published (12-17): the published figure's values (zscale_theory_published.json: its gap_sim; no logs)"""
    if published is not None:
        sim = {1 / float(k): g for k, g in published["gap_sim"].items()}
    else:
        sim = {1 / float(k): v["joint"] - v["zblind"]
               for k, v in json.load(open(os.path.join(LOGS, "zscale_gap.json"))).items()}
    vs = np.array(sorted(sim))
    gs = np.array([sim[v] for v in vs])
    lv = np.log10(vs)
    i = np.flatnonzero(gs >= GAP_TRIVIAL)[0]
    return vs, gs, 10 ** np.interp(GAP_TRIVIAL, gs[i - 1:i + 1], lv[i - 1:i + 1]), ({} if published else logged_gaps())


def finish(ax):
    ax.tick_params(labelsize=SZ["tick"], length=SZ["ticklen"], colors=INK2)
    ax.minorticks_off()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def panel_var(ax, runs=None, field="vz", ylab=r"Var$(z)$"):
    """(a) d_E -> Var(z): 1/d_E in the original task, 1/30 scaled; dots = every run's measured Var(z) (its own world)"""
    d = np.logspace(0.4, 5, 200)
    ax.plot(d, 1 / d, color=GREEN, lw=SZ["lw_curve"], zorder=2)
    ax.plot(d, np.full_like(d, 1 / 30), color=BLUE, lw=SZ["lw_curve"], zorder=2)
    bb, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()   # the line's slope -1 on screen, for its label
    top = V2(V1_AB, V1)
    ang = np.degrees(np.arctan2(-bb.height * fh / np.log10(top / V0), bb.width * fw / np.log10(1e5 / 2.5)))
    ax.text(3e3, 1 / 3e3 * 3.2, V2(r"Unscaled: $1/d_E$", r"original: $1/d_E$"), color=tcol(GREEN), fontsize=SZ["key"],
            ha="center", va="bottom", rotation=ang, rotation_mode="anchor")   # 12-20: the row title's word
    ax.text(3e3, 1 / 30 * 1.5, V2("Scaled: 1/30", "scaled: 1/30"), color=tcol(BLUE), fontsize=SZ["key"], ha="center",
            va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2.5, 1e5); ax.set_ylim(V0, top)
    ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax.set_yticks(*P10)
    ax.set_xlabel(V2(r"Embedding dimension $d_E$", r"embedding dimension $d_E$"), fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel(ylab, fontsize=SZ["label"], labelpad=2)
    finish(ax)
    for r in runs or []:                                          # exact positions: a world's runs coincide (+-2%)
        if r.get(field) is not None:
            ax.plot(r["d"], r[field], "o", ms=SZ["ms_var"], mfc=colour(r), mec=INK, mew=SZ["mew_var"], zorder=3)   # John
                                                                                              # 11-15: "more clear"


def panel_cost(ax, runs=None, field="vz", ylab=r"Var$(z)$"):
    """(b) training pairs needed per embedding dimension, the law |S_Training| / d_E = sinh(x)/x, with Var(z) on the y-axis
    as in (a) (John 11-15: "flip the axes of b to make it clear that var(z) is the dependent variable"); transfer to the
    right of the law, as in (d). Dots = every run at its |S_Training| / d_E and its world's measured Var(z): filled =
    transfer, hollow = failure, red = against the law. Runs at the same point have the same lambda."""
    v = np.logspace(np.log10(V0), np.log10(V1), 400)
    with np.errstate(over="ignore", invalid="ignore"):
        need = partners(v)
    X0, X1 = .35, 1e3
    ax.fill_betweenx(v, np.minimum(need, X1), X1, color=INK2, alpha=.07, lw=0, zorder=1)
    ax.plot(need, v, color=INK, lw=SZ["lw_curve"], zorder=2)
    ax.text(100, 1e-3, V2("Transfer", "transfer"), color=INK2, fontsize=SZ["key2"], ha="center", va="center", style="italic")
    ax.text(.42, V2(.32, .17), V2("No transfer", "no transfer"), color=INK2, fontsize=SZ["key2"], ha="left", va="center",
            style="italic")                                      # 12-20: above the runs at 10^-1 (it sat on them)
    ax.text(1.35, 1e-4, V2(r"Law: $\sinh(x)/x$", r"law: $\sinh(x)/x$"), color=INK, fontsize=SZ["key"], ha="left",
            va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(X0, X1); ax.set_ylim(V0, V2(V1_AB, V1))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", r"$10^2$", r"$10^3$"])
    ax.set_yticks(*P10)
    ax.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|\,/\,d_E$", fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel(ylab, fontsize=SZ["label"], labelpad=2)
    finish(ax)
    for r in sorted(runs or [], key=lambda r: r["off"]):        # exact positions; runs against the law drawn last
        if r.get(field) is not None:
            dot(ax, (r["S"] - r["S"] // 10) / r["d"], r[field], r, colour(r), ms=SZ["ms_cost"], z=5 if r["off"] else 4)


# 12-21 (V4; John: "pull a-b together (since they can share y-axes) into a new panel a titled 'Var(z) sets pairs needed for
# transfer' and maybe we can shrink their shared ylim?"): the old (a) and (b) as one pair on one Var(z) axis, 10^-3 to 0.3
# (the runs sit at 1/90 to 1/10; the law is flat at 1 below ~10^-2.5 and needs 10^3 per d_E above ~0.12)
V0_A4, V1_A4 = 1e-3, .3
TITLE_A4 = r"Var$(z)$ sets $|\mathcal{S}_{\mathrm{Training}}|$ needed for transfer"    # John 12-21: |S_Training|, not "pairs"
P10_A4 = ([1e-3, 1e-2, 1e-1], [r"$10^{-3}$", "", r"$10^{-1}$"])   # John 12-21: tick labels at the ends only (a mark at
                                                                   # every decade), Var(z) pulled in between them


def panel_var4(ax, runs=None, field="vz"):
    """(a) left, V4: d_E -> Var(z) (as panel_var) on the pair's Var(z) range; d_E to 10^3, where 1/d_E leaves it"""
    X0, X1 = 2.5, SZ.get("var_dmax", 1e3)  # (John 12-22: "Let's try going to 1e-5 for the entire top row?": var_range,
    VR = SZ.get("var_range", (V0_A4, V1_A4))          # var_ticks; d_E then to 1e5, where 1/d_E reaches 1e-5)
    d = np.logspace(np.log10(X0), np.log10(X1), 200)
    ax.plot(d, 1 / d, color=GREEN, lw=SZ["lw_curve"], zorder=2)
    ax.plot(d, np.full_like(d, 1 / 30), color=BLUE, lw=SZ["lw_curve"], zorder=2)
    bb, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()   # the line's slope -1 on screen, for its label
    ang = np.degrees(np.arctan2(-bb.height * fh / np.log10(VR[1] / VR[0]), bb.width * fw / np.log10(X1 / X0)))
    lab_d = SZ.get("var_label_d", (40, 300))   # (with d_E to 1e5 the two names collided at 40 and 300: var_label_d)
    above = SZ.get("var_label_above")          # (John 12-22: "let's put the unscaled label above the line?")
    ax.text(lab_d[0], (1 / lab_d[0]) * (1.6 if above else 1 / 3.3), r"Unscaled: $1/d_E$", color=tcol(GREEN),
            fontsize=SZ["key"], ha="center", va="bottom" if above else "top", rotation=ang,
            rotation_mode="anchor")                             # (beside its line, where no run sits)
    ax.text(lab_d[1], 1 / 30 * 1.5, "Scaled: 1/30", color=tcol(BLUE), fontsize=SZ["key"], ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(X0, X1); ax.set_ylim(*VR)
    dt = [10 ** k for k in range(1, int(round(np.log10(X1))) + 1)]
    ax.set_xticks(dt, ["10"] + [rf"$10^{k}$" for k in range(2, len(dt) + 1)])
    ax.set_yticks(*SZ.get("var_ticks", P10_A4))
    ax.set_xlabel(r"Embedding dimension $d_E$", fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel(r"Var$(z)$", fontsize=SZ["label"], labelpad=SZ["lpad"]["var"])
    finish(ax)
    for r in runs or []:                                          # exact positions: a world's runs coincide (+-2%)
        if r.get(field) is not None:
            ax.plot(r["d"], r[field], "o", ms=SZ["ms_var"], mfc=colour(r), mec=INK, mew=SZ["mew_var"], zorder=3)


def panel_cost4(ax, runs=None, field="vz", ylab=False):
    """(a) right / (b), V4: the law and every run (as panel_cost) on the pair's Var(z) range; ylab: its own y tick labels
    and label (John 12-21: "split panel a into an a and b again (bringing b's ylabel and ticks back)"), else in the left
    panel. no_red (John 12-21: "make the no transfer region this red"): the side left of / above the law light red"""
    VR = SZ.get("var_range", (V0_A4, V1_A4))
    v = np.logspace(np.log10(VR[0]), np.log10(VR[1]), 400)
    with np.errstate(over="ignore", invalid="ignore"):
        need = partners(v)
    X0, X1 = .35, 1e3
    if SZ.get("cost_regions", True):     # (John 12-22: "In panel b lets remove the 'transfer' 'no transfer', and the
        # red/grey?": cost_regions False)
        ax.fill_betweenx(v, np.minimum(need, X1), X1, color=INK2, alpha=.07, lw=0, zorder=1)
        if SZ.get("no_red"):
            ax.fill_betweenx(v, X0, np.minimum(need, X1), color=RED, alpha=.13, lw=0, zorder=1)
    if not SZ.get("cost_regions", True) and SZ.get("cost_grey"):   # (John 12-22: "should we bring the gray back in panel
        ax.fill_betweenx(v, np.minimum(need, X1), X1, color=INK2, alpha=.07, lw=0, zorder=1)   # b?": the transfer side)
    ax.plot(need, v, color=INK, lw=SZ["lw_curve"], zorder=2)
    if SZ.get("cost_regions", True):
        ax.text(100, 4.5e-3, "Transfer", color=INK2, fontsize=SZ["key2"], ha="center", va="center", style="italic")
        ax.text(.42, .2, "No transfer", color=INK2, fontsize=SZ["key2"], ha="left", va="center", style="italic")
    lx_, ly_, lha = SZ.get("cost_law_at", (1.35, 1.8e-3, "left"))     # (John 12-22: "lets remove 'Law' and put the
    # remainder at the top right of the curve, or maybe below it": cost_law_label, cost_law_at)
    ax.text(lx_, ly_, SZ.get("cost_law_label", r"Law: $\sinh(x)/x$"), color=INK, fontsize=SZ["key"], ha=lha, va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(X0, X1); ax.set_ylim(*VR)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", r"$10^2$", r"$10^3$"])
    yt = SZ.get("var_ticks", P10_A4)
    ax.set_yticks(*(yt if ylab else (yt[0], [])))
    if ylab:
        ax.set_ylabel(r"Var$(z)$", fontsize=SZ["label"], labelpad=SZ["lpad"]["var"])
    ax.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|\,/\,d_E$", fontsize=SZ["label"], labelpad=1.5)
    finish(ax)
    if SZ.get("clear_b"):       # John 12-21 later: "try to get panel b's points to look as clear as panel e's points": as
        # (e) draws them (zscale_theory_fig collapse): no white rims; transfers filled and see-through; failures as rings,
        # every outline first and every white inside over them all, so packed rings stay hollow; the runs against the
        # law then the same way over the rest (a cell's seeds share a position, within 0.4 pt)
        ms, mew = SZ.get("ms_b", SZ["ms_e"]), SZ.get("mew_b", SZ["mew_e"])   # (John 12-22: "in panel b can we please make
        # the scatters larger like in panel a?": ms_b, mew_b as (a)'s ms_var, mew_var)
        pts = [((r["S"] - r["S"] // 10) / r["d"], r[field], colour(r), bool(r["tr"]), bool(r["off"]))
               for r in runs or [] if r.get(field) is not None]
        for k, off in enumerate((False, True)):
            z = 4 + 2 * k
            fil = [p for p in pts if p[4] == off and p[3]]
            hol = [p for p in pts if p[4] == off and not p[3]]
            if fil:
                ax.scatter([p[0] for p in fil], [p[1] for p in fil], s=ms ** 2, c=[p[2] for p in fil], lw=0,
                           alpha=SZ.get("alpha_b", SZ["alpha_e"]), zorder=z, clip_on=False)   # (alpha_b: a cell's
                # seeds share one position here, so see-through dots would look darker where a cell has more seeds)
            if hol:
                xy = ([p[0] for p in hol], [p[1] for p in hol])
                ax.scatter(*xy, s=(ms - mew) ** 2, facecolors="none", edgecolors=[p[2] for p in hol], linewidths=mew,
                           alpha=SZ["alpha_ring"], zorder=z + 1, clip_on=False)
                ax.scatter(*xy, s=(ms - 2 * mew) ** 2, facecolors=SURFACE, edgecolors="none", linewidths=0,
                           zorder=z + 1.01, clip_on=False)
        return
    for r in sorted(runs or [], key=lambda r: r["off"]):        # exact positions; runs against the law drawn last
        if r.get(field) is not None:
            dot(ax, (r["S"] - r["S"] // 10) / r["d"], r[field], r, colour(r), ms=SZ["ms_cost"], z=5 if r["off"] else 4)


def matched_sim(runs):
    """John 12-21 later: "show me how it looks when the curve and runs are shown in the same way, either both using a
    bounding region, or both using a SD fill? And both should include the same amount of data": the simulation
    (zscale_gap_matched.json: zscale_gap_sim.gap at each |S| and world) drawn with the runs' own design. At each tested
    Var(z) = 1/d_E of the original task, as many simulated worlds at each |S| as there are runs there (an untested Var(z):
    the nearest tested one's design); at 1/30, for the scaled task, its 165 runs' design. Returns the Var(z) values,
    the simulated samples at each, the scaled task's matched samples, and the two designs"""
    W = json.load(open(os.path.join(LOGS, "zscale_gap_matched.json")))
    sizes = sorted({r["S"] for r in runs})
    orig = {d: {S: sum(1 for r in runs if r["arm"] == "none" and r["d"] == d and r["S"] == S) for S in sizes}
            for d in sorted({r["d"] for r in runs if r["arm"] == "none"})}
    scaled = {S: sum(1 for r in runs if (r["arm"] == "env" or r["d"] == 30) and r["S"] == S) for S in sizes}
    ks = sorted(W, key=lambda k: 1 / float(k))                                  # Var(z) ascending

    def samples(k, design):
        out = []
        for S, n in design.items():
            v = W[k][str(S)]
            assert len(v["joint"]) >= n, f"Var(z) 1/{k}, |S| {S}: {len(v['joint'])} worlds simulated, {n} needed"
            out += list(np.subtract(v["joint"][:n], v["zblind"][:n]))
        return np.array(out)
    near = lambda k: min(orig, key=lambda d: abs(np.log(d) - np.log(float(k))))
    # (John 12-21 later: "why do the vertical bars not align with the fills behind them?": at 1/30 the band had the
    # original task's d_E 30 design, the bars the scaled task's; now 1/30 has one design, every run there)
    design = lambda k: scaled if near(k) == 30 else orig[near(k)]
    return (np.array([1 / float(k) for k in ks]), [samples(k, design(k)) for k in ks], samples("30.0", scaled),
            orig, scaled)


def spread(a, stat):
    """(low, high): min to max ("range") or mean -+ one SD ("sd")"""
    return (a.min(), a.max()) if stat == "range" else (a.mean() - a.std(ddof=1), a.mean() + a.std(ddof=1))


def ribbon_outline(x, y, group, r, res=.05):
    """the outline of every point within r of the runs' range at each tested level, joined between neighbouring levels:
    the union of the convex hulls of each two neighbouring groups (sorted by x; one group: its own hull), grown by r
    (a distance field on a grid of res pt, contoured at r), then closed by r (grown by r more and shrunk back), so its
    inner corners are rounded too and it still holds every point with a margin of r (all in pt; one array per axis)"""
    from scipy.spatial import ConvexHull
    from scipy.ndimage import distance_transform_edt
    import contourpy
    x, y, group = np.asarray(x, float), np.asarray(y, float), np.asarray(group)
    keys = sorted(set(group.tolist()), key=lambda k: x[group == k].mean())
    parts = [np.isin(group, keys[i:i + 2]) for i in range(max(len(keys) - 1, 1))]
    m = 2 * r + 2
    gx, gy = np.arange(x.min() - m, x.max() + m, res), np.arange(y.min() - m, y.max() + m, res)
    X, Y = np.meshgrid(gx, gy)
    D = np.full(X.shape, np.inf)
    for sel in parts:
        pts = np.column_stack([x[sel], y[sel]])
        try:
            hv = pts[ConvexHull(pts).vertices]                       # counterclockwise
        except Exception:                                            # (flat: its two ends)
            d = pts - pts.mean(0)
            u = np.linalg.svd(d, full_matrices=False)[2][0]
            hv = pts[[np.argmin(d @ u), np.argmax(d @ u)]]
        inside = np.ones(X.shape, bool) if len(hv) > 2 else np.zeros(X.shape, bool)
        dist = np.full(X.shape, np.inf)
        for a, b in zip(hv, np.roll(hv, -1, 0)):
            e = b - a
            t = np.clip(((X - a[0]) * e[0] + (Y - a[1]) * e[1]) / max(e @ e, 1e-12), 0, 1)
            dist = np.minimum(dist, np.hypot(X - a[0] - t * e[0], Y - a[1] - t * e[1]))
            if len(hv) > 2:
                inside &= e[0] * (Y - a[1]) - e[1] * (X - a[0]) >= 0
        D = np.minimum(D, np.where(inside, 0, dist))
    grown = D <= 2 * r                                               # grown by r + r ...
    depth = distance_transform_edt(grown) * res                      # ... and shrunk back by r
    lines = contourpy.contour_generator(gx, gy, depth).lines(r)
    o = max(lines, key=len)
    return o[:, 0], o[:, 1]


def rounded_hull(x, y, r, n_arc=24):
    """the outline of every point within r of the convex hull of (x, y) (all in pt): the hull's edges moved out by r,
    joined by arcs of radius r around its corners; counterclockwise, as two arrays. Points nearly on one line (the hull
    flat) give a pill"""
    from scipy.spatial import ConvexHull
    pts = np.column_stack([x, y]).astype(float)
    try:
        hv = pts[ConvexHull(pts).vertices]                   # counterclockwise
    except Exception:                                        # (flat: the two ends along its long axis)
        d = pts - pts.mean(0)
        u = np.linalg.svd(d, full_matrices=False)[2][0]
        hv = pts[[np.argmin(d @ u), np.argmax(d @ u)]]
    n = len(hv)
    out = []
    for i in range(n):
        p, a, b = hv[i], hv[i - 1], hv[(i + 1) % n]
        e1, e2 = p - a, b - p                                # the edges into and out of this corner
        t1, t2 = np.arctan2(-e1[0], e1[1]), np.arctan2(-e2[0], e2[1])     # their outward normals' angles (ccw hull)
        if n == 2:                                           # (a pill: half a turn around each end)
            t1 = np.arctan2(e1[1], e1[0]) - np.pi / 2
            t2 = t1 + np.pi
        while t2 < t1:
            t2 += 2 * np.pi
        th = np.linspace(t1, t2, n_arc)
        out.append(p + r * np.column_stack([np.cos(th), np.sin(th)]))
    o = np.vstack(out)
    return o[:, 0], o[:, 1]


def panel_worth(ax, vs, gs, runs=None, field="vz", xlab=r"Var$(z)$"):
    """(c) Var(z) -> accuracy that knowing z adds on new pairs (optimal - z-blind): simulation line, logged runs as dots
    (measured). John 11-15: show "Trivial" as red all above the curve and "Transfer" as gray below it"""
    Y1 = .75
    XR = SZ.get("worth_xlim", (V0, V1))       # (John 12-22: "panel c's xlim should match the ylim of panel a and
    # b": worth_xlim, worth_xticks)
    band = None
    if SZ.get("worth_band"):    # John 12-21 later: "for panel c's black curve (that is also simulation) can you also draw
        # it in this bounding box region?": the simulation in 10 worlds (zscale_gap_sim.py --worlds 10; world 0 is the
        # published curve), the curve their mean and a band their range (min to max, as the runs' regions)
        # John 12-21 later: "what is the training set size of d-f runs bounding region? Shouldnt we be doing the
        # calculation of the full curve in the same way?": worth_band_file zscale_gap_sizes.json, the simulation at
        # each |S| of (d)-(f) (50 to 1000) in 5 worlds each: the curve the mean over the sizes (each size its
        # worlds' mean), the band the range over every size and world, as the runs' regions
        f = os.path.join(LOGS, SZ.get("worth_band_file", "zscale_gap_worlds.json"))
        if os.path.exists(f):
            W = json.load(open(f))
            ks = sorted(W, key=lambda k: 1 / float(k))                          # Var(z) ascending
            d = lambda v: np.subtract(v["joint"], v["zblind"])
            if "joint" in W[ks[0]]:                    # worlds: {R: {"joint": [...], "zblind": [...]}}
                G = [d(W[k]) for k in ks]
                mid = np.array([g.mean() for g in G])
            else:                                      # sizes: {R: {|S|: {"joint": [...], "zblind": [...]}}}
                G = [np.concatenate([d(v) for v in W[k].values()]) for k in ks]
                mid = np.array([np.mean([d(v).mean() for v in W[k].values()]) for k in ks])
            lo, hi = np.array([g.min() for g in G]), np.array([g.max() for g in G])
            vs, gs, band = np.array([1 / float(k) for k in ks]), mid, (lo, hi)
            i30 = ks.index("30.0")
            print(f"  (c) curve from {os.path.basename(f)}: {len(G[0])} simulations per Var(z), band "
                  f"{np.min(hi - lo):.3f}-{np.max(hi - lo):.3f} tall (at Var(z) 1/30: {lo[i30]:.3f}-{hi[i30]:.3f}, "
                  f"curve {mid[i30]:.3f})")
    stat = SZ.get("worth_compare")                       # ("range" or "sd": the curve and the runs drawn alike)
    if stat:
        vs, sim, sim30s, orig, scaled = matched_sim(runs)
        gs = np.array([a.mean() for a in sim])
        band = tuple(np.array(x) for x in zip(*[spread(a, stat) for a in sim]))
        lv = sorted(orig, key=lambda d: -d)                                        # Var(z) ascending
        at = lambda r, d: (r["arm"] == "env" or r["d"] == 30) if d == 30 else (r["arm"] == "none" and r["d"] == d)
        xs = np.array([np.exp(np.mean([np.log(r["vz"]) for r in runs if at(r, d)])) for d in lv])
        G = [np.array([r["gap"] for r in runs if at(r, d)]) for d in lv]
        lo, hi = (np.array(x) for x in zip(*[spread(g, stat) for g in G]))
        polys = []
        if SZ.get("cmp_outline"):     # John 12-22: "if we could recover the style of the green region that would be
            # great, I really liked how this looked": the runs' spread at each tested Var(z), joined between neighbours
            # and grown by cmp_hull_r pt (ribbon_outline), light green with a green edge; the scaled task's spread a
            # solid blue pill (rounded_hull of its two ends, cmp_pill_r pt)
            from matplotlib.patches import Polygon
            from matplotlib.colors import to_rgba
            w_pt, h_pt = (ax.get_position().size * ax.figure.get_size_inches()) * 72
            ppd, ppy = w_pt / np.log10(XR[1] / XR[0]), h_pt / (Y1 - 0)
            X, Y = ribbon_outline(np.log10(np.repeat(xs, 2)) * ppd, np.ravel(np.column_stack([lo, hi])) * ppy,
                                  np.repeat(np.arange(len(xs)), 2), SZ["cmp_hull_r"])
            a = SZ["worth_hull_alpha"]                 # (cmp_outline_opaque, John 12-22: "remove the gray within the
            # region covered by the green": the same light green, opaque (its blend over the white it sits on, as the
            # regions stop at its edge), so the simulation's band does not show through it)
            face = (tuple(a * np.array(to_rgba(GREEN)[:3]) + (1 - a) * np.array(to_rgba(SURFACE)[:3])) + (1,)
                    if SZ.get("cmp_outline_opaque") else to_rgba(GREEN, a))
            polys.append(Polygon(np.column_stack([10 ** (X / ppd), Y / ppy]), closed=True, zorder=1.5,
                                 facecolor=face, edgecolor=GREEN, lw=SZ["worth_hull_lw"]))
            g30 = np.array([r["gap"] for r in runs if r["arm"] == "env" or r["d"] == 30])
            x30 = np.exp(np.mean([np.log(r["vz"]) for r in runs if r["arm"] == "env" or r["d"] == 30]))
            X, Y = rounded_hull(np.log10([x30, x30]) * ppd, np.array(spread(g30, stat)) * ppy, SZ["cmp_pill_r"])
            polys.append(Polygon(np.column_stack([10 ** (X / ppd), Y / ppy]), closed=True, zorder=1.6,
                                 facecolor=BLUE, lw=0))
    if stat and SZ.get("worth_regions_clear"):   # John 12-22: "can we try to shift the red so that it doesnt overlap
        # with the gray curve?": Trivial from the top of the simulation's and the runs' fills, Non-trivial up to
        # their bottom (so that the fills sit on white, one shade each), on a fine grid in log Var(z)
        lx = np.linspace(np.log10(vs.min()), np.log10(vs.max()), 800)
        top, bot = np.interp(lx, np.log10(vs), band[1]), np.interp(lx, np.log10(vs), band[0])
        inr = (lx >= np.log10(xs.min())) & (lx <= np.log10(xs.max()))
        top[inr] = np.maximum(top[inr], np.interp(lx[inr], np.log10(xs), hi))
        bot[inr] = np.minimum(bot[inr], np.interp(lx[inr], np.log10(xs), lo))
        for pg in polys:                               # (an outline's edges: where each grid line crosses it)
            v = pg.get_xy(); a, b = np.log10(v[:-1, 0]), np.log10(v[1:, 0])
            for i, x in enumerate(lx):
                k = (a - x) * (b - x) <= 0
                if k.any():
                    t = np.where(b[k] != a[k], (x - a[k]) / np.where(b[k] != a[k], b[k] - a[k], 1), 0)
                    yv = v[:-1, 1][k] + t * (v[1:, 1][k] - v[:-1, 1][k])
                    top[i], bot[i] = max(top[i], yv.max()), min(bot[i], yv.min())
        if SZ.get("worth_red", True):     # (John 12-22: "remove 'Trivial transfer' because that's really over an impossible
            ax.fill_between(10 ** lx, top, Y1, color=RED, alpha=.13, lw=0, zorder=0)   # zone ... remove the red")
        if SZ.get("worth_grey"):
            ax.fill_between(10 ** lx, 0, bot, color=INK2, alpha=.07, lw=0, zorder=0)
    else:
        ax.fill_between(vs, gs, Y1, color=RED, alpha=.13, lw=0, zorder=0)   # John 11-15: no gray "Transfer" under it
        if SZ.get("worth_grey"):              # John 12-21: "the light gray for the transfer region ... (to be c)", as in (b)
            ax.fill_between(vs, 0, gs, color=INK2, alpha=.07, lw=0, zorder=0)
    if band is not None:
        ax.fill_between(vs, *band, color=INK, alpha=SZ.get("worth_band_alpha", .2), lw=0,
                        zorder=SZ.get("worth_band_z", 1.7))          # (1.4: under the runs' regions, 1.5 and 1.6)
    if SZ.get("worth_curve_line", True):     # (John 12-21 later: "how it looks without the solid lines, just the
        ax.plot(vs, gs, color=INK, lw=SZ["lw_curve"], zorder=2)              # semi-transparent fills")
    if SZ.get("worth_regions"):       # John 12-21: "mark the top region as 'Trivial transfer' and the bottom region as
        names = SZ.get("worth_region_names", ("Trivial\ntransfer", "Non-trivial\ntransfer"))   # (John 12-21 later:
        # "change the title to 'Optimal - trivial transfer' so that in the panel we can leave it as Trivial and
        # Non-trivial")
        if names[0]:
            ax.text(*SZ.get("worth_trivial_at", (2e-5, .6)), names[0], color=RED, fontsize=SZ["key2"], ha="left", va="center",
                    style="italic", linespacing=1.0)      # 'Non-trivial transfer'"
        ax.text(*SZ.get("worth_nontrivial_at", (.18, .16)), names[1], color=INK2, fontsize=SZ["key2"], ha="right", va="center", style="italic",
                linespacing=1.0)
    else:
        ax.text(3e-5, .55, "Trivial", color=RED, fontsize=SZ["key2"], ha="left", va="center", style="italic")
    ax.set_xscale("log")
    ax.set_xlim(*XR); ax.set_ylim(SZ.get("worth_ylim0", 0), Y1)       # (worth_ylim0: the axis from the curve, an option)
    ax.set_xticks(*SZ.get("worth_xticks", P10))
    if SZ.get("v4"):                                       # 12-21 (John): the ends only, the label pulled in between them
        y0_ = SZ.get("worth_ylim0", 0)
        ax.set_yticks([y0_, .75], [f"{y0_:g}", "0.75"])
    else:
        ax.set_yticks([0, .25, .5, .75], V2(["0", "0.25", "0.5", "0.75"], ["0", ".25", ".5", ".75"]))   # 12-20: as in (e)
    ax.set_xlabel(xlab, fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel(SZ.get("worth_ylab") or (r"Optimal$-$Trivial" if SZ.get("v4") else "Optimal $-$ Trivial"),   # 12-21: no
                  # word spaces (the minus keeps its own), so it fits between (b)'s end ticks; worth_ylab (John 12-21: "make
                  # Optimal - Trivial the title and try to fit the actual math into the ylabel")
                  fontsize=SZ["label"], labelpad=SZ.get("lpad", {}).get("worth", 2))       # John 11-15:
                                                                             # "Optimal", not "Joint"; 23:20 ET:
                                                                             # "Trivial"
    finish(ax)
    if stat:                  # the runs as the curve: at each tested Var(z) their spread (fill, joined between
        # neighbouring values) and mean (line); grey is the simulation with the same design (matched_sim)
        from matplotlib.patches import Rectangle
        for pg in polys:
            ax.add_patch(pg)
        if not polys:
            ax.fill_between(xs, lo, hi, color=GREEN, alpha=SZ.get("cmp_alpha", .35), lw=0, zorder=1.5)
        if SZ.get("cmp_lines", True):
            ax.plot(xs, [g.mean() for g in G], color=GREEN, lw=SZ.get("cmp_lw", .8), zorder=2.1)
        # the scaled task at 1/30: its runs (blue) and the simulation with their design (grey), side by side
        g30 = np.array([r["gap"] for r in runs if r["arm"] == "env" or r["d"] == 30])
        x30 = np.exp(np.mean([np.log(r["vz"]) for r in runs if r["arm"] == "env" or r["d"] == 30]))
        ppd = ax.get_position().width * ax.figure.get_size_inches()[0] * 72 / np.log10(XR[1] / XR[0])
        w, off = SZ.get("cmp_bar_w", 2.2) / ppd, SZ.get("cmp_bar_off", 0) / ppd         # (decades)
        bars = ((g30, BLUE, -1), (sim30s, INK, 1)) if SZ.get("cmp_sim_bar") else ((g30, BLUE, 0),) if not polys else ()
        for a, c, sgn in bars:
            l, h = spread(a, stat)
            xc = x30 * 10 ** (sgn * off)
            x0, x1 = xc / 10 ** (w / 2), xc * 10 ** (w / 2)
            ax.add_patch(Rectangle((x0, l), x1 - x0, h - l, lw=0, zorder=2.2, facecolor=c,
                                   alpha=SZ.get("cmp_bar_alpha", .9) if c == BLUE else .45))
            if SZ.get("cmp_lines", True):
                ax.plot([x0, x1], [a.mean()] * 2, color="white", lw=.6, solid_capstyle="butt", zorder=2.3)   # mean
        print(f"  (c) {stat}, the same design: " + "; ".join(
            f"1/{d}: runs {spread(g, stat)[0]:.3f}-{spread(g, stat)[1]:.3f} (n {len(g)}), simulation "
            f"{spread(sim[list(1 / vs).index(min(1 / vs, key=lambda R: abs(R - d)))], stat)[0]:.3f}-"
            f"{spread(sim[list(1 / vs).index(min(1 / vs, key=lambda R: abs(R - d)))], stat)[1]:.3f}"
            for d, g in zip(lv, G)) + f"; scaled at 1/30: runs {spread(g30, stat)[0]:.3f}-{spread(g30, stat)[1]:.3f} "
            f"(n {len(g30)}), simulation {spread(sim30s, stat)[0]:.3f}-{spread(sim30s, stat)[1]:.3f} (n {len(sim30s)})")
        if SZ.get("worth_hull_label"):
            ax.annotate(SZ["worth_hull_label"], (np.sqrt(xs[0] * xs[-1]), min(lo)),
                        xytext=(SZ.get("worth_label_dx", 0), -SZ.get("worth_label_gap", 2) - 1.5), textcoords="offset points",
                        ha="center", va="top", fontsize=SZ["key"], color=INK, linespacing=1.0)
        return
    if SZ.get("worth_line_only"):                          # (option: (c) as the simulation alone, no tested worlds)
        return
    if SZ.get("worth_hull"):    # John 12-21 later: "instead of having a square ... maybe we can draw a smoother bounding
        # region that encompasses all of the sampled points like a contour? And we dont need to label 'Simulation'": each
        # task's runs (their Var(z), and the Optimal - Trivial of their world) enclosed by their convex hull grown by
        # worth_hull_r pt (every point within r of the hull), worked out on the page (log Var(z)), so its corners are
        # arcs of one radius. The scaled task's runs all sit at Var(z) 1/30 (within 0.35 pt), so its region is a pill
        from matplotlib.patches import Polygon
        from matplotlib.colors import to_rgba
        w_pt, h_pt = (ax.get_position().size * ax.figure.get_size_inches()) * 72
        ppd, ppy = w_pt / np.log10(XR[1] / XR[0]), h_pt / (Y1 - 0)                   # pt per decade of x, per unit of y
        spans = {}
        for arm, c in (("none", GREEN), ("env", BLUE)):         # (d_E 30, Var(z) = 1/30 unscaled, is in both tasks)
            rs = [r for r in runs or [] if r.get(field) is not None and (r["arm"] == arm or r["d"] == 30)]
            v, g = np.array([r[field] for r in rs]), np.array([r["gap"] for r in rs])
            if SZ.get("worth_hull_shape") == "ribbon":   # John 12-21 later: "I dont understand why the variance of the
                # curve and the runs is different? If we simulated them in the same way, shouldn't the variance be the
                # same?": it is (at each tested Var(z) the runs and the simulated band span nearly the same range);
                # one convex outline around a task's runs bulged between its tested Var(z) values (at 1/30 to
                # 0.52-0.65, where the runs span 0.59-0.64). So: the runs' range at each tested Var(z) (d_E), joined
                # between neighbouring values, grown by r as before, its inner corners rounded too
                X, Y = ribbon_outline(np.log10(v) * ppd, g * ppy, [r["d"] for r in rs], SZ["worth_hull_r"])
            else:
                X, Y = rounded_hull(np.log10(v) * ppd, g * ppy, SZ["worth_hull_r"])
            solid = c == BLUE and SZ.get("worth_hull_solid", True)
            ax.add_patch(Polygon(np.column_stack([10 ** (X / ppd), Y / ppy]), closed=True,
                                 facecolor=to_rgba(c, 1 if solid else SZ["worth_hull_alpha"]), edgecolor=c,
                                 lw=0 if solid else SZ["worth_hull_lw"], zorder=1.5 + solid * .1))
            spans[arm] = (len(rs), v.min(), v.max(), g.min(), g.max(), X.max() - X.min())
        print("  (c) runs enclosed: " + "; ".join(f"{'scaled' if a == 'env' else 'original'} {n} runs, Var(z) "
              f"{v0:.4f}-{v1:.4f}, Optimal - Trivial {g0:.3f}-{g1:.3f} (region {w:.1f} pt wide)"
              for a, (n, v0, v1, g0, g1, w) in spans.items()))
        lab = SZ.get("worth_hull_label")
        if lab and SZ.get("worth_hull_key"):                    # (a key: the region's sample, then the name)
            from matplotlib.patches import FancyBboxPatch

            class HullKey:
                def legend_artist(self, legend, orig, fontsize, hb):
                    w, h, t, rr = hb.width, hb.height, hb.get_transform(), SZ["worth_hull_r"]
                    out = FancyBboxPatch((-hb.xdescent, -hb.ydescent), w, h, boxstyle=f"round,pad=0,rounding_size={rr}",
                                         facecolor=to_rgba(GREEN, SZ["worth_hull_alpha"]), edgecolor=GREEN,
                                         lw=SZ["worth_hull_lw"], transform=t)
                    pw = 2 * rr * .9
                    pill = FancyBboxPatch((-hb.xdescent + w / 2 - pw / 2, -hb.ydescent + h * .15), pw, h * .7,
                                          boxstyle=f"round,pad=0,rounding_size={pw / 2}", facecolor=BLUE, lw=0,
                                          transform=t)
                    for p in (out, pill):
                        hb.add_artist(p)
                    return out
            ax.legend(["hull"], [lab], loc="center left", bbox_to_anchor=SZ.get("worth_hull_key_at", (0, .47)),
                      frameon=False, fontsize=SZ["key"], handlelength=1.4, handletextpad=.5, borderaxespad=.3,
                      borderpad=0, handleheight=SZ.get("worth_key_h", .7), handler_map={str: HullKey()})
        elif lab:                                               # (a direct label, centred under the original task's region)
            v0, v1, g0 = spans["none"][1], spans["none"][2], spans["none"][3]
            ax.annotate(lab, (np.sqrt(v0 * v1), g0), xytext=(SZ.get("worth_label_dx", 0),
                                                              -SZ["worth_hull_r"] - SZ.get("worth_label_gap", 2)),
                        textcoords="offset points", ha="center", va="top", fontsize=SZ["key"], color=INK,
                        linespacing=1.0)
        return
    if SZ.get("worth_boxes"):   # John 12-21 later: "the line to show the full possible range, and then ... some kind of
        # bounding region to indicate the range that we actually use on the x-axis and its variance on the y-axis, and
        # demonstrate that the fixed range is fixed, whereas the other range is not fixed": each task's tested worlds
        # bounded, min to max, in Var(z) (x) and in Optimal - Trivial (y). The original task (Var(z) = 1/d_E, d_E 10-90)
        # spans a decade; the scaled task's worlds all sit at 1/30 (within 0.02 decades, so drawn at worth_box_w pt)
        from matplotlib.patches import Rectangle
        from matplotlib.colors import to_rgba
        ppd = ax.get_position().width * ax.figure.get_size_inches()[0] * 72 / np.log10(XR[1] / XR[0])   # pt per decade of x
        half = SZ["worth_box_w"] / 2 / ppd                                    # the narrowest box, in decades each side
        box = lambda c, xy, w, h: Rectangle(xy, w, h, facecolor=to_rgba(c, SZ["worth_box_alpha"][c == BLUE]),
                                            edgecolor=c, lw=SZ["worth_box_lw"], zorder=1.5 + (c == BLUE) * .1)
        spans = {}
        for arm, c in (("none", GREEN), ("env", BLUE)):         # (d_E 30, Var(z) = 1/30 unscaled, is in both tasks)
            rs = [r for r in runs or [] if r.get(field) is not None and (r["arm"] == arm or r["d"] == 30)]
            v, g = np.array([r[field] for r in rs]), np.array([r["gap"] for r in rs])
            x0, x1 = v.min(), v.max()
            if np.log10(x1 / x0) < 2 * half:
                xm = np.sqrt(x0 * x1)
                x0, x1 = xm / 10 ** half, xm * 10 ** half
            ax.add_patch(box(c, (x0, g.min()), x1 - x0, g.max() - g.min()))
            spans[arm] = (len(rs), v.min(), v.max(), g.min(), g.max())
        print("  (c) tested ranges: " + "; ".join(f"{'scaled' if a == 'env' else 'original'} {n} runs, Var(z) "
              f"{v0:.4f}-{v1:.4f}, Optimal - Trivial {g0:.3f}-{g1:.3f}" for a, (n, v0, v1, g0, g1) in spans.items()))
        if SZ.get("worth_key"):
            from matplotlib.lines import Line2D

            class BoxKey:                 # the key's sample as drawn: a green box with the blue bar inside it
                def legend_artist(self, legend, orig, fontsize, hb):
                    w, h, t = hb.width, hb.height, hb.get_transform()
                    hw = SZ["worth_box_w"] / 2
                    out = box(GREEN, (-hb.xdescent, -hb.ydescent), w, h)
                    bar = box(BLUE, (-hb.xdescent + w / 2 - hw, -hb.ydescent + h * .2), 2 * hw, h * .6)
                    for p in (out, bar):
                        p.set_transform(t)
                        hb.add_artist(p)
                    return out
            line = Line2D([], [], color=INK, lw=SZ["lw_curve"])
            ax.legend([line, "box"], ["Simulation", SZ.get("worth_box_label", "Tested")], loc="center left",
                      bbox_to_anchor=(0, .47), frameon=False, fontsize=SZ["key"], handlelength=1.4, handletextpad=.5,
                      labelspacing=.35, borderaxespad=.3, borderpad=0, handleheight=SZ.get("worth_key_h", .7),
                      handler_map={str: BoxKey()})
        return
    if SZ.get("worth_means"):   # John 12-21: "replace the individual dots with like a mean +- SEM so that so many points
        groups = {}             # arent covering eachother": the runs of each Var(z) level and colour (the scaled worlds,
        for r in runs or []:    # all at 1/30, pooled; d_E 30, green, beside them), mean +- SEM (smaller than the marker)
            if r.get(field) is not None:
                groups.setdefault((colour(r), round(1 / r["var"])), []).append(r)
        at30 = {c for c, k in groups if k == 30}
        # John 12-21 later: "i dont see a mean +/- SEM, i just see fewer dots": the SEMs are 0.002-0.005 (under half a point
        # at print), inside any marker; the bars show the runs' spread instead (worth_err "sd": +-1 SD, 0.011-0.021, so
        # 1-2 pt each way), the markers small enough for the bars to clear them
        for (c, k), rs in sorted(groups.items(), key=lambda kv: kv[0][0] == BLUE):
            g = np.array([r["gap"] for r in rs])
            x = np.mean([r[field] for r in rs]) * ((1 / 1.25 if c == BLUE else 1.25) if len(at30) > 1 and k == 30 else 1)
            err = g.std(ddof=1) * (1 if SZ.get("worth_err") == "sd" else 1 / np.sqrt(len(g)))
            if SZ.get("worth_bars_only"):  # John 12-21 later: "remove the circles themselfs and just color the error bars
                ax.errorbar(x, g.mean(), yerr=err, fmt="none", ecolor=c, elinewidth=1.0, capsize=1.8, capthick=1.0,
                            zorder=3)    # green or blue"
            else:
                ax.errorbar(x, g.mean(), yerr=err, fmt="none", ecolor=INK, elinewidth=.6, capsize=1.6, capthick=.6, zorder=3)
                ax.plot(x, g.mean(), "o", ms=SZ.get("ms_mean", SZ["ms_worth"] + .6), mfc=c, mec=INK, mew=SZ["mew_worth"],
                        zorder=3.1)
        if SZ.get("worth_key"):          # John 12-21 later: "what exactly is the y-axis? Does it differ for the curve and the
            from matplotlib.lines import Line2D             # datapoints?": the same difference, simulated and measured
            from matplotlib.container import ErrorbarContainer
            line = Line2D([], [], color=INK, lw=SZ["lw_curve"])
            bar = ax.errorbar([1e-9], [.5], yerr=[.1], fmt="none", ecolor=INK2, elinewidth=1.0, capsize=1.8, capthick=1.0)
            # (a point off the axis, so that the key's sample has its caps)
            # John 12-21 later: "are you telling me that in panel C, these circles don't actually indicate network data?":
            # they do not; each is the Optimal - Trivial accuracy in a tested world's testing episodes (exact Bayes with the
            # true and the z-averaged likelihood; no network enters), so not "Runs" but "Worlds" (the tested ones)
            ax.legend([line, bar], ["Simulation", "Worlds"], loc="center left", bbox_to_anchor=(0, .47), frameon=False,
                      fontsize=SZ["key"], handlelength=1.4, handletextpad=.5, labelspacing=.35, borderaxespad=.3,
                      borderpad=0)
        return
    for r in runs or []:                                          # every run's own gap at its world's Var(z)
        if r.get(field) is not None:
            ax.plot(r[field], r["gap"], "o", ms=SZ["ms_worth"], mfc=colour(r), mec=INK, mew=SZ["mew_worth"], zorder=3)   # John
                                                                                              # 11-15: larger


def learned(rows):
    """each run's learned Var(z_hat) and |corr(z_hat, z)| (the better of z_ij / z_ji; sign free) from zscale_learned_varz.py:
    runs/learned_varz.json pulled from the cluster + learned_varz_local.json; None where the run saved no net"""
    L = {}
    for f in ("learned_varz.json", "learned_varz_local.json"):
        if os.path.exists(os.path.join(LOGS, f)):
            L.update(json.load(open(os.path.join(LOGS, f))))
    for r in rows:
        x = L.get(key(r))
        r["vzl"] = x["var_learned"] if x else None
        r["cl"] = max(abs(x["corr"]), abs(x.get("corr_swap", 0))) if x else None
        r["clh"] = (max(abs(x["corr_held"] or 0), abs(x.get("corr_swap_held") or 0)) if x and x.get("corr_held") is not None
                    else None)
    return rows


def figure_learned(out, pdf=False):
    """(John 11-15: "Can we see how the learned var Zs look in a-c?") row 1 the world's z (as in the theory figure), row 2
    the same panels at each run's LEARNED Var(z_hat) (only runs that saved a net); the curves stay those of the world"""
    import matplotlib.pyplot as plt
    vs, gs, v_triv, logs = gap_data()
    runs = learned(runs_data())
    L, PW, G, R = .62, 1.85, .72, .2
    HEAD, TT, PH, XL, GAPR, LET = .08, .34, 1.75, .45, .3, .26
    W, H = L + 3 * PW + 2 * G + R, HEAD + 2 * (TT + PH + XL) + GAPR + LET
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    for row, (field, lab, name) in enumerate((("vz", r"Var$(z)$", r"the world's $z$"),
                                              ("vzl", r"Var$(\hat z)$", r"learned $\hat z$"))):
        top = HEAD + row * (TT + PH + XL + GAPR) + TT
        axes = [fig.add_axes([(L + i * (PW + G)) / W, (H - top - PH) / H, PW / W, PH / H]) for i in range(3)]
        panel_var(axes[0], runs, field, lab)
        panel_cost(axes[1], runs, field, lab)
        panel_worth(axes[2], vs, gs, runs, field, lab)
        fig.text(.5, (H - top + TT * .55) / H, name, ha="center", va="center", fontsize=LABEL + 1, color=INK,
                 fontweight="bold")
    for i in range(3):
        fig.text((L + i * (PW + G) + PW / 2) / W, .05 / H, f"({'abc'[i]})", ha="center", va="bottom", fontsize=LETTER,
                 family="DejaVu Sans")
    fig.savefig(out, dpi=300, facecolor=SURFACE)
    print(f"figure -> {out}")
    if pdf:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(out[:-4] + ".pdf", facecolor=SURFACE)
    have = [r for r in runs if r["vzl"] is not None]
    print(f"{len(have)} of {len(runs)} runs have a net")
    for tr in (True, False):
        g = [r for r in have if r["tr"] == tr]
        if g:
            print(f"  {'transfer' if tr else 'failure '}: n {len(g)}, |corr| all {np.median([r['cl'] for r in g]):.2f}, "
                  f"held-out {np.nanmedian([r['clh'] if r['clh'] is not None else np.nan for r in g]):.2f}; "
                  f"learned / world Var median {np.median([r['vzl'] / r['vz'] for r in g]):.2f} "
                  f"(range {min(r['vzl'] / r['vz'] for r in g):.2f}-{max(r['vzl'] / r['vz'] for r in g):.2f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--learned", action="store_true", help="two rows: the world's z, then each run's learned z_hat")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from main.utils import apply_fig_style
    apply_fig_style()
    plt.rcParams["mathtext.fontset"] = "cm"
    if a.learned:
        return figure_learned(a.out if a.out != OUT else OUT.replace(".png", "_learned.png"), a.pdf)
    vs, gs, v_triv, logs = gap_data()
    runs = runs_data()

    L, PW, G, R = .62, 1.85, .72, .2                              # inches
    HEAD, TT, PH, XL, LET = .08, .34, 1.75, .45, .26
    W, H = L + 3 * PW + 2 * G + R, HEAD + TT + PH + XL + LET
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    axes = [fig.add_axes([(L + i * (PW + G)) / W, (LET + XL) / H, PW / W, PH / H]) for i in range(3)]
    panel_var(axes[0], runs)
    panel_cost(axes[1], runs)
    panel_worth(axes[2], vs, gs, runs)
    for i, ax in enumerate(axes):
        x = L + i * (PW + G) + PW / 2
        fig.text(x / W, 1 - (HEAD + TT * .45) / H, TITLES[i], ha="center", va="center", fontsize=LABEL + .5, color=INK)
        fig.text(x / W, .05 / H, f"({'abc'[i]})", ha="center", va="bottom", fontsize=LETTER, family="DejaVu Sans")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=300, facecolor=SURFACE)
    print(f"figure -> {a.out}")
    if a.pdf:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(a.out[:-4] + ".pdf", facecolor=SURFACE)
        print(f"figure -> {a.out[:-4]}.pdf")
    print(f"gap < {GAP_TRIVIAL} below Var(z) = 1/{1 / v_triv:,.0f}; sinh(x)/x at Var 1/10 / 1/30 / 1/90: "
          f"{partners(.1):.0f} / {partners(1 / 30):.2f} / {partners(1 / 90):.2f}; logged gaps "
          + ", ".join(f"{k[0]} {k[1]}: {g:.3f}" for k, g in sorted(logs.items())))


if __name__ == "__main__":
    main()

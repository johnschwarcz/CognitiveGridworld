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
    ang = np.degrees(np.arctan2(-bb.height * fh / np.log10(V1 / V0), bb.width * fw / np.log10(1e5 / 2.5)))
    ax.text(3e3, 1 / 3e3 * 3.2, r"original: $1/d_E$", color=tcol(GREEN), fontsize=SZ["key"], ha="center", va="bottom",
            rotation=ang, rotation_mode="anchor")
    ax.text(3e3, 1 / 30 * 1.5, "scaled: 1/30", color=tcol(BLUE), fontsize=SZ["key"], ha="center", va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(2.5, 1e5); ax.set_ylim(V0, V1)
    ax.set_xticks([10, 100, 1000, 10000, 100000], ["10", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax.set_yticks(*P10)
    ax.set_xlabel(r"embedding dimension $d_E$", fontsize=SZ["label"], labelpad=1.5)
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
    ax.text(100, 1e-3, "transfer", color=INK2, fontsize=SZ["key2"], ha="center", va="center", style="italic")
    ax.text(.42, .17, "no transfer", color=INK2, fontsize=SZ["key2"], ha="left", va="center", style="italic")
    ax.text(1.35, 1e-4, r"law: $\sinh(x)/x$", color=INK, fontsize=SZ["key"], ha="left", va="center")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(X0, X1); ax.set_ylim(V0, V1)
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", r"$10^2$", r"$10^3$"])
    ax.set_yticks(*P10)
    ax.set_xlabel(r"$|\mathcal{S}_{\mathrm{Training}}|\,/\,d_E$", fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel(ylab, fontsize=SZ["label"], labelpad=2)
    finish(ax)
    for r in sorted(runs or [], key=lambda r: r["off"]):        # exact positions; runs against the law drawn last
        if r.get(field) is not None:
            dot(ax, (r["S"] - r["S"] // 10) / r["d"], r[field], r, colour(r), ms=SZ["ms_cost"], z=5 if r["off"] else 4)


def panel_worth(ax, vs, gs, runs=None, field="vz", xlab=r"Var$(z)$"):
    """(c) Var(z) -> accuracy that knowing z adds on new pairs (optimal - z-blind): simulation line, logged runs as dots
    (measured). John 11-15: show "Trivial" as red all above the curve and "Transfer" as gray below it"""
    Y1 = .75
    ax.fill_between(vs, gs, Y1, color=RED, alpha=.13, lw=0, zorder=0)       # John 11-15: no gray "Transfer" under it
    ax.plot(vs, gs, color=INK, lw=SZ["lw_curve"], zorder=2)
    ax.text(3e-5, .55, "Trivial", color=RED, fontsize=SZ["key2"], ha="left", va="center", style="italic")
    ax.set_xscale("log")
    ax.set_xlim(V0, V1); ax.set_ylim(0, Y1)
    ax.set_xticks(*P10)
    ax.set_yticks([0, .25, .5, .75], ["0", ".25", ".5", ".75"])
    ax.set_xlabel(xlab, fontsize=SZ["label"], labelpad=1.5)
    ax.set_ylabel("Optimal $-$ Trivial", fontsize=SZ["label"], labelpad=2)   # John 11-15: "Optimal", not "Joint"; 23:20 ET:
                                                                             # "Trivial"
    finish(ax)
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

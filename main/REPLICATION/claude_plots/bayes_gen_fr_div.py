"""
How well does the Generator predict observations at the end of training, as a function of Factorization Regret (FR)?
The paper's Figure 14 is this script's band figure (plot_band).

Generators of train_bayes_generator.py (no Classifier; Generator + embeddings trained on an observer's answers in the RCC's
feedback format), d_E 30, one run per |S| (25 ... 1,000), at the end of training:
    truth1   the goal's true value only (the other variable's slot empty): can learn only the goal's marginal P(o | r_g)
    naive    both answers sampled from the factorized (Naive) observer's marginals
    joint    both answers sampled from the Joint observer's marginals
    rcc      the RCC's own Generator, conditioned on its Classifier's answers
Per novel-environment episode (T = 30, both variables held out), at the episode's own state r = (r_g, r_c):
    div      divergence of the Generator's predicted observations from the true ones: the sum over the 5 channels of
             KL(Bern(P(o | r)) || Bern(P^(o | r))), nats; P^ = the Generator's prediction given the true values with
             confidence 1 (truth1: given the goal's true value only, as in its training)
    fr       (FR_g + FR_c) / 2 with FR_v = KL(B_T(v) || B~_T(v)) (Joint vs Naive marginal belief at T, nats)
Figures: heat maps over |S| and tenths of FR; one line per bin of 20 equal-count FR bins (bayes_gen_fr_div_lines); bands
from the lowest to the highest FR (bayes_gen_fr_div_band, the paper's). div_floor is the goal-only Generator's floor, the
true marginal P(o | r_g): the best any one-variable model can do.

    cluster:  python bayes_gen_fr_div.py --compute <label> [--batches 4] [--tag _e20k]
    local:    python bayes_gen_fr_div.py [--pull] [--tag _e20k] [--pdf]
    paper:    python bayes_gen_fr_div.py --tag _e30k --band 1 --fr-min .1 --fr-max 10 --pdf
--tag _e20k: the same runs resumed to 20,000 episodes (train_bayes_generator.py --resume-to 20000); _e30k: to 30,000.
-> main/DATA/experimental/bayes_gen_fr/<label>_S<S><tag>.npz (per episode: fr, div, div_floor, novel) and the figures.
Without these per-episode files the paper's figure is drawn from its stored values, bayes_gen_fr_div_band_e30k_values.json
(in git under main/DATA_light/experimental/bayes_gen_fr; recovered from the paper's vector figure, its provenance inside),
which `python main/data_tools.py light-restore` copies into main/DATA. Per-episode files, when present, take precedence;
the other figures and settings need them.
"""
import os, sys, glob, json, argparse, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_fr")
SIZES = (25, 50, 75, 100, 125, 150, 200, 250, 500, 1000)
ROWS = (("truth1", "goal's true value only"), ("naive", "both answers from Naive Bayes"),
        ("joint", "both answers from Joint Bayes"))
B, R, C = 5000, 10, 2
NQ = 10                                      # FR tenths
NQL = 20                                     # the lines figure: 20 equal-count FR bins + colour bar
NETS = os.environ.get("BG_NETS", "")         # local copies: BG_NETS=/experimental/bayes_gen_fr/nets (under main/DATA)


def bern_kl(p, q):
    p, q = p.clamp(1e-6, 1 - 1e-6), q.clamp(1e-6, 1 - 1e-6)
    return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum(-1)


RCC_SIZES = (25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 1000)
RCC_RUNS = lambda S: [f"rcc_rl_S{S}_s0"] + ([f"zflow_s{k}" for k in range(3)] if S == 500 else [])
ORIG_SIZES = (400, 800)      # the paper's Generator: the only stored runs of the paper-era RCC (DATA/RL_state_num_reps)
# the band figure (the paper's, plot_band) is drawn at its printed size, the ICLR \textwidth, for
# \includegraphics[width=\textwidth]: every size below is the printed one in points
TEXTWIDTH = 5.5                                                  # inches
BAND_H = 2.1                                                     # inches: the smallest at which the y label fits
PRINT = dict(tick=7, label=8, title=8, suptitle=9, legend=7, letter=9)    # points, as printed
PANEL_C_INSIDE = True                               # (d)'s dashed line labelled inside (d); False: in the key below

BAND_XLABELS = (25, 100, 250, 1000)          # labelled |S| ticks (every size run keeps a tick mark and a grid line)
BAND_VALUES = "bayes_gen_fr_div_band_e30k_values.json"   # the paper band figure's values (plot_band)


def single_predict(m, sample, keep):
    """train_bayes_generator.predict with only the goal slot (the goal-only Generator's input)"""
    import torch
    B = sample.shape[0]
    emb = m.sample_to_emb(sample * keep.long()) * keep[..., None]
    s = m.sample_to_hid(emb.reshape(B, -1)).unsqueeze(1)
    c = m.conf_to_hid(keep).unsqueeze(1)
    z = m.Z_to_pobs(m.generator_Z())
    s, c, z = m.get_layer_norm(m.gen_stream_norm, (s, c, z))
    pre = s + c + z
    return torch.sigmoid(m.hid_to_pobs(torch.relu(pre + m.gen_hid2hid(torch.relu(pre))))).squeeze().float()


def plugin_hit(m, env, single):
    """per episode: does exact Bayes with the Generator's LEARNED likelihood get the goal right at T? (all R**C joint values
    at confidence 1 -> posterior -> goal marginal; goal-only Generator: its learned marginal, Naive-style, as in its log)"""
    import torch
    dev = env.device
    BR, g = torch.arange(B, device=dev), m.goal_ind.long()
    o = torch.as_tensor(env.obs_flat, device=dev, dtype=torch.float32)                       # (B, T, O)
    out = []
    if single:
        keep = torch.nn.functional.one_hot(g, C).float()
        for r in range(R):
            sample = torch.zeros(B, C, dtype=torch.long, device=dev)
            sample[BR, g] = r
            out.append(single_predict(m, sample, keep))
    else:
        ones = torch.ones(B, C, device=dev)
        for r in range(R ** C):
            m.get_prediction(torch.tensor(np.unravel_index(r, (R,) * C), device=dev).expand(B, C).contiguous(), ones)
            out.append(m.pred_pobs.float())
    P = torch.stack(out, -1).clamp(1e-6, 1 - 1e-6)
    ll = torch.einsum('bto,bok->bk', o, P.log()) + torch.einsum('bto,bok->bk', 1 - o, (1 - P).log())
    if not single:
        post = torch.softmax(ll, -1).reshape(B, R, R)
        ll = torch.where(g[:, None] == 0, post.sum(2), post.sum(1))
    return (ll.argmax(-1) == m.goal_value.long()).float()


def measure(label, S, batches, tag="", run=None, plugin=True, load=None, gen_zflow=True):
    """novel environments only: per episode fr, div (at the own state), div_floor, plugin / joint / naive hit.
    load / gen_zflow: another saved net (path under main/DATA) and its Generator architecture"""
    import torch
    from main.CognitiveGridworld import CognitiveGridworld
    seed = int(run.rsplit("_s", 1)[1]) if run else 0                 # the run's seed rebuilds its environments' split
    np.random.seed(seed); torch.manual_seed(seed)
    env = CognitiveGridworld(mode="RL", ctx_num=C, obs_num=5, realization_num=R, state_num=S, KQ_dim=30, hid_dim=1000,
                             batch_num=B, step_num=30, learn_embeddings=True, gen_zflow=gen_zflow, episodes=1, training=False,
                             checkpoint_every=1, gpu_inference=True, show_plots=False, cuda=0,
                             load_env=load or (f"{NETS}/cluster_runs/{run}" if run else f"{NETS}/bayes_gen/{label}_S{S}_d30_s0{tag}"))
    m, dev = env.model, env.device
    BR = torch.arange(B, device=dev)
    single = label.endswith("1")
    out = {k: [] for k in ("fr", "div", "div_floor", "novel", "plugin", "joint", "naive", "pred", "lik", "lik_m", "goal")}
    for _ in range(batches):
        env.test_set = True
        env.run_generators()
        with torch.no_grad():
            jb = env.gpu_belief(env.joint_likelihood)[:, -1].double().clamp(min=1e-12)
            nb = env.gpu_belief(env.naive_likelihood, naive=True)[:, -1].double().clamp(min=1e-12)
        env.joint_goal_belief = jb[BR, torch.as_tensor(env.goal_ind, device=dev)].float().cpu().numpy()[:, None]
        env.prep_model()
        fr = (jb * (jb.log() - nb.log())).sum(-1).mean(1)                                    # (B,) mean over both variables
        v, g = m.ctx_vals.long(), m.goal_ind.long()
        L = torch.as_tensor(env.joint_likelihood, device=dev, dtype=torch.float32)[BR, :, v[:, 0], v[:, 1]]       # (B, O)
        Lm = torch.as_tensor(env.naive_likelihood, device=dev, dtype=torch.float32)[BR, :, g, v[BR, g]]        # (B, O)
        with torch.no_grad():
            m.MC_to_interactions()
            if single:
                P = single_predict(m, v, torch.nn.functional.one_hot(g, C).float())
            else:
                m.get_prediction(v.contiguous(), torch.ones(B, C, device=dev))
                P = m.pred_pobs.float()
            out["plugin"].append(plugin_hit(m, env, single).cpu().numpy() if plugin else np.full(B, np.nan))
        tv = m.goal_value.long()
        out["joint"].append((jb[BR, g].argmax(-1) == tv).float().cpu().numpy())
        out["naive"].append((nb[BR, g].argmax(-1) == tv).float().cpu().numpy())
        out["fr"].append(fr.float().cpu().numpy())
        out["div"].append(bern_kl(L, P).cpu().numpy())
        out["div_floor"].append(bern_kl(L, Lm).cpu().numpy())
        out["novel"].append(np.ones(B, bool))
        # the predicted and both observers' likelihoods at the episode's state: pred P^(o | r), lik P(o | r_g, r_c), lik_m
        # (B, 2, O) P(o | r_v) per variable
        out["pred"].append(P.cpu().numpy().astype(np.float32))
        out["lik"].append(L.cpu().numpy().astype(np.float32))
        nl = torch.as_tensor(env.naive_likelihood, device=dev, dtype=torch.float32)
        out["lik_m"].append(torch.stack([nl[BR, :, k, v[:, k]] for k in range(C)], 1).cpu().numpy())
        out["goal"].append(g.cpu().numpy().astype(np.int8))
    res = {k: np.concatenate(x) for k, x in out.items()}
    print(f"{run or label} S {S}: novel plug-in {res['plugin'].mean():.3f} joint {res['joint'].mean():.3f} "
          f"naive {res['naive'].mean():.3f} div {res['div'].mean():.3f}", flush=True)
    return res


LIK = ("pred", "lik", "lik_m", "goal")


def add_lik(path, res):
    """merge the likelihood fields into an existing file after checking the episodes are the same ones"""
    old = dict(np.load(path))
    assert np.allclose(old["fr"], res["fr"], rtol=1e-3, atol=1e-4) and np.allclose(old["div"], res["div"], rtol=2e-3, atol=1e-4), path
    np.savez(path, **old, **{k: res[k] for k in LIK})


def compute(label, batches, tag="", lik_only=False):
    """lik_only: recompute without the plug-in and add LIK to the existing files (same episodes, checked)"""
    os.makedirs(OUT, exist_ok=True)
    if label == "rccorig":                               # the paper's Generator, RCC with its
        for S in ORIG_SIZES:                             # own feedback = the stored paper-era runs, one file per seed
            for r in range(3):
                np.savez(os.path.join(OUT, f"rccorig_S{S}_s{r}.npz"),
                         **measure(label, S, batches, run=f"rccorig_S{S}_s{r}", plugin=False,
                                   load=f"/RL_state_num_reps/{S}_{r}", gen_zflow=False))
        return
    if label == "rcc":                                   # the RCC's own Generator, main-text protocol, every run per |S|
        for S in RCC_SIZES:
            runs = [r for r in RCC_RUNS(S)
                    if os.path.exists(os.path.join(ROOT, "main", "DATA", NETS.strip("/"), "cluster_runs", r + "_net.pth"))]
            if runs and lik_only:
                parts = [measure(label, S, batches, run=r, plugin=False) for r in runs]
                add_lik(os.path.join(OUT, f"rcc_S{S}.npz"), {k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
            elif runs:
                parts = [measure(label, S, batches, run=r) for r in runs]
                np.savez(os.path.join(OUT, f"rcc_S{S}.npz"), runs=np.array(runs),
                         **{k: np.concatenate([p[k] for p in parts]) for k in parts[0]})
        return
    for S in SIZES:
        if lik_only:
            add_lik(os.path.join(OUT, f"{label}_S{S}{tag}.npz"), measure(label, S, batches, tag, plugin=False))
        else:
            np.savez(os.path.join(OUT, f"{label}_S{S}{tag}.npz"), **measure(label, S, batches, tag))


def plot(tag="", pdf=False):
    """novel environments only, FR in NQ quantile bins of all novel test episodes pooled over the goal-only runs (fifths
    11:40, tenths 14:20): bayes_gen_fr_div.png = heat maps (y = FR bin, x = |S|), bayes_gen_fr_div_lines.png = the same
    numbers as one line per bin (x = |S|, log y)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from main.utils import fig_path, apply_fig_style
    fs = apply_fig_style()
    data = {(lab, S): dict(np.load(f)) for lab, _ in ROWS for S in SIZES
            if os.path.exists(f := os.path.join(OUT, f"{lab}_S{S}{tag}.npz"))}
    # FR bins from the untagged goal-only runs: FR is the observers' (seeded episodes), so every tag has the same bins
    pooled = np.concatenate([np.load(f)["fr"] for S in SIZES if os.path.exists(f := os.path.join(OUT, f"truth1_S{S}.npz"))])
    edges = np.quantile(pooled, np.linspace(0, 1, NQ + 1))
    names = ([f"$<$ {edges[1]:.2g}"] + [f"{a:.2g}-{b:.2g}" for a, b in zip(edges[1:-2], edges[2:-1])] +
             [f"$>$ {edges[-2]:.2g}"])
    maps, n_ep = {}, 0
    for lab, _ in ROWS:
        M = np.full((NQ, len(SIZES)), np.nan)
        for c, S in enumerate(SIZES):
            if (lab, S) in data:
                d = data[lab, S]
                sel = d["novel"] == 1
                n_ep = sel.sum()
                b = np.clip(np.searchsorted(edges, d["fr"][sel], side="right") - 1, 0, NQ - 1)
                M[:, c] = [d["div"][sel][b == k].mean() for k in range(NQ)]
        maps[lab] = M
    vals = np.concatenate([m.ravel() for m in maps.values()])
    norm = LogNorm(np.nanmin(vals), np.nanmax(vals))
    sub = (r"$d_E = 30$, 1 run per $|\mathcal{S}|$ (" + ("20,000 training episodes each); " if tag else
           "Naive / Joint answers: 6,000 training episodes, goal only: 8,000); ") +
           f"{n_ep:,} novel test episodes per run, 10% in each tenth of FR")
    cb_label = r"$\Sigma_o\,\mathrm{KL}(P(o\,|\,r) \,\|\, \hat P(o\,|\,r))$ at the episode's state (nats)"
    fr_label = r"FR of the episode, $\frac{1}{2}\Sigma_v \mathrm{KL}(B_T(v) \,\|\, \tilde B_T(v))$ (nats), tenths"

    fig, ax = plt.subplots(1, len(ROWS), figsize=(len(ROWS) * 3.3 + 1.3, 3.6), sharey=True, constrained_layout=True)
    for a, (lab, title) in zip(ax, ROWS):
        im = a.imshow(maps[lab], origin="lower", aspect="auto", cmap="RdYlGn_r", norm=norm, interpolation="nearest")
        for k in range(NQ):
            for c in range(len(SIZES)):
                v = maps[lab][k, c]
                a.text(c, k, f"{v:.2f}" if v < 9.95 else f"{v:.0f}", ha="center", va="center", fontsize=fs["legend"] - 4)
        a.set_title(title[0].upper() + title[1:], fontsize=fs["title"] - 3)
        a.set_xticks(range(len(SIZES)))
        a.set_xticklabels([str(S) for S in SIZES], rotation=90)
        a.set_xlabel(r"Number of variables $|\mathcal{S}|$")
    ax[0].set_yticks(range(NQ))
    ax[0].set_yticklabels(names)
    ax[0].set_ylabel(fr_label)
    fig.colorbar(im, ax=ax, shrink=.85, pad=.02).set_label(cb_label)
    fig.suptitle("Divergence of the Generator's predicted observations from the true ones, novel environments, end of "
                 "training\n" + sub, fontsize=fs["legend"])
    out = fig_path(f"bayes_gen_fr_div{tag}.png")
    fig.savefig(out, dpi=200)
    print(out)

    # -div per FR bin, drawn as KL on an inverted log axis with negative tick labels (0 = a perfect likelihood is up); NQL
    # equal-count bins of the pooled FR, the colour bar labelled with the bin edges in nats
    edges = np.quantile(pooled, np.linspace(0, 1, NQL + 1))
    cols = plt.cm.viridis(np.linspace(0, .9, NQL))
    COLS = ROWS + (("rcc", "the RCC, its own feedback"),)
    # short panel titles, panel letters under the panels; settings, counts and bins go in the caption
    LINE_TITLES = {"truth1": "True goal value", "naive": "Naive Bayes actions", "joint": "Joint Bayes actions",
                   "rcc": "Classifier actions"}
    GAIN = "0.55"
    rcc = {S: dict(np.load(f)) for S in RCC_SIZES if os.path.exists(f := os.path.join(OUT, f"rcc_S{S}.npz"))}
    fig, ax = plt.subplots(1, len(COLS), figsize=(len(COLS) * 3.0 + 1.6, 3.5), sharey=True, constrained_layout=True)
    for a, (lab, title) in zip(ax, COLS):
        runs = rcc if lab == "rcc" else {S: data[lab, S] for S in SIZES if (lab, S) in data}
        xs = sorted(runs)
        for k in range(NQL):
            y = []
            for S in xs:
                d = runs[S]
                sel = d["novel"] == 1
                b = np.clip(np.searchsorted(edges, d["fr"][sel], side="right") - 1, 0, NQL - 1) == k
                y.append(np.mean(d["div"][sel][b]))
            a.plot(xs, y, color=cols[k], lw=1.4, marker="o", ms=2.4)
        if lab == "rcc":
            # shaded: how far the RCC's Generator is from the Generator trained on Joint Bayes' answers; means over each
            # run's novel test episodes, at the sizes both have
            common = [S for S in xs if ("joint", S) in data]
            m_rcc = np.array([runs[S]["div"][runs[S]["novel"] == 1].mean() for S in common])
            m_joint = np.array([data["joint", S]["div"][data["joint", S]["novel"] == 1].mean() for S in common])
            a.fill_between(common, m_rcc, m_joint, where=m_joint < m_rcc, interpolate=True, color=GAIN, alpha=.3,
                           lw=0, zorder=1)
            a.plot(common, m_joint, color="k", ls="--", lw=1.4, zorder=5)
            a.plot(common, m_rcc, color="k", lw=1.0, zorder=5)
            # the legend in the empty middle right (the large-|S| lines run along the top, the small-|S| ones along the
            # bottom)
            a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GAIN, alpha=.3, lw=0, label="Generalization\nerror"),
                              plt.Line2D([], [], color="k", ls="--", lw=1.4, label="Panel c")],
                     loc="center right", frameon=False, fontsize=fs["legend"] - 1, handlelength=1.4, handletextpad=.5,
                     borderaxespad=.3, labelspacing=.8)
            print("architectural gap (RCC - Joint answers, mean KL):",
                  {S: round(float(r - j), 3) for S, r, j in zip(common, m_rcc, m_joint)})
        a.set_xscale("log")
        a.set_yscale("log")
        ticks = SIZES if lab != "rcc" else RCC_SIZES
        a.set_xticks(ticks)
        a.set_xticklabels([str(S) for S in ticks], rotation=90)
        a.minorticks_off()
        a.set_xlim(20, 1250)
        n_runs = sum(len(runs[S].get("runs", [0])) for S in xs) if lab == "rcc" else len(xs)
        print(f"lines figure, {lab}: {n_runs} runs at {len(xs)} sizes")             # for the caption
        a.set_title(LINE_TITLES[lab], fontsize=fs["title"] - 4)
        a.set_xlabel(r"Number of variables $|\mathcal{S}|$" + "\n" +           # + the paper's panel letter, sans-serif
                     rf"$\mathsf{{({'abcd'[COLS.index((lab, title))]})}}$")
        a.grid(alpha=.25, lw=.6)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    ax[0].invert_yaxis()                                 # shared y: up = smaller divergence = better
    ax[0].yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1., 3.)))
    ax[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # the label says "likelihood error", so the ticks show the error itself (positive; the axis stays inverted, up =
    # better) instead of -KL
    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"$-${v:g}"))    # negative divergence
    ax[0].set_ylabel("negative divergence (nats)")          # down = more negative = worse
    from matplotlib.colors import ListedColormap, BoundaryNorm
    sm = plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(NQL + 1), NQL), cmap=ListedColormap(cols))
    cb = fig.colorbar(sm, ax=ax, shrink=.9, pad=.01, aspect=30)
    cb.set_ticks(np.arange(0, NQL + 1, 2))
    cb.set_ticklabels(["0"] + [f"{edges[i]:.2g}" for i in range(2, NQL + 1, 2)])        # the lowest edge is ~3e-4
    cb.set_label("FR of the episode (nats)", fontsize=fs["legend"] - 2)
    cb.ax.tick_params(labelsize=fs["legend"] - 3)
    fig.suptitle("Generalization of Generator conditioned on:", fontsize=fs["title"] - 2)
    out = fig_path(f"bayes_gen_fr_div_lines{tag}.png")
    fig.savefig(out, dpi=200)
    print(out)
    if pdf:
        with plt.rc_context({"pdf.fonttype": 42}):                # TrueType fonts, not Type 3
            fig.savefig(out[:-4] + ".pdf")
        print(out[:-4] + ".pdf")


def plot_band(tag="", pdf=False, pct=1., step=10, fr_min=None, fr_max=None, ylinear=False, ylog=False):
    """the lines figure's panels with, per |S|, a band from the mean likelihood error of the episodes in the lowest pct% of FR
    to that of the highest pct% (edges in the colour bar's end colours) and the mean over all episodes (black); the FR tails are
    quantiles of the same pooled goal-only FR as the bins. -> bayes_gen_fr_div_band<tag>.png / .pdf. At pct 1 the tails hold
    ~180-460 of a run's 20,000 novel episodes (s.e. <= ~10% of the tail mean), except |S| 25's high tail: 54 episodes"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from main.utils import fig_path, apply_fig_style
    apply_fig_style()
    # camera-ready: printed sizes (TEXTWIDTH, PRINT); math in Computer Modern, so |S|, P, Z, o and r match the serif text
    # and the paper's own symbols (mathtext's default set them in DejaVu Sans / STIX)
    plt.rcParams.update({
        "text.hinting": "no_hinting",       # the layout measures its text with this: not left to a computer's matplotlibrc
        "font.size": PRINT["label"], "axes.labelsize": PRINT["label"], "axes.titlesize": PRINT["title"],
        "legend.fontsize": PRINT["legend"], "xtick.labelsize": PRINT["tick"], "ytick.labelsize": PRINT["tick"],
        "mathtext.fontset": "cm", "axes.linewidth": .6, "lines.linewidth": 1.,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .45, "ytick.minor.width": .45,
        "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 3})
    data = {(lab, S): dict(np.load(f)) for lab, _ in ROWS for S in SIZES
            if os.path.exists(f := os.path.join(OUT, f"{lab}_S{S}{tag}.npz"))}
    # without the per-episode inputs, and with the paper's settings: its stored values (BAND_VALUES, light: in git,
    # restored into OUT by `python main/data_tools.py light-restore`); inputs, when present, take precedence
    stored = None
    if not data and os.path.exists(f := os.path.join(OUT, BAND_VALUES)):
        stored = json.load(open(f))
        if (tag, pct, step, fr_min, fr_max) != tuple(stored["settings"][k] for k in ("tag", "pct", "step", "fr_min", "fr_max")):
            stored = None                               # other settings: other bins, the stored curves do not apply
        else:
            print(f"band figure: no per-episode inputs for {tag}, drawing the stored values {f}")
    if stored is None:
        pooled = np.concatenate([np.load(f)["fr"] for S in SIZES
                                 if os.path.exists(f := os.path.join(OUT, f"truth1_S{S}.npz"))])
        # FR bins with the extreme pct% tails at both ends and step% bins between; the strip between successive bins'
        # curves is filled in the colour of its FR
        qs = [0, pct] + list(range(step, 100, step)) + [100 - pct, 100]
        edges = np.quantile(pooled, np.array(qs) / 100)
        if fr_min is not None:  # the band begins at
            keep = edges > fr_min   # FR = fr_min nats; episodes below it leave the band only (the mean line keeps all)
            qs = [None] + [q for q, k in zip(qs, keep) if k]
            edges = np.concatenate([[fr_min], edges[keep]])
        if fr_max is not None:  # and ends at fr_max (the top 1% held only 54 episodes at |S| 25)
            keep = edges < fr_max
            qs = [q for q, k in zip(qs, keep) if k] + [None]
            edges = np.concatenate([edges[keep], [fr_max]])
        K = len(edges) - 1
    else:
        K = len(stored["Y"]["truth1"])
    cmap_cols = plt.cm.viridis(np.linspace(0, .9, K))
    strip = plt.cm.viridis(np.linspace(0, .9, K)[:-1] + .45 / (K - 1))       # the colour between bins k and k + 1
    rcc = {S: dict(np.load(f)) for S in RCC_SIZES if os.path.exists(f := os.path.join(OUT, f"rcc_S{S}.npz"))}
    cols = ROWS + (("rcc", "the RCC, its own feedback"),)
    titles = {"truth1": "True goal value", "naive": "Naive Bayes actions", "joint": "Joint Bayes actions",
              "rcc": "Classifier actions"}
    GAIN = "0.55"
    fig, ax = plt.subplots(1, len(cols), figsize=(TEXTWIDTH, BAND_H), sharey=True, layout="constrained")
    # below the layout: the shared x label's row and the panel letters' row (placed after the layout, below)
    band = (1.4 * PRINT["label"] + 1.25 * PRINT["letter"] + .5) / (72 * BAND_H)
    fig.get_layout_engine().set(rect=(0, band, 1, 1 - band))
    all_y = []
    # only the |S| with runs of all four kinds (the RCC's 300 / 400 have no Generator runs)
    sizes = stored["sizes"] if stored else sorted(set(rcc).intersection(*({S for (l, S) in data if l == lab} for lab, _ in ROWS)))
    print(f"band figure |S| (all 4 agents): {sizes}")
    for a, (lab, _), letter in zip(ax, cols, "abcd"):
        if stored:                                       # the stored bin curves and means (see BAND_VALUES)
            xs, Y, mean = sizes, np.array(stored["Y"][lab]), np.array(stored["mean"][lab])
        else:
            runs = {S: rcc[S] for S in sizes} if lab == "rcc" else {S: data[lab, S] for S in sizes}
            xs = sorted(runs)
            nov = {S: runs[S]["novel"] == 1 for S in xs}
            Y = np.array([[runs[S]["div"][nov[S]][np.clip(np.searchsorted(edges, runs[S]["fr"][nov[S]], side="right") - 1,
                                                          0 if fr_min is None else -1, K - 1 if fr_max is None else K)
                                                  == k].mean() for S in xs]
                          for k in range(K)])
            mean = np.array([runs[S]["div"][nov[S]].mean() for S in xs])
        all_y.append(Y)
        for k in range(K - 1):
            a.fill_between(xs, Y[k], Y[k + 1], color=strip[k], alpha=.6, lw=0, zorder=2)
        a.plot(xs, Y[0], color=cmap_cols[0], lw=.5, zorder=3)          # printed widths (were .8 / 1.4 at x0.40)
        a.plot(xs, Y[-1], color=cmap_cols[-1], lw=.5, zorder=3)
        a.plot(xs, mean, color="k", lw=1.1, zorder=5)
        print(f"band {lab}: " + ", ".join(f"S{S} {l:.3g}-{h:.3g} (mean {m:.3g})" for S, l, h, m in zip(xs, Y[0], Y[-1], mean)))
        if lab == "rcc":                                 # as in the lines figure: the gap to the Joint-actions Generator
            if stored:
                common, m_rcc, m_joint = xs, mean, np.array(stored["mean"]["joint"])
            else:
                common = [S for S in xs if ("joint", S) in data]
                m_rcc = np.array([runs[S]["div"][nov[S]].mean() for S in common])
                m_joint = np.array([data["joint", S]["div"][data["joint", S]["novel"] == 1].mean() for S in common])
            a.fill_between(common, m_rcc, m_joint, where=m_joint < m_rcc, interpolate=True, color=GAIN, alpha=.3,
                           lw=0, zorder=1)
            a.plot(common, m_joint, color="k", ls="--", lw=1.1, zorder=5)
            # camera-ready: at ~1 in wide, (d) has no empty corner as wide as "Generalization error" (61 pt at 7 pt): its
            # legend goes on one line under (d), in the row of the shared x label (placed after the layout, below)
            gap_handles = [plt.Rectangle((0, 0), 1, 1, color=GAIN, alpha=.3, lw=0, label="Generalization error")]
            if PANEL_C_INSIDE:                           # the "Panel c" key in (d) itself, at its empty top
                a.legend(handles=[plt.Line2D([], [], color="k", ls="--", lw=1.1, label="Panel c")],   # left, styled
                         loc="upper left", frameon=False, handlelength=1.6)                      # like (a)'s key
            else:
                gap_handles.append(plt.Line2D([], [], color="k", ls="--", lw=1.1, label="Panel c"))
        a.set_xscale("log")
        if ylog:                                         # pure log, no 0 tick
            a.set_yscale("log")
        elif not ylinear:
            a.set_yscale("symlog", linthresh=.01, linscale=.4)  # linear below .01
        # camera-ready: at ~1 in per panel the ten sizes cannot all carry a label (100 / 125 / 150 sit 3.5 pt apart, even
        # rotated): horizontal labels at BAND_XLABELS; every size run keeps a tick mark and a grid line
        a.set_xticks([S for S in sizes if S in BAND_XLABELS])
        a.set_xticks([S for S in sizes if S not in BAND_XLABELS], minor=True)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlim(20, 1250)
        a.set_title(titles[lab])
        a.grid(which="both", alpha=.25, lw=.4)
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
    # top tick y = 0 (an exact likelihood); plotted is the KL from the true likelihood at the episode's true state to the
    # Generator's (the 5 channels are independent given r, so the sum of their Bernoulli KLs is exactly this KL), not the
    # training loss J(P~ || P^(. | r^))
    y_max = (1.05 if ylinear else 1.4) * max(np.nanmax(np.concatenate([Y.ravel() for Y in all_y])),
                      max(np.nanmax(l.get_ydata()) for a in ax for l in a.get_lines()))
    y_min = .7 * min(np.nanmin(np.concatenate([Y.ravel() for Y in all_y])),
                     min(np.nanmin(l.get_ydata()) for a in ax for l in a.get_lines()))
    ax[0].set_ylim(y_max, y_min if ylog else 0)          # shared y, inverted: 0 on top, down = more negative = worse
    ax[0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(7) if ylinear else
                                  matplotlib.ticker.FixedLocator([.01, .03, .1, .3, 1, 3] if ylog else
                                                                 [0, .01, .03, .1, .3, 1, 3]))
    ax[0].yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: "0" if v == 0 else f"$-${v:g}"))
    # camera-ready: "(nats)" on a second line; on one line the label (111 pt at 8 pt) outgrew the panels' height
    ax[0].set_ylabel(r"$-\mathrm{KL}\,(P_Z(\mathbf{o} \mid \mathbf{r}) \,\|\, \hat{P}_{\hat{Z}}(\mathbf{o} \mid \mathbf{r}))$"
                     + "\n(nats)")
    ax[0].legend(handles=[plt.Line2D([], [], color="k", lw=1.1, label="Mean over\nepisodes")],   # (one line outgrew (a))
                 loc="upper left", frameon=False, handlelength=1.6)
    from matplotlib.colors import ListedColormap, BoundaryNorm
    sm = plt.cm.ScalarMappable(norm=BoundaryNorm(np.arange(K + 1), K), cmap=ListedColormap(cmap_cols))
    cb = fig.colorbar(sm, ax=ax, shrink=.9, pad=.01, aspect=22)
    if stored:                                          # the stored ticks and labels (the inner bin edges are not stored)
        shown, tick_labels = stored["cbar_ticks"], stored["cbar_labels"]
    else:
        if fr_min is not None or fr_max is not None:    # the band's two ends and the median
            shown = sorted({0, K} | {i for i, q in enumerate(qs) if q == 50})
        else:
            shown = [i for i, q in enumerate(qs) if q in (pct, step, 50, 100 - pct)]  # (100 - step would crowd 100 - pct)
        tick_labels = [f"{edges[i]:.2g}" for i in shown]
    cb.set_ticks(shown)
    cb.set_ticklabels(tick_labels)
    cb.set_label("FR of the episode (nats)", fontsize=PRINT["label"])
    cb.ax.tick_params(labelsize=PRINT["tick"])
    st = fig.suptitle("Generalization of Generator conditioned on:", fontsize=PRINT["suptitle"])
    # camera-ready: one x label for the four panels ("number of variables |S|" is wider than a panel at 8 pt), centred
    # under them; the panel letters on their own line below everything, centred under each panel, in the sans-serif of
    # the paper's other figures (DejaVu Sans; were the x labels' second line, printed at 3.8 pt). Both rows sit in the
    # band reserved below the layout, placed from the tick labels' measured bottom.
    fig.canvas.draw()
    st.set_x((ax[0].get_position().x0 + ax[-1].get_position().x1) / 2)     # centred over the panels
    rend = fig.canvas.get_renderer()
    pt = 1 / (72 * BAND_H)                              # one point in figure fraction (vertical)
    low = min(a.get_tightbbox(rend).y0 for a in ax) / fig.bbox.height
    xl = fig.text((ax[0].get_position().x0 + ax[-1].get_position().x1) / 2, low - pt,
                  r"Number of variables $|\mathcal{S}|$", ha="center", va="top", fontsize=PRINT["label"])
    xb = xl.get_window_extent(rend)                     # (d)'s legend: that row, flush with the figure's right edge
    fig.legend(handles=gap_handles, loc="center right", ncol=2, frameon=False, handlelength=1.4, handletextpad=.5,
               columnspacing=1.2, borderpad=0., borderaxespad=0., bbox_transform=fig.transFigure,
               bbox_to_anchor=(1 - 2 / (72 * TEXTWIDTH), (xb.y0 + xb.y1) / 2 / fig.bbox.height))
    low = xb.y0 / fig.bbox.height - 2 * pt
    for a, letter in zip(ax, "abcd"):
        p = a.get_position()
        fig.text((p.x0 + p.x1) / 2, low, f"({letter})", ha="center", va="top", family="DejaVu Sans",
                 fontsize=PRINT["letter"])
    out = fig_path(f"bayes_gen_fr_div_band{tag}" + ("_linear" if ylinear else "_loglog" if ylog else "") + ".png")
    fig.savefig(out, dpi=400)
    print(out)
    if pdf:
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(out[:-4] + ".pdf")
        print(out[:-4] + ".pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compute")
    ap.add_argument("--batches", type=int, default=4)
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--tag", default="")
    ap.add_argument("--lik-only", action="store_true", help="add pred / lik / lik_m / goal to the existing files")
    ap.add_argument("--pdf", action="store_true", help="also save the lines figure as a PDF")
    ap.add_argument("--band", type=float, default=None, help="draw the FR-tail band figure with these tails (percent)")
    ap.add_argument("--fr-min", type=float, default=None, help="band figure: start the FR band at this FR (nats)")
    ap.add_argument("--fr-max", type=float, default=None, help="band figure: end the FR band at this FR (nats)")
    ap.add_argument("--ylinear", action="store_true", help="band figure: linear y axis -> ..._linear.png")
    ap.add_argument("--ylog", action="store_true", help="band figure: pure log y axis (no 0 tick) -> ..._loglog.png")
    a = ap.parse_args()
    if a.compute:
        import torch
        torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 8)))
        compute(a.compute, a.batches, a.tag, a.lik_only)
        return
    if a.pull:
        os.makedirs(OUT, exist_ok=True)
        subprocess.run(f"scp -q -o BatchMode=yes 'elsc-cluster:cgw/main/DATA/experimental/bayes_gen_fr/*{a.tag}.npz' {OUT}/", shell=True)
    if a.band:
        plot_band(a.tag, a.pdf, a.band, fr_min=a.fr_min, fr_max=a.fr_max, ylinear=a.ylinear, ylog=a.ylog)
        return
    plot(a.tag, a.pdf)


if __name__ == "__main__":
    main()

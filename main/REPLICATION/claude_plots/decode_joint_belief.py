"""How well a network's state decodes the Optimal (Joint) Bayes joint belief, through inference (18 Dec 2026; John: "how
well (or poorly) the network dynamics (short and long term streams) can decode the optimal Bayes joint beliefs? ... a
2x2 figure and R^2 through inference, each panel having 2 curves (for decoding from h_t or c_t) with the top row being
decoding from the marginal output network, bottom row being decoding from the joint output (joint supervision)
network, left column being the largest fully trained, and right column being the largest ESN").

Drawn as one row (John, 18 Dec: "combine both rows into 1 and have the 'joint output' be dashed"): fully trained | ESN,
h_t and c_t by colour, marginal output solid and joint output dashed. Marginal output: Figure 1's trained RNN
(sanity/fully_trained_ctx_2_e5, 1,000 units) and the paper's largest ESN (sanity_default_reps/
reservoir_ctx_2_10000N_rep0, 10,000 units), on the scan's environments (SCAN_NETS, scan_probes: below; Figure 1's
1,000-unit ESN, scan_echo, for comparison). Joint output: the training-dynamics family's networks, one
seed and so one world (K, Q), as archived (its 10,000-unit ESNs and its jointly supervised trained network,
joint_trained_jl, were never uploaded, and no other joint-output network is larger): all 1,000 units,
    trained                 trained, marginal output (goal loss)
    echo                    echo state network (LSTM frozen at initialisation), marginal output
    joint_trained           trained, joint output (100 cells), goal loss
    joint_echo_jl           echo state network, joint output, joint supervision (KL from Bayes's joint, every step)
    joint_echo              echo state network, joint output, goal loss (the like-for-like partner of joint_trained)
Each is replayed in fp32 on the archived probe set (training_dynamics/analysis/probes.npz: 50 environments of that
world x 100 cells x 2 streams, with Bayes's exact joint log posterior at every step). At every step t, the ridge
regression of Bayes's joint log posterior (100 cells, floored 30 nats below its maximum, centred: td_analysis's target)
on h_t (the short-term stream, the LSTM's output) and, separately, on c_t (the long-term stream, its cell state) is
scored by R^2 on held-out environments, with td_analysis.ridge_r2's model: features standardized on the fitting runs,
penalty c tr(X'X) / D, refit on training + validation (20 + 5 environments), tested on the other 25 (R^2 pooled over
the 100 target cells). Three changes to its protocol, all in ridge():
  - c is chosen by grouped 5-fold cross-validation over the 25 training + validation environments (whole environments
    held out per fold), not on the 5 validation environments alone: with 4 or 5 environments the choice is noisy
    enough to put dips in single curves (the 1,000-unit scan ESN's R^2 fell from .46 to .27 at step 2 and rose to .37 at
    step 4; with cross-validation .44, .36, .39, .37), and for the 10,000-unit ESN the validation environments picked
    c = 100 where the test environments do best near 1 (step-1 R^2 .31 against .46);
  - the grid of c runs from 1e-4 to 1e3 (RIDGE_C; td_analysis's stops at 1, which the 10,000-unit ESN chose at every
    step: with more units than runs, a given c is a weaker penalty relative to the kernel's spectrum);
  - units whose spread over the fitting runs is below 1% of the largest are dropped first (SD_DROP). Standardizing a
    unit that is all but silent in the fitting environments and active in some test ones blows its test activity up:
    one such unit (SD 0.0008 on fitting, 0.17 on test) took joint_trained's step-1 R^2 from h_t to -1.29 (0.89 without
    it); at every other step and network the cut moves R^2 by 0.004 at most.
With more units than fitting runs (the 10,000-unit networks) the same regression is solved in its dual form.

    python main/REPLICATION/claude_plots/decode_joint_belief.py RUN [out.npz]      (fetches what it needs; RUN: a
        training-dynamics run above or scan_trained / scan_echo / scan_esn10k, about 1 min each, the 10k ESN ~1 h)
    python main/REPLICATION/claude_plots/decode_joint_belief.py plot out.png scan_trained.npz joint_trained.npz \
        scan_esn10k.npz joint_echo_jl.npz
"""
import json
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), HERE]

RUNS = {"trained": "ckpt_ep49995", "echo": "ckpt_ep49995", "joint_trained": "ckpt_ep49995",
        "joint_echo_jl": "ckpt_ep49995", "joint_echo": "ckpt_ep49995",
        "echo_N10000_b8k": "final", "joint_echo_N10000_jl": "final", "joint_trained_jl": "ckpt_ep49995"}  # not archived
SEED = 20261029
RIDGE_C = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100., 1000.)   # td_analysis.RIDGE_C (to 1), extended upward
FOLDS = 5                                      # penalty: grouped cross-validation, whole environments
SD_DROP = 1e-2                                 # units with spread below this fraction of the largest: dropped
TD_REL = "experimental/training_dynamics"


def ensure(run):
    """the probe set, the run's config and its checkpoint, fetched or copied if missing"""
    from main.data_tools import fetch
    data = os.path.join(ROOT, "main", "DATA")
    for rel in (f"{TD_REL}/analysis/probes.npz", f"{TD_REL}/{run}_s{SEED}/{RUNS[run]}_net.pth"):
        if not os.path.exists(os.path.join(data, rel)):
            print("fetching", rel, flush=True)
            fetch(rel)
    cfg = os.path.join(data, TD_REL, f"{run}_s{SEED}", "run.json")
    if not os.path.exists(cfg):
        import shutil
        shutil.copy(os.path.join(ROOT, "main", "DATA_light", TD_REL, f"{run}_s{SEED}", "run.json"), cfg)


def build(run, dev):
    """the network (fp32 LSTM, on dev) as td_analysis.build makes it, from its final checkpoint"""
    import torch
    import td_analysis as td
    from main.CognitiveGridworld import CognitiveGridworld
    cfg = td._cfg(run)
    arch = {k: cfg[k] for k in ("reservoir", "output_joint", "readin_depth", "readout_depth") if k in cfg}
    st = np.random.get_state()
    with td._quiet():
        agent = CognitiveGridworld(mode="SANITY", cuda=0, episodes=0, training=False, batch_num=2, step_num=td.T,
                                   realization_num=td.R, obs_num=td.NO, state_num=500, ctx_num=td.C,
                                   hid_dim=cfg["hid_dim"], learn_embeddings=False, show_plots=False,
                                   load_env=f"{TD_REL}/{run}_s{SEED}/{RUNS[run]}", **arch)
    np.random.set_state(st)
    m = agent.model.eval().float().to(dev)
    return m


def ridge(X, Y, P, env, dev, cs):
    """(test R^2, c) of the ridge regression of Y on X: td_analysis.ridge_r2's model (features standardized on the fitting
    runs, free intercept, penalty c tr(X'X) / D), with c chosen by grouped cross-validation over the fitting +
    validation environments (FOLDS folds of whole environments, R^2 pooled over them; for the selection the features
    are scaled once on all of them, and centred in each fold), then refit on all of them and tested on the test
    environments. Solved in the primal (units <= runs) or the dual (more units: kernels, computed once)"""
    import torch
    trv = np.concatenate([P["dec_train"], P["dec_val"]])
    fv, test = np.isin(env, trv), np.isin(env, P["dec_test"])
    Xd, Yd, D = X.double(), Y.double(), X.shape[1]
    Xf, Yf, env_f = Xd[torch.as_tensor(fv, device=dev)], Yd[torch.as_tensor(fv, device=dev)], env[fv]
    mx, sx = Xf.mean(0), Xf.std(0).clamp_min(1e-6)
    Xs = (Xf - mx) / sx
    Xt = (Xd[torch.as_tensor(test, device=dev)] - mx) / sx
    dual = D > len(Xs) * (FOLDS - 1) / FOLDS
    K = Xs @ Xs.T if dual else None                                              # centred on all of fv
    sse, sst = np.zeros(len(cs)), 0.
    for grp in np.array_split(np.random.default_rng(0).permutation(trv), FOLDS):
        o = torch.as_tensor(np.isin(env_f, grp), device=dev)
        i = ~o
        Yi, Yo = Yf[i], Yf[o]
        my = Yi.mean(0)
        if dual:                                                                 # the fold's centring, on the kernel
            Kii, Koi = K[i][:, i], K[o][:, i]
            ai, ao = Kii.mean(1), Koi.mean(1)
            bb = ai.mean()
            ev, U = torch.linalg.eigh((Kii - ai[:, None] - ai[None, :] + bb).float())
            ev, U = ev.double().clamp_min(0), U.double()
            A, Bm = (Koi - ao[:, None] - ai[None, :] + bb) @ U, U.T @ (Yi - my)
        else:
            m = Xs[i].mean(0)
            Xi = Xs[i] - m
            ev, V = torch.linalg.eigh((Xi.T @ Xi).float())
            ev, V = ev.double().clamp_min(0), V.double()
            A, Bm = (Xs[o] - m) @ V, V.T @ (Xi.T @ (Yi - my))
        lam = ev.sum() / D
        for k, c in enumerate(cs):
            sse[k] += ((Yo - ((A / (ev + c * lam)) @ Bm + my)) ** 2).sum().item()
        sst += ((Yo - Yo.mean(0)) ** 2).sum().item()
    best = cs[int(np.argmax(1 - sse / sst))]
    my = Yf.mean(0)
    if dual:
        ev, U = torch.linalg.eigh(K)
        A, Bm = (Xt @ Xs.T) @ U, U.T @ (Yf - my)
    else:
        ev, V = torch.linalg.eigh(Xs.T @ Xs)
        A, Bm = Xt @ V, V.T @ (Xs.T @ (Yf - my))
    ev = ev.clamp_min(0)
    Yt = Yd[torch.as_tensor(test, device=dev)]
    Yhat = (A / (ev + best * ev.sum() / D)) @ Bm + my
    return 1 - ((Yt - Yhat) ** 2).sum().item() / ((Yt - Yt.mean(0)) ** 2).sum().item(), best


def decode_step(states, lp, P, fit_rows, dev):
    """[(R^2, c)] of Bayes's joint log posterior lp (n, 100) at one step from each of states (h_t, c_t)"""
    import torch
    import td_analysis as td
    clr = torch.maximum(lp, lp.max(-1, keepdim=True).values - td.FLOOR)
    Y = clr - clr.mean(-1, keepdim=True)
    out = []
    for X in states:
        sd = X[fit_rows].std(0)
        out.append(ridge(X[:, sd > SD_DROP * sd.max()], Y, P, P["env"], dev, RIDGE_C))
    return out


def decode(run, dev_name="cpu"):
    import torch
    import gradflow_analysis as ga
    import td_analysis as td
    dev = torch.device(dev_name)
    torch.set_num_threads(int(os.environ.get("DECODE_THREADS", os.cpu_count() or 4)))
    P = dict(np.load(os.path.join(ROOT, "main", "DATA", TD_REL, "analysis", "probes.npz")))
    m = build(run, dev)
    n, T = len(P["obs"]), td.T
    obs = torch.as_tensor(P["obs"], dtype=torch.float32, device=dev)
    zin = torch.as_tensor(P["Z"][P["env"]], dtype=torch.float32, device=dev).reshape(n, -1)
    W_ih, W_hh, b = (w.float() for w in ga.lstm_weights(m))
    H = W_hh.shape[1]
    fitn = int(np.isin(P["env"], P["dec_train"]).sum())
    fit_rows = torch.as_tensor(np.isin(P["env"], P["dec_train"]), device=dev)
    dual = H > fitn
    print(f"{run}: {H} units, {n} probe runs; ridge in its {'dual' if dual else 'primal'} form", flush=True)
    r2 = np.full((T, 2), np.nan)
    pen = np.full((T, 2), np.nan)
    h, c = td._start(m, n)
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            x = td._readin(m, obs[:, t], zin)
            h, c, _ = td._cell(x @ W_ih.T + b + h @ W_hh.T, c)
            lp = torch.as_tensor(P["logpost"][:, t], dtype=torch.float32, device=dev)
            for a, (rr, cc) in enumerate(decode_step((h, c), lp, P, fit_rows, dev)):
                r2[t, a], pen[t, a] = rr, cc
            print(f"  step {t + 1:2d}: R^2 from h {r2[t, 0]:.3f}, from c {r2[t, 1]:.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)
    return r2, pen, H


# The scan's world (18 Dec 2026; John: "But you were just using 10k ESN data"): the paper's largest ESN (N = 10,000,
# marginal output) was trained with marginal outputs only and never in the training-dynamics family's world, so the
# marginal-output curves decode it with Figure 1's networks on the scan's environments (fig1c_build_scan: the simulator's seeded test
# batch, the first 40 distinct asymmetric tables). Each run has its own K, Q (its world's state embeddings), but a
# network sees an environment only through Z, computed from that environment's K, Q, so it can be replayed on any
# world's environments (the 10k ESN's estimates on the scan's streams are as close as Naive Bayes's: fig1c_esn10k_runs).
SCAN_NETS = {"scan_trained": ("/sanity/fully_trained_ctx_2_e5", False, 1000),          # Figure 1's trained RNN
             "scan_echo": ("/sanity/reservoir_ctx_2_e5", True, 1000),                  # Figure 1's ESN
             "scan_esn10k": ("/sanity_default_reps/reservoir_ctx_2_10000N_rep0", True, 10000)}   # the largest ESN
SCAN_SPLIT = (16, 4, 20)          # the scan's 40 environments, shuffled (seed 0): fitting, validation, test
SCAN_M = 2                        # streams per cell: 100 cells x 2 = 200 runs per environment (as the probe set), 8,000
SCAN_SEED = 50000                 # stream seeds SCAN_SEED + e (the scan's own are 1000 + e + 10000 r)
CHUNK = 2000                      # runs per LSTM update (memory)


def scan_probes():
    """the probe set on the scan's environments, made once -> obs (n, T, 5) bool, logpost (n, T, 100) Bayes's exact
    joint log posterior (cells r0-major), truth (n, 2) the true values in context order, env (n,), Z (E, 5, 2), eps,
    dec_train / dec_val / dec_test (environment indices)"""
    import fig1c_build_scan as bs
    dst = os.path.join(bs.OUT, "decode_probes.npz")
    if os.path.exists(dst):
        return dict(np.load(dst))
    f = np.load(bs.envs())
    eps = bs.pick(f["ep_joint_likelihood"], 40)[0]
    cells = np.repeat(np.arange(len(bs.CELLS)), SCAN_M)
    obs, lp, truth = [], [], []
    for e, EP in enumerate(eps):
        g = int(f["ep_goal_ind"][EP])
        L = np.asarray(f["ep_joint_likelihood"][EP], np.float64)                  # (5, r0, r1)
        r01 = np.array([(rc, rg) if g == 1 else (rg, rc) for rg, rc in bs.CELLS])[cells]
        o = np.random.default_rng(SCAN_SEED + e).random((len(cells), bs.T, len(L))) < L[:, r01[:, 0], r01[:, 1]].T[:, None]
        of = o.astype(np.float64)                                                  # as fig1.alias_sim draws them
        cum = np.cumsum(np.einsum("nti,ijk->ntjk", of, np.log(L)) + np.einsum("nti,ijk->ntjk", 1 - of, np.log1p(-L)),
                        1).reshape(len(cells), bs.T, -1)
        mx = cum.max(-1, keepdims=True)
        lp.append((cum - mx - np.log(np.exp(cum - mx).sum(-1, keepdims=True))).astype(np.float32))
        obs.append(o)
        truth.append(r01)
    perm = np.random.default_rng(0).permutation(len(eps))
    a, b = SCAN_SPLIT[:2]
    P = dict(obs=np.concatenate(obs), logpost=np.concatenate(lp), truth=np.concatenate(truth),
             env=np.repeat(np.arange(len(eps)), len(cells)), Z=f["ep_active_Z"][eps], eps=eps,
             dec_train=np.sort(perm[:a]), dec_val=np.sort(perm[a:a + b]), dec_test=np.sort(perm[a + b:]))
    np.savez(dst, **P)
    return P


def decode_scan(net, dev_name="cpu"):
    """decode(), on the scan's probe set, for one of SCAN_NETS; also each step's accuracy of the network's own
    marginal estimates (argmax of its cumulative read-out, both latents), to show it works on these environments"""
    import torch
    import gradflow_analysis as ga
    from main.CognitiveGridworld import CognitiveGridworld
    from main.data_tools import fetch
    dev = torch.device(dev_name)
    torch.set_num_threads(int(os.environ.get("DECODE_THREADS", os.cpu_count() or 4)))
    load_env, reservoir, H = SCAN_NETS[net]
    if not os.path.exists(os.path.join(ROOT, "main", "DATA", load_env[1:] + "_net.pth")):
        fetch(load_env[1:] + "_net.pth")
    P = scan_probes()
    m = CognitiveGridworld(**dict(ga.CFG, episodes=1, hid_dim=H, batch_num=100), reservoir=reservoir,
                           load_env=load_env, external_logger=lambda env: {}).model.eval()
    W_ih, W_hh, b = ga.lstm_weights(m)
    n, T = P["obs"].shape[:2]
    obs = torch.as_tensor(P["obs"], dtype=torch.float32)
    Z = torch.as_tensor(P["Z"].reshape(len(P["Z"]), -1), dtype=torch.float32)[torch.as_tensor(P["env"])]
    h = m.STM.detach().float().reshape(1, H).expand(n, H).contiguous()
    c = m.LTM.detach().float().reshape(1, H).expand(n, H).contiguous()
    fit_rows = torch.as_tensor(np.isin(P["env"], P["dec_train"]))
    print(f"{net}: {H} units, {n} probe runs ({len(P['dec_train'])} / {len(P['dec_val'])} / {len(P['dec_test'])} "
          f"environments)", flush=True)
    r2, pen, acc = np.full((T, 2), np.nan), np.full((T, 2), np.nan), np.full(T, np.nan)
    cum = 0
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            for s in range(0, n, CHUNK):
                rows = slice(s, s + CHUNK)
                x = torch.relu(m.classifier_readin(torch.cat((obs[rows, t], Z[rows]), -1)))
                i, f, g, o = (x @ W_ih.T + b + h[rows] @ W_hh.T).chunk(4, -1)
                c[rows] = f.sigmoid() * c[rows] + i.sigmoid() * g.tanh()
                h[rows] = o.sigmoid() * c[rows].tanh()
            cum = cum + m.classifier_readout(h).double()
            acc[t] = (cum.reshape(n, m.ctx_num, -1).argmax(-1).numpy() == P["truth"]).mean()
            for a, (rr, cc) in enumerate(decode_step((h, c), torch.as_tensor(P["logpost"][:, t]), P, fit_rows, dev)):
                r2[t, a], pen[t, a] = rr, cc
            print(f"  step {t + 1:2d}: R^2 from h {r2[t, 0]:.3f}, from c {r2[t, 1]:.3f}; accuracy {acc[t]:.3f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return r2, pen, H, acc


def plot(dst, paths):
    """one row (John, 18 Dec: "combine both rows into 1 and have the 'joint output' be dashed"): fully trained | ESN;
    colour the stream (h_t, c_t), line the output (marginal solid, joint dashed)"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = {}
    for p in paths:
        with np.load(p) as z:
            R[str(z["run"])] = (z["r2"], int(z["units"]))
    panels = (("Fully trained network", "scan_trained", "joint_trained"),
              ("Echo state network", "scan_esn10k", "joint_echo_jl"))
    INK = ("#1f6fb2", "#e07a1f")                                               # h_t, c_t
    fig, axs = plt.subplots(1, 2, figsize=(9.2, 4.1), sharey=True, constrained_layout=True)
    steps = np.arange(1, 31)
    for ax, (title, marg, joint) in zip(axs, panels):
        units = []
        for run, ls, what in ((marg, "-", "marginal"), (joint, "--", "joint")):
            if run not in R:
                continue
            r2, H = R[run]
            for a_, col in enumerate(INK):
                ax.plot(steps, r2[:, a_], color=col, lw=2, ls=ls, dashes=(4, 2.2) if ls == "--" else (None, None))
            units.append((what, H))
        one = len({H for _, H in units}) == 1                                   # the unit counts: low right, or
        text = (f"{units[0][1]:,} units" if one else                            # (two sizes) top right, clear
                "\n".join(f"{w.capitalize()} output: {H:,} units" for w, H in units))   # of the ESN's curves
        ax.text(.97, .05 if one else .95, text, transform=ax.transAxes, ha="right", va="bottom" if one else "top",
                color=".35", fontsize=9.5)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Inference step", fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_xlim(1, 30)
        ax.grid(alpha=.25, lw=.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Decoding $R^2$", fontsize=11)
    handles = [Line2D([], [], color=INK[0], lw=2), Line2D([], [], color=INK[1], lw=2),
               Line2D([], [], color=".3", lw=2), Line2D([], [], color=".3", lw=2, ls="--", dashes=(4, 2.2))]
    fig.legend(handles, ["$h_t$ (short-term stream)", "$c_t$ (long-term stream)", "Marginal output", "Joint output"],
               loc="outside lower center", ncol=4, frameon=False, fontsize=10, handlelength=2.6)
    fig.suptitle("Decoding the Optimal Bayes joint belief from network states (held-out environments)", fontsize=12)
    fig.savefig(dst, dpi=200, bbox_inches="tight", pad_inches=.12)
    print("saved", dst)


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot(sys.argv[2], sys.argv[3:])
        sys.exit()
    run = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"decode_{run}.npz"
    extra = {}
    if run in SCAN_NETS:
        r2, pen, H, acc = decode_scan(run)
        extra["accuracy"] = acc
    else:
        ensure(run)
        r2, pen, H = decode(run)
    np.savez(out, run=run, r2=r2, penalty=pen, units=H, **extra)
    print("RESULT_JSON " + json.dumps({"run": run, "units": H, "r2_h": np.round(r2[:, 0], 4).tolist(),
                                       "r2_c": np.round(r2[:, 1], 4).tolist()}), flush=True)

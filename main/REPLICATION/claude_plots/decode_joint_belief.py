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
R_CELLS = 10                                      # values of each latent variable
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


def ridge(X, targets, P, env, dev, cs):
    """[(test R^2, its c, test KL, its c) for each target] of the ridge regressions of targets (Y (n, k), LP (n, k),
    groups) on X: td_analysis.ridge_r2's model (features standardized on the fitting runs, free intercept, penalty
    c tr(X'X) / D), one fit for all targets; c chosen by grouped cross-validation over the fitting + validation
    environments (FOLDS folds of whole environments; for the selection the features are scaled once on all of them,
    and centred in each fold), for each target once for R^2 and once for KL, then refit on all of them and tested on
    the test environments. KL (John, 18 Dec: "instead of the r^2 can you please show the kl divergence between the
    true and decoded beliefs"): KL(Bayes's belief || the decoded one) in nats, for each group of columns (a belief)
    the decoded belief the softmax of the predicted log posterior over the group, LP Bayes's normalised log
    posteriors; the mean over a target's groups, then over runs. Solved in the primal (units <= runs) or the dual
    (more units: kernels, computed once)"""
    import torch
    trv = np.concatenate([P["dec_train"], P["dec_val"]])
    fv, test = np.isin(env, trv), np.isin(env, P["dec_test"])
    Xd, D = X.double(), X.shape[1]
    tf, tt = torch.as_tensor(fv, device=dev), torch.as_tensor(test, device=dev)
    Yall = torch.cat([t[0].double() for t in targets], 1)
    cols, s0 = [], 0
    for t in targets:
        cols.append(slice(s0, s0 + t[0].shape[1]))
        s0 += t[0].shape[1]
    LPf = [t[1].double()[tf] for t in targets]
    Xf, Yf, env_f = Xd[tf], Yall[tf], env[fv]
    mx, sx = Xf.mean(0), Xf.std(0).clamp_min(1e-6)
    Xs = (Xf - mx) / sx
    Xt = (Xd[tt] - mx) / sx
    dual = D > len(Xs) * (FOLDS - 1) / FOLDS
    K = Xs @ Xs.T if dual else None                                              # centred on all of fv

    def kl_sum(Yhat, lp, groups):
        tot = 0.
        for g in groups:
            y, l = Yhat[:, g], lp[:, g]
            tot += (l.exp() * (l - (y - torch.logsumexp(y, -1, keepdim=True)))).sum().item()
        return tot / len(groups)

    nt = len(targets)
    sse, kls, sst = np.zeros((nt, len(cs))), np.zeros((nt, len(cs))), np.zeros(nt)
    for grp in np.array_split(np.random.default_rng(0).permutation(trv), FOLDS):
        o_np = np.isin(env_f, grp)
        o = torch.as_tensor(o_np, device=dev)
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
            Yh = (A / (ev + c * lam)) @ Bm + my
            for j, t in enumerate(targets):
                sse[j, k] += ((Yo[:, cols[j]] - Yh[:, cols[j]]) ** 2).sum().item()
                kls[j, k] += kl_sum(Yh[:, cols[j]], LPf[j][o], t[2])
        for j in range(nt):
            sst[j] += ((Yo[:, cols[j]] - Yo[:, cols[j]].mean(0)) ** 2).sum().item()
    my = Yf.mean(0)
    if dual:
        ev, U = torch.linalg.eigh(K)
        A, Bm = (Xt @ Xs.T) @ U, U.T @ (Yf - my)
    else:
        ev, V = torch.linalg.eigh(Xs.T @ Xs)
        A, Bm = Xt @ V, V.T @ (Xs.T @ (Yf - my))
    ev = ev.clamp_min(0)
    Yt_all, n_t = Yall[tt], int(tt.sum())

    def pred(c):
        return (A / (ev + c * ev.sum() / D)) @ Bm + my
    out = []
    for j, t in enumerate(targets):
        c_r2, c_kl = cs[int(np.argmax(1 - sse[j] / sst[j]))], cs[int(np.argmin(kls[j]))]
        Yt = Yt_all[:, cols[j]]
        r2 = 1 - ((Yt - pred(c_r2)[:, cols[j]]) ** 2).sum().item() / ((Yt - Yt.mean(0)) ** 2).sum().item()
        out.append((r2, c_r2, kl_sum(pred(c_kl)[:, cols[j]], t[1].double()[tt], t[2]) / n_t, c_kl))
    return out


FEATURES = ("h", "c", "both")                     # h_t, c_t, and both streams together (John, 18 Dec: "is using
                                                  # both streams together better than the best individual one")
TARGETS = ("joint", "marginal")                   # Bayes's joint belief (100 cells), and its two marginals (10
                                                  # values each; John: "also decode the optimal bayes' marginals")


def decode_step(states, lp, P, fit_rows, dev):
    """[[(R^2, c, KL, c) for TARGETS] for FEATURES] at one step: Bayes's joint log posterior lp (n, 100, cells
    r0-major) and its marginals, each floored 30 nats below its maximum and centred (td_analysis's target), decoded
    from h_t, c_t and both (states (h_t, c_t))"""
    import torch
    import td_analysis as td
    lp = lp.double()
    n = len(lp)
    LPj = lp - torch.logsumexp(lp, -1, keepdim=True)
    L3 = LPj.reshape(n, R_CELLS, R_CELLS)
    LPm = torch.cat([torch.logsumexp(L3, 2), torch.logsumexp(L3, 1)], 1)       # the marginals of r0, of r1

    def target(L, groups):
        Y = L.clone()
        for g in groups:
            x = torch.maximum(L[:, g], L[:, g].max(-1, keepdim=True).values - td.FLOOR)
            Y[:, g] = x - x.mean(-1, keepdim=True)
        return Y, L, groups
    gj, gm = [slice(0, R_CELLS ** 2)], [slice(0, R_CELLS), slice(R_CELLS, 2 * R_CELLS)]
    targets = [target(LPj, gj), target(LPm, gm)]
    feats = []
    for X in states:
        sd = X[fit_rows].std(0)
        feats.append(X[:, sd > SD_DROP * sd.max()])
    feats.append(torch.cat(feats, 1))
    return [ridge(F, targets, P, P["env"], dev, RIDGE_C) for F in feats]


def _fill(res, t, arrays):
    """one step's decode_step results into arrays (r2, pen, kl, pen_kl), each (T, FEATURES, TARGETS)"""
    for f, per_t in enumerate(res):
        for j, vals in enumerate(per_t):
            for arr, v in zip(arrays, vals):
                arr[t, f, j] = v


def _line(t, r2, kl):
    return (f"  step {t + 1:2d}: KL joint h/c/both {kl[t, 0, 0]:.3f} {kl[t, 1, 0]:.3f} {kl[t, 2, 0]:.3f}, marginal "
            f"{kl[t, 0, 1]:.3f} {kl[t, 1, 1]:.3f} {kl[t, 2, 1]:.3f}; R^2 joint {r2[t, 0, 0]:.3f} {r2[t, 1, 0]:.3f} "
            f"{r2[t, 2, 0]:.3f}")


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
    r2, pen, kl, pen_kl = (np.full((T, len(FEATURES), len(TARGETS)), np.nan) for _ in range(4))
    h, c = td._start(m, n)
    t0 = time.time()
    with torch.no_grad():
        for t in range(T):
            x = td._readin(m, obs[:, t], zin)
            h, c, _ = td._cell(x @ W_ih.T + b + h @ W_hh.T, c)
            lp = torch.as_tensor(P["logpost"][:, t], dtype=torch.float32, device=dev)
            _fill(decode_step((h, c), lp, P, fit_rows, dev), t, (r2, pen, kl, pen_kl))
            print(_line(t, r2, kl) + f"  ({time.time() - t0:.0f} s)", flush=True)
    return r2, pen, H, kl, pen_kl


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
    r2, pen, kl, pen_kl = (np.full((T, len(FEATURES), len(TARGETS)), np.nan) for _ in range(4))
    acc = np.full(T, np.nan)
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
            _fill(decode_step((h, c), torch.as_tensor(P["logpost"][:, t]), P, fit_rows, dev), t, (r2, pen, kl, pen_kl))
            print(_line(t, r2, kl) + f"; accuracy {acc[t]:.3f}  ({time.time() - t0:.0f} s)", flush=True)
    return r2, pen, H, acc, kl, pen_kl


def plot(dst, paths, metric="kl"):
    """rows: what is decoded (Bayes's joint belief; its marginals); columns: fully trained | ESN (all 1,000 units: John,
    18 Dec, "if it is much faster to use the 1K esn everywhere let's just do that"); colour the state decoded from
    (h_t, c_t, both), line the network's output (marginal solid, joint dashed: John, "combine both rows into 1 and have
    the 'joint output' be dashed"), each panel's line styles named with their networks' unit counts (John: "show the
    line style and neuron count together"); metric "kl" (KL from Bayes's belief to the decoded one, nats, log scale)
    or "r2"
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    R = {}
    for p in paths:
        with np.load(p) as z:
            R[str(z["run"])] = (z[metric], int(z["units"]))
    cols = (("Fully trained network", "scan_trained", "joint_trained"),
            ("Echo state network", "scan_echo", "joint_echo_jl"))
    rows = (("Joint belief", 0), ("Marginal beliefs", 1))
    INK = ("#1f6fb2", "#e07a1f", "#7a52b3")                                    # h_t, c_t, both
    DASH = (4, 2.2)
    kl = metric == "kl"
    fig, axs = plt.subplots(2, 2, figsize=(9.4, 7.0), sharex=True, sharey="row", constrained_layout=True)
    steps = np.arange(1, 31)
    for r_, (row_name, j) in enumerate(rows):
        for c_, (title, marg, joint) in enumerate(cols):
            ax = axs[r_, c_]
            handles, labels = [], []
            for run, ls, what in ((marg, "-", "Marginal output"), (joint, "--", "Joint output")):
                if run not in R:
                    continue
                v, H = R[run]
                for f, col in enumerate(INK):
                    ax.plot(steps, v[:, f, j], color=col, lw=1.8, ls=ls, dashes=DASH if ls == "--" else (None, None))
                handles.append(Line2D([], [], color=".3", lw=2, ls=ls, dashes=DASH if ls == "--" else (None, None)))
                labels.append(f"{what}, {H:,} units")
            if r_ == 0:                                                          # clear of the curves: the
                ax.legend(handles, labels, frameon=False, fontsize=9.5, handlelength=2.6,   # ESN's rise high
                          loc=("upper left" if c_ == 0 else "lower right") if kl else "lower left")
                ax.set_title(title, fontsize=13, fontweight="bold")
            if c_ == 0:
                ax.set_ylabel(f"{row_name}\n\n" + ("KL(true $\\|$ decoded), nats" if kl else "Decoding $R^2$"),
                              fontsize=11)
            if r_ == 1:
                ax.set_xlabel("Inference step", fontsize=11)
            ax.set_xlim(1, 30)
            if kl:
                from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(FixedLocator([.05, .1, .2, .5, 1, 2, 5]))
                ax.yaxis.set_minor_locator(NullLocator())
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
            else:
                ax.set_ylim(0, 1)
            ax.grid(alpha=.25, lw=.6, which="major")
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
    fig.suptitle(("How far the belief decoded from network states is from Optimal Bayes's" if kl else
                  "Decoding Optimal Bayes's beliefs from network states") + " (held-out environments)", fontsize=12)
    fig.legend([Line2D([], [], color=c, lw=2) for c in INK],
               ["$h_t$ (short-term stream)", "$c_t$ (long-term stream)", "$h_t$ and $c_t$ together"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=10, handlelength=2.6)
    fig.savefig(dst, dpi=200, bbox_inches="tight", pad_inches=.12)
    print("saved", dst)


if __name__ == "__main__":
    if sys.argv[1] in ("plot", "plot-r2"):                                      # plot: KL; plot-r2: R^2
        plot(sys.argv[2], sys.argv[3:], "kl" if sys.argv[1] == "plot" else "r2")
        sys.exit()
    run = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"decode_{run}.npz"
    extra = {}
    if run in SCAN_NETS:
        r2, pen, H, acc, kl, pen_kl = decode_scan(run)
        extra["accuracy"] = acc
    else:
        ensure(run)
        r2, pen, H, kl, pen_kl = decode(run)
    np.savez(out, run=run, r2=r2, penalty=pen, units=H, kl=kl, penalty_kl=pen_kl, features=FEATURES, targets=TARGETS,
             **extra)
    print("RESULT_JSON " + json.dumps({"run": run, "units": H, "kl": np.round(kl, 4).tolist()}), flush=True)

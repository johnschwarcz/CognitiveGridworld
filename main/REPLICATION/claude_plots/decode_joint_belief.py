"""How well a network's state decodes the Optimal (Joint) Bayes joint belief, through inference (18 Dec 2026; John: "how
well (or poorly) the network dynamics (short and long term streams) can decode the optimal Bayes joint beliefs? ... a
2x2 figure and R^2 through inference, each panel having 2 curves (for decoding from h_t or c_t) with the top row being
decoding from the marginal output network, bottom row being decoding from the joint output (joint supervision)
network, left column being the largest fully trained, and right column being the largest ESN").

The networks are the training-dynamics family's, one seed and so one world (K, Q), as archived (the family's 10,000-
unit ESNs and its jointly supervised trained network, joint_trained_jl, were never uploaded): all 1,000 units,
    trained                 trained, marginal output (goal loss)
    echo                    echo state network (LSTM frozen at initialisation), marginal output
    joint_trained           trained, joint output (100 cells), goal loss
    joint_echo_jl           echo state network, joint output, joint supervision (KL from Bayes's joint, every step)
    joint_echo              echo state network, joint output, goal loss (the like-for-like partner of joint_trained)
Each is replayed in fp32 on the archived probe set (training_dynamics/analysis/probes.npz: 50 environments of that
world x 100 cells x 2 streams, with Bayes's exact joint log posterior at every step). At every step t, the ridge
regression of Bayes's joint log posterior (100 cells, floored 30 nats below its maximum, centred: td_analysis's target)
on h_t (the short-term stream, the LSTM's output) and, separately, on c_t (the long-term stream, its cell state) is
scored by R^2 on held-out environments, with td_analysis.ridge_r2's protocol: features standardized on the fitting runs,
penalty c tr(X'X) / D with c chosen on the 5 validation environments, refit on training + validation (20 + 5
environments), tested on the other 25. One addition: units whose spread over the fitting runs is below 1% of the
largest are dropped first (SD_DROP). Standardizing a unit that is all but silent in the 20 fitting environments and
active in some test ones blows its test activity up: one such unit (SD 0.0008 on fitting, 0.17 on test) took
joint_trained's step-1 R^2 from h_t to -1.29 (0.89 without it); at every other step and network the cut moves R^2 by
0.004 at most. With more units than fitting runs (the 10,000-unit networks) the same regression is solved in its dual
form.

    python main/REPLICATION/claude_plots/decode_joint_belief.py RUN [out.npz]      (fetches what it needs)
    python main/REPLICATION/claude_plots/decode_joint_belief.py plot out.png trained.npz echo.npz joint.npz jecho.npz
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


def ridge(X, Y, P, env, dev, cs, standardize=True):
    """td_analysis.ridge_r2 for one target, solved in the primal (units <= fitting runs) or the dual (more units);
    standardize=False: features only centred"""
    import torch
    fit, val, test = (np.isin(env, P[k]) for k in ("dec_train", "dec_val", "dec_test"))
    Xd, Yd = X.double(), Y.double()
    dual = X.shape[1] > fit.sum()

    def rows_(r):
        return torch.as_tensor(r, device=dev)

    def solve(rows):
        Xr = Xd[rows_(rows)]
        mx = Xr.mean(0)
        sx = Xr.std(0).clamp_min(1e-6) if standardize else torch.ones_like(mx)
        Xs = (Xr - mx) / sx
        ev, V = torch.linalg.eigh(Xs @ Xs.T if dual else Xs.T @ Xs)
        return mx, sx, ev.clamp_min(0), V, Xs

    def predict(sol, rows, rows_out, c):
        mx, sx, ev, V, Xs = sol
        Yr = Yd[rows_(rows)]
        my = Yr.mean(0)
        lam = c * ev.sum() / X.shape[1]                                          # c tr(X'X) / D
        Xo = (Xd[rows_(rows_out)] - mx) / sx
        if dual:
            return (Xo @ Xs.T) @ (V @ ((V.T @ (Yr - my)) / (ev + lam)[:, None])) + my
        return Xo @ (V @ ((V.T @ (Xs.T @ (Yr - my))) / (ev + lam)[:, None])) + my

    def r2(Yhat, Yo):
        return 1 - ((Yo - Yhat) ** 2).sum().item() / ((Yo - Yo.mean(0)) ** 2).sum().item()

    sol = solve(fit)
    yv = Yd[rows_(val)]
    best = max(cs, key=lambda c: r2(predict(sol, fit, val, c), yv))
    return r2(predict(solve(fit | val), fit | val, test, best), Yd[rows_(test)]), best


def decode(run, dev_name="cpu"):
    import torch
    import gradflow_analysis as ga
    import td_analysis as td
    dev = torch.device(dev_name)
    torch.set_num_threads(os.cpu_count() or 4)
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
            clr = torch.maximum(lp, lp.max(-1, keepdim=True).values - td.FLOOR)
            Y = clr - clr.mean(-1, keepdim=True)
            for a, X in enumerate((h, c)):
                sd = X[fit_rows].std(0)
                X = X[:, sd > SD_DROP * sd.max()]
                r2[t, a], pen[t, a] = ridge(X, Y, P, P["env"], dev, td.RIDGE_C)
            print(f"  step {t + 1:2d}: R^2 from h {r2[t, 0]:.3f}, from c {r2[t, 1]:.3f}  ({time.time() - t0:.0f} s)",
                  flush=True)
    return r2, pen, H


def plot(dst, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = {}
    for p in paths:
        with np.load(p) as z:
            R[str(z["run"])] = (z["r2"], int(z["units"]))
    panels = (("trained", "Fully trained network", "Marginal output", None),
              ("echo", "Echo state network", None, None),
              ("joint_trained", None, "Joint output", "goal loss"),
              ("joint_echo_jl", None, None, "joint supervision"))
    INK = {"h": "#1f6fb2", "c": "#e07a1f"}                                     # short-term, long-term stream
    fig, axs = plt.subplots(2, 2, figsize=(9.2, 6.8), sharex=True, sharey=True, constrained_layout=True)
    steps = np.arange(1, 31)
    for ax, (run, col_title, row_title, note) in zip(axs.ravel(), panels):
        if run not in R:
            ax.text(.5, .5, "not run", ha="center", va="center", transform=ax.transAxes, color=".5")
        else:
            r2, H = R[run]
            ax.plot(steps, r2[:, 0], color=INK["h"], lw=2, label="$h_t$ (short-term stream)")
            ax.plot(steps, r2[:, 1], color=INK["c"], lw=2, label="$c_t$ (long-term stream)")
            if run == "joint_echo_jl" and "joint_echo" in R:                   # its goal-loss partner, faint
                r2b = R["joint_echo"][0]
                ax.plot(steps, r2b[:, 0], color=INK["h"], lw=1.2, ls="--", alpha=.6)
                ax.plot(steps, r2b[:, 1], color=INK["c"], lw=1.2, ls="--", alpha=.6)
                note += " (dashed: goal loss)"
            ax.text(.97, .05, f"{H:,} units" + (f", {note}" if note else ""), transform=ax.transAxes, ha="right",
                    va="bottom", color=".35", fontsize=9.5)
        if col_title:
            ax.set_title(col_title, fontsize=13, fontweight="bold")
        if row_title:
            ax.set_ylabel(f"{row_title}\n\nDecoding $R^2$", fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_xlim(1, 30)
        ax.grid(alpha=.25, lw=.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axs[1]:
        ax.set_xlabel("Inference step", fontsize=11)
    axs[0, 0].legend(frameon=False, fontsize=10, loc="lower right", bbox_to_anchor=(1, .1))
    fig.suptitle("Decoding the Optimal Bayes joint belief from network states (held-out environments)", fontsize=12)
    fig.savefig(dst, dpi=200)
    print("saved", dst)


if __name__ == "__main__":
    if sys.argv[1] == "plot":
        plot(sys.argv[2], sys.argv[3:])
        sys.exit()
    run = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else f"decode_{run}.npz"
    ensure(run)
    r2, pen, H = decode(run)
    np.savez(out, run=run, r2=r2, penalty=pen, units=H)
    print("RESULT_JSON " + json.dumps({"run": run, "units": H, "r2_h": np.round(r2[:, 0], 4).tolist(),
                                       "r2_c": np.round(r2[:, 1], 4).tolist()}), flush=True)

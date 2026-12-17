"""Rebuild the alias scan behind the corner-unfolding movie: the four agents' beliefs at every step for every cell of E
environments (17 Dec 2026; John: "go ahead with the rebuild and redraw. We can also start with 20 environments").

The original scan, main/DATA/experimental/fig1c_compression/ (built 2026-10-21 by a build_scan.py that lived in the
gitignored DATA folder), is lost. Its README is archived on the HF dataset as fig1c_compression/README.txt. This
script rebuilds the scan in the same format, on new environments.

What differs from the original. Its 40 environments were episodes of the trained network's gradflow harvest
(main/DATA/cache/gradflow_trained.npz, 8.6 GB, not archived), chosen as the first 40 of a selection scan that is not in
the repository (fig1/esn_scan.npz). Here they are drawn afresh the same way:
- run one test batch of the simulator in the harvest's configuration (gradflow_analysis.CFG, the trained network's
  environment), seeded with SEED;
- keep the first E episodes whose likelihood tables are distinct (rounded to 6 decimals) and not symmetric in the
  two latents (see pick).
Everything after that follows the README. fig1.alias_sim(EP, the 100 goal-ordered cells, M = 50 streams per cell,
seed 1000 + e) computes Optimal (Joint) and Naive Bayes exactly, and replays the trained LSTM (Trained) and the ESN
(Echo) on the same streams. The perturbed-table control (Pert) is not rebuilt. To save time, each network is loaded
once and reused for every environment; a replay keeps no state between batches.

Outputs go to main/DATA/experimental/fig1c_compression/ (gitignored):
  envs_trained.npz   the batch's episode inputs and tables (alias_sim reads it in place of the harvest)
  scan_<Agent>.npz   beliefs (E, 5000, 30, 20) float16, goal-ordered [goal latent's marginal | other latent's];
                     answer (E, 5000, 30, 2) int8, the argmax of each marginal at full precision
  scan_meta.npz      eps, goal, table_id, seed, M, cells, cell_of, L (raw order), obs, rev

    python main/REPLICATION/claude_plots/fig1c_build_scan.py [E, default 40]      (CPU or GPU)
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), HERE]
import torch                                                                     # noqa: E402
import gradflow_analysis as ga                                                   # noqa: E402
import fig1                                                                      # noqa: E402

OUT = os.path.join(ROOT, "main", "DATA", "experimental", "fig1c_compression")
ENVS = os.path.join(OUT, "envs_{}.npz")           # read by alias_sim through ga.CACHE
SEED, M, R, T = 0, 50, 10, 30
AGENTS = ("Joint", "Naive", "Trained", "Echo")
KEEP = ("obs_flat", "active_Z", "goal_ind", "joint_goal_belief")
CELLS = [(g, c) for g in range(R) for c in range(R)]   # goal-ordered (r_g, r_c); cell k = 10 r_g + r_c


def envs():
    """one seeded test batch of the simulator, as the harvest ran it: each episode's network inputs and its table"""
    path = ENVS.format("trained")
    if os.path.exists(path):
        return path
    from main.CognitiveGridworld import CognitiveGridworld

    def log(env):
        if not env.test_set:
            return {}
        m, L = env.model, env.joint_likelihood
        out = {f"ep_{k}": getattr(m, k).detach().cpu().numpy() for k in KEEP}
        out["ep_joint_likelihood"] = np.asarray(L.cpu() if torch.is_tensor(L) else L, np.float64)
        return out

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    load_env, reservoir = ga.AGENTS["trained"]
    agent = CognitiveGridworld(**dict(ga.CFG, episodes=1), reservoir=reservoir, load_env=load_env,
                               external_logger=log)
    D = {k: v.reshape((-1,) + v.shape[2:]) for k, v in agent.custom_log.items()}
    os.makedirs(OUT, exist_ok=True)
    np.savez(path, **D)
    print(f"environments: {path}, " + ", ".join(f"{k} {v.shape}" for k, v in D.items()), flush=True)
    return path


def pick(L, E):
    """the first E episodes with distinct tables that are not symmetric in the two latents -> episode indices, table
    ids. A symmetric table (L[i, a, b] = L[i, b, a]) makes the latents indistinguishable to every observer: Optimal
    Bayes then puts all 100 cell means on the diagonal. The simulator draws one about 2% of the time (19 of this
    batch's 1000), and the original movie dropped one of its 40 environments (plot_fig1c_measures_movie.ENVS
    excludes environment 2), probably for this reason."""
    seen, eps = {}, []
    for n in range(len(L)):
        if np.abs(L[n] - L[n].transpose(0, 2, 1)).max() < 1e-9:
            continue
        key = np.round(L[n], 6).tobytes()
        if key not in seen:
            seen[key] = len(seen)
            eps.append(n)
            if len(eps) == E:
                break
    assert len(eps) == E, f"only {len(eps)} distinct tables"
    return np.array(eps), np.arange(E)


def recreate_obs(L, g, seed):
    """alias_sim's observations, exactly: (5000, T, 5) bool"""
    cell_of = np.repeat(np.arange(len(CELLS)), M)
    r01 = [(rc, rg) if g == 1 else (rg, rc) for rg, rc in CELLS]
    return np.random.default_rng(seed).random((len(cell_of), T, len(L))) < np.stack(
        [L[:, a, b] for a, b in r01])[cell_of][:, None]


def reuse_networks():
    """load each network once: fig1._beliefs builds a CognitiveGridworld per call, and a replay keeps no state"""
    import main.CognitiveGridworld                                               # noqa: F401
    cg = sys.modules["main.CognitiveGridworld"]                                  # the module (main exports the class)
    real, made = cg.CognitiveGridworld, {}

    def cached(**kw):
        key = (kw.get("reservoir"), kw.get("load_env"))
        if key not in made:
            made[key] = real(**kw)
        return made[key]
    cg.CognitiveGridworld = cached


def build(E=40):
    path = envs()
    ga.CACHE = ENVS                                                             # alias_sim's harvest: these episodes
    f = np.load(path)
    eps, table_id = pick(f["ep_joint_likelihood"], E)
    reuse_networks()
    n = len(CELLS) * M
    B = {a: np.zeros((E, n, T, 2 * R), np.float16) for a in AGENTS}
    A = {a: np.zeros((E, n, T, 2), np.int8) for a in AGENTS}
    obs, rev = np.zeros((E, n, T, 5), bool), np.zeros((E, n, T), np.float32)
    goal = f["ep_goal_ind"][eps].astype(np.int64)
    L = f["ep_joint_likelihood"][eps]
    t0 = time.time()
    for e, EP in enumerate(eps):
        out, cell_of, rev[e] = fig1.alias_sim(int(EP), CELLS, M, 1000 + e)
        for a in AGENTS:
            b = out[a]
            B[a][e] = b.astype(np.float16)
            A[a][e] = np.stack([b[..., :R].argmax(-1), b[..., R:].argmax(-1)], -1)
        obs[e] = recreate_obs(L[e], int(goal[e]), 1000 + e)
        print(f"environment {e + 1} of {E} (episode {EP}): {time.time() - t0:.0f} s", flush=True)
    for a in AGENTS:
        np.savez(os.path.join(OUT, f"scan_{a}.npz"), beliefs=B[a], answer=A[a])
    np.savez(os.path.join(OUT, "scan_meta.npz"), eps=eps, goal=goal, table_id=table_id,
             seed=1000 + np.arange(E), M=np.array(M), cells=np.array(CELLS), cell_of=cell_of, L=L, obs=obs, rev=rev,
             source=np.array(f"fig1c_build_scan.py, SEED {SEED}: one simulator test batch, first {E} distinct tables"))
    print(f"saved the scan to {OUT}", flush=True)
    check(E)


def check(E):
    """the stored Optimal beliefs of the first and last environment follow from the stored observations and tables"""
    meta = np.load(os.path.join(OUT, "scan_meta.npz"))
    J = np.load(os.path.join(OUT, "scan_Joint.npz"))["beliefs"]
    for e in (0, E - 1):
        L, g, o = meta["L"][e], int(meta["goal"][e]), meta["obs"][e].astype(np.float64)
        cum = np.cumsum(np.einsum("nti,ijk->ntjk", o, np.log(L)) + np.einsum("nti,ijk->ntjk", 1 - o, np.log1p(-L)), 1)
        post = np.exp(cum - cum.max((-1, -2), keepdims=True))
        post /= post.sum((-1, -2), keepdims=True)
        m = np.stack([post.sum(-1), post.sum(-2)], 2)
        want = np.concatenate([m[:, :, g], m[:, :, 1 - g]], -1)
        err = np.abs(want - J[e].astype(np.float64)).max()
        assert err < 2e-3, f"environment {e}: Optimal beliefs differ by {err}"
    print("check: the Optimal beliefs follow from the stored observations", flush=True)


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 40)

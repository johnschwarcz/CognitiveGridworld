"""Landscape sums for the 3D post at small regret shares, so more runs can be collected on many machines and added up
(18 Dec 2026; John: "Could we collect a bunch more data to get 1% looking better ... Remember you can spin up new
machines to collect data in parallel").

fig1c_movie_3d draws, at each of its N_INF clock times tau and for each agent, two landscapes: the runs of each
location whose factorization regret (the mean over the last 3 steps, linear between steps) is among the top Q of that
location's runs (high) or the bottom Q (low); a landscape is the blurred count of where their estimates land (H) and
the blurred sum of their score t there, divided by it. Both blurs are linear, so the unblurred sums over any set of
runs add up: each machine sums its own runs, and the sums are added before blurring. What the machines must share is
each location's cut-offs: THRESH holds, for each Q in QS, clock time and location, the regret at the top and the bottom
Q of the runs already pooled (fig1c_movie_post_scan.pool_runs: the scan and fig1c_more_runs.py's rounds 1 - 8), and the
share of the runs tied at a cut-off that the pooled ranking takes (early steps have few distinct histories, so ties
are many): a run joins a class if its regret is beyond the cut-off, or at it with that probability.

    python fig1c_fields.py thresholds                              -> THRESH, from the pooled runs (committed: small)
    python fig1c_fields.py pooled OUT.npz                          -> the pooled runs' sums
    python fig1c_fields.py collect k/n MINUTES OUT.npz [threads]   -> new runs' sums: rounds FIRST_ROUND + k, + k + n,
                                                                      ... (seed 1000 + e + 10000 r, as fig1c_more_runs;
                                                                      the scan's environments made again if missing)
                                                                      until MINUTES have passed; saved every
                                                                      SAVE_EVERY chunks and at the end; a restart
                                                                      resumes from OUT
    python fig1c_fields.py sum OUT.npz IN.npz ...                  -> their sum
A sums file: H (q, k, agent, class, G, G) float32, the counts; Tacc and Tcls the same, summed over the runs of t
(accuracy: 1 for an estimate outside the true cell, else 0; closeness: fig1c_movie_3d.tlog of its distance), for
QS, the clock times fig1c_movie_3d's frames use, fig1c_movie_post_scan.AGENTS, classes (high, low), on
fig1c_movie_3d.EDGES; n_runs; chunks (round, environment) done. fig1c_movie_3d draws from it with FIELDS=<file>.
"""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("CGW_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(HERE))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "main", "REPLICATION"), HERE]
import fig1c_movie_3d as m3                                                      # noqa: E402
import fig1c_movie_post_scan as ps                                               # noqa: E402

QS = (.01, .05)                                   # the regret shares summed (John: 1%)
FIRST_ROUND = 9                                   # fig1c_more_runs.py wrote rounds 1 - 8
SAVE_EVERY = 10                                   # chunks between saves
THRESH = os.path.join(HERE, "fig1c_fields_thresholds.npz")
R, T, G = ps.R, ps.T, m3.G
KEYS = ("H", "Tacc", "Tcls")


def taus():
    return np.linspace(0, T - 1, m3.N_INF)


def fr3(F):
    """each run's regret over the last 3 steps (fig1c_movie_3d.frames_), (n, T) float32"""
    c = np.cumsum(F, 1, dtype=np.float64)
    w = c.copy()
    w[:, 3:] -= c[:, :-3]
    return (w / np.minimum(np.arange(1, T + 1), 3)).astype(np.float32)


def thresholds():
    """the cut-offs from the pooled runs -> THRESH"""
    ps.N_ENVS = 40
    _, F, loc, _ = ps.pool_runs()
    fr = fr3(F)
    del F
    n = np.bincount(loc, minlength=R * R)
    out = {k: np.zeros((len(QS), m3.N_INF, R * R)) for k in ("hi", "p_hi", "lo", "p_lo")}
    for k, tau in enumerate(taus()):
        v = ps.lin(fr, tau)
        order = np.lexsort((v, loc))                                             # pct_grouped's order
        vs = v[order]
        starts = np.concatenate([[0], np.cumsum(n)[:-1]])
        for l in range(R * R):
            seg = vs[starts[l]:starts[l] + n[l]]
            for qi, q in enumerate(QS):                                         # pct_grouped: u = (rank + .5) / n
                r_hi = int(np.ceil((1 - q) * n[l] - .5))                        # high: u >= 1 - q
                a, b = np.searchsorted(seg, seg[r_hi], "left"), np.searchsorted(seg, seg[r_hi], "right")
                out["hi"][qi, k, l], out["p_hi"][qi, k, l] = seg[r_hi], (b - r_hi) / (b - a)
                r_lo = int(np.floor(q * n[l] - .5))                             # low: u <= q
                a, b = np.searchsorted(seg, seg[r_lo], "left"), np.searchsorted(seg, seg[r_lo], "right")
                out["lo"][qi, k, l], out["p_lo"][qi, k, l] = seg[r_lo], (r_lo + 1 - a) / (b - a)
        print(f"clock time {k + 1} of {m3.N_INF}", flush=True)
    np.savez(THRESH, q=np.array(QS), taus=taus(), hi=out["hi"].astype(np.float32), lo=out["lo"].astype(np.float32),
             p_hi=out["p_hi"], p_lo=out["p_lo"], n_pooled=n)
    print("->", THRESH)


def new_sums():
    shape = (len(QS), m3.N_INF, len(ps.AGENTS), 2, G, G)
    return dict({k: np.zeros(shape, np.float32) for k in KEYS}, n_runs=0, chunks=np.zeros((0, 2), int))


def _bins(x):
    """np.histogram2d's bin of each estimate on EDGES, flat (i G + j), -1 outside"""
    e = m3.EDGES
    ij = [np.searchsorted(e, x[:, d], "right") - 1 for d in (0, 1)]
    for d in (0, 1):
        ij[d][x[:, d] == e[-1]] = G - 1
    ok = (ij[0] >= 0) & (ij[0] < G) & (ij[1] >= 0) & (ij[1] < G)
    return np.where(ok, ij[0] * G + ij[1], -1)


def add(S, X, F, loc, TH, rng):
    """runs (X {agent: (n, T, 2) float16}, per-step regret F (n, T), location loc (n,)) into the sums S"""
    fr = fr3(F)
    tr = np.stack([loc // R, loc % R], -1).astype(np.float32)
    for k, tau in enumerate(TH["taus"]):
        v = ps.lin(fr, tau)
        u = rng.random(len(v))
        cls = []
        for qi in range(len(QS)):
            hi, lo = TH["hi"][qi, k][loc], TH["lo"][qi, k][loc]
            cls.append(((v > hi) | ((v == hi) & (u < TH["p_hi"][qi, k][loc])),
                        (v < lo) | ((v == lo) & (u < TH["p_lo"][qi, k][loc]))))
        for ai, a in enumerate(ps.AGENTS):
            xa = ps.blend(X[a], tau, 1)
            t = {"Tacc": 1. - (np.abs(xa - tr) < .5).all(1), "Tcls": m3.tlog(np.linalg.norm(xa - tr, axis=1))}
            b = _bins(xa)
            for qi, pair in enumerate(cls):
                for ci, m in enumerate(pair):
                    m = m & (b >= 0)
                    S["H"][qi, k, ai, ci] += np.bincount(b[m], minlength=G * G).reshape(G, G)
                    for key in ("Tacc", "Tcls"):
                        S[key][qi, k, ai, ci] += np.bincount(b[m], t[key][m], G * G).reshape(G, G)
    S["n_runs"] += len(loc)


def save(S, path, half=False):
    """half: the sums as float16 (a machine's counts per cell stay well under 2048, so exact; its score sums to 3
    digits), half the bytes to send"""
    tmp = path[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, q=np.array(QS), taus=taus(),
                        **{k: (v.astype(np.float16) if half and k in KEYS else v) for k, v in S.items()})
    os.replace(tmp, path)


def load(path):
    with np.load(path) as z:
        S = {k: z[k].astype(np.float32) for k in KEYS}
        S["n_runs"], S["chunks"] = int(z["n_runs"]), z["chunks"]
    return S


def pooled(out):
    """the sums of the runs already pooled"""
    ps.N_ENVS = 40
    X, F, loc, _ = ps.pool_runs()
    TH, S, rng = dict(np.load(THRESH)), new_sums(), np.random.default_rng(0)
    step = 100000
    for s in range(0, len(loc), step):
        sl = slice(s, s + step)
        add(S, {a: X[a][sl] for a in ps.AGENTS}, F[sl], loc[sl], TH, rng)
        print(f"{min(s + step, len(loc))} of {len(loc)} runs", flush=True)
    save(S, out)
    print("->", out)


def collect(shard, minutes, out, threads=4):
    """new runs for this shard (k/n) until minutes have passed, summed into out"""
    import torch
    import fig1
    import gradflow_analysis as ga
    import fig1c_build_scan as bs
    import plot_fig1c_all as fa
    torch.set_num_threads(int(threads))
    k, n = (int(v) for v in shard.split("/"))
    f = np.load(bs.envs())                                                      # the scan's (made again if missing)
    eps = bs.pick(f["ep_joint_likelihood"], 40)[0]
    goal, L = f["ep_goal_ind"][eps], f["ep_joint_likelihood"][eps]
    ga.CACHE = bs.ENVS
    bs.reuse_networks()
    TH = dict(np.load(THRESH))
    S = load(out) if os.path.exists(out) else new_sums()
    done = {tuple(c) for c in S["chunks"]}
    chunks = [tuple(c) for c in S["chunks"]]
    loc = np.arange(R * R * bs.M) // bs.M                                       # run j is cell j // M
    rv = np.arange(R, dtype=np.float32)
    t_end, t0, r = time.time() + 60 * float(minutes), time.time(), FIRST_ROUND + k
    while time.time() < t_end:
        for e in range(len(eps)):
            if (r, e) in done:
                continue
            if time.time() >= t_end:
                break
            seed = 1000 + e + 10000 * r
            o, _, _ = fig1.alias_sim(int(eps[e]), bs.CELLS, bs.M, seed)
            X = {a: np.stack([o[a][..., :R] @ rv / o[a][..., :R].sum(-1), o[a][..., R:] @ rv / o[a][..., R:].sum(-1)],
                             -1).astype(np.float16) for a in ps.AGENTS}
            F = fa.fr_streams(bs.recreate_obs(L[e], int(goal[e]), seed), L[e]).mean(-1).astype(np.float32)
            add(S, X, F, loc, TH, np.random.default_rng(seed))
            chunks.append((r, e))
            S["chunks"] = np.array(chunks)
            if len(chunks) % SAVE_EVERY == 0:
                save(S, out, half=True)
            print(f"round {r} environment {e}: {len(chunks)} chunks, {S['n_runs']} runs, "
                  f"{time.time() - t0:.0f} s", flush=True)
        r += n
    save(S, out, half=True)
    print(f"done: {len(chunks)} chunks, {S['n_runs']} runs -> {out}", flush=True)


def total(out, paths):
    S = None
    for p in paths:
        z = load(p)
        if S is None:
            S = z
            continue
        for k in KEYS:
            S[k] += z[k]
        S["n_runs"] += z["n_runs"]
        S["chunks"] = np.concatenate([S["chunks"], z["chunks"]])
    save(S, out)
    print(f"{len(paths)} files, {S['n_runs']} runs ({S['n_runs'] // (R * R)} per location) -> {out}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "thresholds":
        thresholds()
    elif cmd == "pooled":
        pooled(sys.argv[2])
    elif cmd == "collect":
        collect(*sys.argv[2:6])
    elif cmd == "sum":
        total(sys.argv[2], sys.argv[3:])

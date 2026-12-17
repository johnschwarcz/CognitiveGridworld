"""More runs for the scan's environments, in chunks the post renderer can use while collection goes on (17 Dec 2026;
John: "collect about an hour's worth of data, but implemented in a way where we don't need it to finish before we can
use what we currently have ... more trajectories per env is more important than more envs").

For each of the scan's environments (fig1c_build_scan.py; scan_meta.npz), round r = 1 .. ROUNDS adds M = 50 runs per
cell (5000 per environment) with seed 1000 + e + 10000 r, so rounds never repeat the scan's own runs (seed 1000 + e,
round 0). The runs go through fig1.alias_sim exactly as the scan's do: Optimal and Naive Bayes exact, the trained LSTM
and the ESN replayed on the same streams. A chunk keeps only what the pooled grids need:
  X_<Agent>  (5000, T, 2) float16   each run's posterior means of (goal latent, other latent) at every step
  fr         (5000, T)    float32   each run's factorization regret, [FR_g + FR_c] / 2, exact (plot_fig1c_all.fr_streams)
  env, round, seed
Run j belongs to cell j // 50 (cell k = 10 r_g + r_c), as in the scan. Chunks go round-robin over the environments, so
all of them grow together; each is written to a temporary file and renamed, so a reader never sees half a chunk, and
a restart skips the chunks that exist.

    python main/REPLICATION/claude_plots/fig1c_more_runs.py [ROUNDS, default 4] [threads, default 3]
-> main/DATA/experimental/fig1c_compression/more/r<round>_e<env>.npz   (about 3 MB each; 22 s each on 4 CPU threads)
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
import fig1c_build_scan as bs                                                    # noqa: E402

MORE = os.path.join(bs.OUT, "more")
AGENTS = ("Joint", "Naive", "Trained", "Echo")


def chunk_path(r, e):
    return os.path.join(MORE, f"r{r:02d}_e{e:02d}.npz")


def main(rounds=4, threads=3):
    torch.set_num_threads(threads)
    import plot_fig1c_all as fa
    meta = np.load(os.path.join(bs.OUT, "scan_meta.npz"))
    eps, goal, L = meta["eps"], meta["goal"], meta["L"]
    ga.CACHE = bs.ENVS                                                          # the scan's environments
    bs.reuse_networks()
    os.makedirs(MORE, exist_ok=True)
    rv = np.arange(bs.R, dtype=np.float32)
    t0, done = time.time(), 0
    for r in range(1, rounds + 1):
        for e in range(len(eps)):
            path = chunk_path(r, e)
            if os.path.exists(path):
                continue
            seed = 1000 + e + 10000 * r
            out, _, _ = fig1.alias_sim(int(eps[e]), bs.CELLS, bs.M, seed)
            X = {}
            for a in AGENTS:
                b = out[a]
                X[f"X_{a}"] = np.stack([b[..., :bs.R] @ rv / b[..., :bs.R].sum(-1),
                                        b[..., bs.R:] @ rv / b[..., bs.R:].sum(-1)], -1).astype(np.float16)
            obs = bs.recreate_obs(L[e], int(goal[e]), seed)
            fr = fa.fr_streams(obs, L[e]).mean(-1).astype(np.float32)
            tmp = path[:-4] + ".tmp.npz"
            np.savez(tmp, fr=fr, env=e, round=r, seed=seed, **X)
            os.replace(tmp, path)
            done += 1
            print(f"round {r} environment {e}: {done} chunks in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*[int(v) for v in sys.argv[1:3]])

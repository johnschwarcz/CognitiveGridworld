"""The paper's largest echo state network (N = 10,000, marginal belief outputs: sanity_default_reps/
reservoir_ctx_2_10000N_rep0, "Echo (N=10k)" in compare_matched_params.py) replayed on the very streams of the scan
and of fig1c_more_runs.py, chunk by chunk, so the announcement GIF's ESN panel can use it (18 Dec 2026; John: "our
best performing marginal output ESN should be much closer to Naive").

Why: the paper's Figure 1 ESN (N = 1,000, sanity/reservoir_ctx_2_e5) matches Naive Bayes's accuracy overall (0.431
against 0.436 on the scan) but not its behaviour: at near-zero factorization regret, where Optimal, the trained RNN and
Naive Bayes agree, it still misses a quarter of the corners. On the same corner streams of four scan environments
(three of them its worst), the N = 10,000 ESN's estimates at each corner's lowest 5% of regret sit 1.32 lattice steps
off on average, Naive's 1.38, the N = 1,000 ESN's 2.70.

Chunks: round 0 is the scan's own streams (seed 1000 + e), round r >= 1 fig1c_more_runs.py's (seed 1000 + e + 10000 r):
the same observations (fig1.alias_sim draws them from the seed), so the chunk's runs line up one to one with the scan's
or with more/r<r>_e<e>.npz. Rounds go in order and environments round-robin within a round, so every environment grows
together; each chunk is written to a temporary file and renamed, and a restart skips the chunks that exist.

    python main/REPLICATION/claude_plots/fig1c_esn10k_runs.py [ROUNDS, default 8] [threads, default 4] [NET] [k/n] [FIRST]
k/n: only every n-th chunk, from the k-th (chunk index 40 r + e), so n machines can share the replay (18 Dec, John:
"spinning up more cloud machines and running things in parralel"); each writes its own files, and they merge by copying.
FIRST: skip the chunks before this index (done elsewhere).
A machine without the scan's files makes its environments again (fig1c_build_scan.envs: the simulator's seeded test
batch, with the trained network sanity/fully_trained_ctx_2_e5 from the dataset) and picks the same 40 episodes; each
chunk's X_Naive_check against the stored Naive estimates confirms that its streams are the scan's.
-> main/DATA/experimental/fig1c_compression/<NET>/r<round>_e<env>.npz: X_<...> (5000, T, 2) float16, each run's
   posterior means of (goal latent, other latent); env, round, seed; and X_Naive_check (the exact Naive Bayes estimates
   alias_sim recomputed, to confirm the streams match the stored ones). NET (NETS): esn10k (the default; about 9 min a
   chunk on 4 CPU threads, ~6 GB) or lstm200, the 200-unit trained LSTM (sanity_default_reps/fully_trained_ctx_2_200N_rep0,
   329,220 trainable weights against the ESN's 380,020: the Supplement's parameter-matched pair; John, 18 Dec: "with the
   10K ESN gifs let's use the 200-unit LSTMs").
The network (3.2 GB) is in the project's Hugging Face dataset (main/data_tools.py, CGW_DATA_REPO), at
sanity_default_reps/reservoir_ctx_2_10000N_rep0_net.pth; main.data_tools.fetch(<that path>) puts it in main/DATA/.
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

NETS = {"esn10k": dict(load_env="/sanity_default_reps/reservoir_ctx_2_10000N_rep0", reservoir=True, hid=10000,
                       batch=100, key="X_Echo10k"),                         # small batches: ~6 GB of RAM
        "lstm200": dict(load_env="/sanity_default_reps/fully_trained_ctx_2_200N_rep0", reservoir=False, hid=200,
                        batch=1000, key="X_Trained200")}


def chunk_path(r, e, net="esn10k"):
    return os.path.join(bs.OUT, net, f"r{r:02d}_e{e:02d}.npz")


def estimates(b):
    rv = np.arange(bs.R, dtype=np.float32)
    return np.stack([b[..., :bs.R] @ rv / b[..., :bs.R].sum(-1), b[..., bs.R:] @ rv / b[..., bs.R:].sum(-1)], -1)


def main(rounds=8, threads=4, net="esn10k", shard="0/1", first=0):
    torch.set_num_threads(threads)
    meta = os.path.join(bs.OUT, "scan_meta.npz")
    if os.path.exists(meta):
        eps = np.load(meta)["eps"]
    else:                                                                       # another machine: make them again
        eps = bs.pick(np.load(bs.envs())["ep_joint_likelihood"], 40)[0]
        print("environments made again; episodes", list(eps), flush=True)
    ga.CACHE = bs.ENVS                                                          # the scan's environments
    bs.reuse_networks()
    cfg = NETS[net]
    ga.AGENTS[net] = (cfg["load_env"], cfg["reservoir"])
    ga.CFG["hid_dim"], ga.CFG["batch_num"] = cfg["hid"], cfg["batch"]
    os.makedirs(os.path.join(bs.OUT, net), exist_ok=True)
    t0, done = time.time(), 0
    k, n = (int(v) for v in shard.split("/"))
    for r in range(rounds + 1):
        for e in range(len(eps)):
            path = chunk_path(r, e, net)
            i = r * len(eps) + e
            if i % n != k or i < int(first) or os.path.exists(path):
                continue
            seed = 1000 + e + 10000 * r
            out, _, _ = fig1.alias_sim(int(eps[e]), bs.CELLS, bs.M, seed, nets=(net,))   # "Echo": any but "trained"
            tmp = path[:-4] + ".tmp.npz"
            np.savez(tmp, **{cfg["key"]: estimates(out["Echo"]).astype(np.float16)},
                     X_Naive_check=estimates(out["Naive"]).astype(np.float16), env=e, round=r, seed=seed)
            os.replace(tmp, path)
            done += 1
            print(f"round {r} environment {e}: {done} chunks in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(*[int(v) for v in sys.argv[1:3]], *sys.argv[3:6])

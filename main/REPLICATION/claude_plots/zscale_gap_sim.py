# Rebuilt 2026-12-17 from the transcripts of the Claude Code session that wrote it ("cluster training", 2026-11-15):
# every Write and Edit replayed in order. The original is on the local branch zscale-exp of the worktree
# ~/Desktop/cgw_zscale, never pushed and now unreachable. Below this header is the rebuilt file. It writes zscale_gap.json,
# the curve of zscale_tradeoff.py's panel (c) (the paper's Var(z) figure, page 46); needs torch and CognitiveGridworld.
"""What knowing z is worth, as a function of Var(z): goal accuracy at T = 30 on novel environments (pairs of held-out
variables) of exact Bayes with the true likelihood (Joint) and with the likelihood averaged over z across 20,000 random
training pairs (z-blind: what a Generator that ignores z_hat converges to; train_bayes_generator.zblind_table). The gap
Joint - z-blind is what transfer can gain; it closes as Var(z) -> 0 (every pair the same: the task is trivial). d_E 30, z
scaled to Var(z) = 1/R (scale_z_env, z_ref_dim R), |S| 500, 2 batches of 5,000 episodes per R, CPU, Joint computed directly from the table.
(John 11-15: a schematic of "the effect of embedding dim on var(Z) and var(Z) on transfer versus trivial (no gap)";
plotted by zscale_tradeoff.py.)

    python zscale_gap_sim.py 3 5 10 20 30 60 90 300 1000 3000 10000 100000     # ~15 s on one CPU thread

--worlds N (12-21, John: "for panel c's black curve (that is also simulation) can you also draw it in this bounding
box region?"): the same for world seeds 0..N-1 (np.random.seed / torch.manual_seed; the default is world 0), each
world's Joint and z-blind accuracy -> zscale_gap_worlds.json, for the curve's mean and range (zscale_tradeoff.py)

    python zscale_gap_sim.py --worlds 10 3 5 10 20 30 60 90 300 1000 3000 10000 100000   # ~8 min on one thread

--sizes S1,S2,... (12-21, John: "what is the training set size of d-f runs bounding region? Shouldnt we be doing the
calculation of the full curve in the same way?"): the same at each |S| (state_num; a tenth held out, as in the runs)
and world seeds 0..N-1 -> zscale_gap_sizes.json, {R: {|S|: {"joint": [...], "zblind": [...]}}}; (d)-(f) use |S| 50, 75,
100, 125, 250, 500, 1000

    python zscale_gap_sim.py --worlds 5 --sizes 50,75,100,125,250,500,1000 3 5 10 20 30 60 90 300 1000 3000 10000 100000
                                                                         # ~28 min on one thread (or one call per |S|)

--matched (12-21, John: "both should include the same amount of data"): world seeds 0..n-1 at each |S|, n (MATCHED) at least the
number of the figure's runs there -> zscale_gap_matched.json, which zscale_theory_fig.py's panel (c) reads. The file is in the
light bundle (main/data_tools.py light-restore), so this is only needed to redo it. With values of 1/Var(z) after it, only
those are computed and compared with the stored file, which stays as it is

    python zscale_gap_sim.py --matched           # ~20 min of one core, shared by all cores
    python zscale_gap_sim.py --matched 3         # a check of one (~20 s on 4 cores)
"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import torch
torch.set_num_threads(1)
from main.CognitiveGridworld import CognitiveGridworld

SIZES = (50, 75, 100, 125, 250, 500, 1000)                                                # --matched: |S|, and the worlds at each, by 1/Var(z)
MATCHED = {3: (5, 5, 5, 5, 5, 10, 10), 5: (5, 5, 5, 5, 5, 10, 10), 10: (5, 5, 5, 5, 5, 10, 10), 20: (5, 5, 5, 10, 10, 10, 5),
           30: (23, 32, 25, 25, 23, 23, 14), 60: (5, 10, 10, 10, 5, 10, 5),
           **{R: (5, 10, 10, 10, 10, 10, 5) for R in (90, 300, 1000, 3000, 10000, 100000)}}


def gap(R, seed=0, states=500):
    """Joint and z-blind goal accuracy in world `seed` with Var(z) = 1/R and |S| = states"""
    np.random.seed(seed); torch.manual_seed(seed)
    env = CognitiveGridworld(mode=None, ctx_num=2, obs_num=5, realization_num=10, state_num=states, KQ_dim=30, hid_dim=1000,
                             batch_num=5000, step_num=30, show_plots=False, scale_z_env=True, z_ref_dim=R)
    env.device = torch.device("cpu")
    dev, B, Rn, C, O = env.device, env.batch_num, env.realization_num, env.ctx_num, env.obs_num
    BR = torch.arange(B, device=dev)
    rng = np.random.default_rng(10_000)
    train, s, tot = np.arange(env.test_states, env.state_num), env.env_z_scale(), 0.
    for _ in range(10):
        c = rng.choice(train, size=(2000, 2))
        z01 = np.einsum('nok,nok->no', env.all_K[c[:, 0]], env.all_Q[c[:, 1]]) * s
        z10 = np.einsum('nok,nok->no', env.all_K[c[:, 1]], env.all_Q[c[:, 0]]) * s
        tot = tot + env.sigmoid(env.soft_roll(z01)[..., :, None] * env.soft_roll(z10)[..., None, :]).sum(0)
    Lbar = torch.as_tensor(tot / 20000, device=dev, dtype=torch.float32).reshape(O, -1).clamp(1e-6, 1 - 1e-6)
    acc = {"joint": [], "zblind": []}
    zs = []
    for rep in range(2):
        env.test_set = True
        env.run_generators()
        L = torch.as_tensor(env.joint_likelihood, dtype=torch.float32).reshape(B, O, -1).clamp(1e-6, 1 - 1e-6)
        g = torch.as_tensor(env.goal_ind, device=dev).long()
        gv = torch.as_tensor(env.goal_value, device=dev).long()
        o = torch.as_tensor(env.obs_flat, device=dev, dtype=torch.float32)
        llz = torch.einsum('bto,ok->bk', o, Lbar.log()) + torch.einsum('bto,ok->bk', 1 - o, (1 - Lbar).log())
        postz = torch.softmax(llz, -1).reshape(B, Rn, Rn)
        ll = torch.einsum('bto,bok->bk', o, L.log()) + torch.einsum('bto,bok->bk', 1 - o, (1 - L).log())
        post = torch.softmax(ll, -1).reshape(B, Rn, Rn)
        acc["zblind"].append(float((torch.where(g[:, None] == 0, postz.sum(2), postz.sum(1)).argmax(-1) == gv).float().mean()))
        acc["joint"].append(float((torch.where(g[:, None] == 0, post.sum(2), post.sum(1)).argmax(-1) == gv).float().mean()))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def matched(Rs):
    """{R: {|S|: {"joint": [...], "zblind": [...]}}} of the worlds in MATCHED"""
    from multiprocessing import Pool
    jobs = [(float(R), seed, S) for R in Rs for S, n in zip(SIZES, MATCHED[R]) for seed in range(n)]
    with Pool(os.cpu_count()) as pool:
        res = dict(zip(jobs, pool.starmap(gap, jobs, chunksize=1)))
    return {float(R): {S: {k: [res[float(R), seed, S][k] for seed in range(n)] for k in ("joint", "zblind")}
                       for S, n in zip(SIZES, MATCHED[R])} for R in Rs}


if __name__ == "__main__":
    args, worlds, sizes = sys.argv[1:], None, None
    if args[:1] == ["--matched"]:
        dst = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale", "zscale_gap_matched.json")
        new = matched([int(x) for x in args[1:]] or list(MATCHED))
        if args[1:]:
            old = json.load(open(dst))
            for R in new:
                d = [abs(a - b) for S in new[R] for k in new[R][S] for a, b in zip(new[R][S][k], old[str(R)][str(S)][k], strict=True)]
                print(f"Var z = 1/{R:g}: {len(d) // 2} worlds, largest difference from the stored accuracies {max(d):.1e}")
        else:
            json.dump(new, open(dst, "w"), indent=1)
            print("->", dst)
        sys.exit()
    while args[:1] in (["--worlds"], ["--sizes"]):
        if args[0] == "--worlds":
            worlds = int(args[1])
        else:
            sizes = [int(x) for x in args[1].split(",")]
        args = args[2:]
    if sizes is not None:                          # every |S| and world: zscale_gap_sizes.json
        out = {}
        for R in [float(x) for x in args]:
            out[R] = {}
            for S in sizes:
                w = [gap(R, s, S) for s in range(worlds or 1)]
                out[R][S] = {k: [x[k] for x in w] for k in ("joint", "zblind")}
                g = np.subtract(out[R][S]["joint"], out[R][S]["zblind"])
                print(f"Var z = 1/{R:g}, |S| {S}: gap {g.mean():.3f} (range {g.min():.3f}-{g.max():.3f})", flush=True)
        dst = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale", "zscale_gap_sizes.json")
        json.dump(out, open(dst, "w"), indent=1)
        print("->", dst)
        sys.exit()
    out = {}
    for R in [float(x) for x in args]:
        if worlds is None:
            out[R] = gap(R)
            print(f"Var z = 1/{R:g}: " + "  ".join(f"{k} {v:.3f}" for k, v in out[R].items())
                  + f"  gap {out[R]['joint'] - out[R]['zblind']:.3f}", flush=True)
        else:
            w = [gap(R, s) for s in range(worlds)]
            out[R] = {k: [x[k] for x in w] for k in ("joint", "zblind")}
            g = np.subtract(out[R]["joint"], out[R]["zblind"])
            print(f"Var z = 1/{R:g}: gap {g.mean():.3f} (range {g.min():.3f}-{g.max():.3f}, {worlds} worlds)", flush=True)
    dst = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale",
                       "zscale_gap.json" if worlds is None else "zscale_gap_worlds.json")
    json.dump(out, open(dst, "w"), indent=1)
    print("->", dst)

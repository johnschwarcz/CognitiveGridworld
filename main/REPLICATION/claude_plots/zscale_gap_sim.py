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
"""
import os, sys, json
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import torch
torch.set_num_threads(1)
from main.CognitiveGridworld import CognitiveGridworld
out = {}
for R in [float(x) for x in sys.argv[1:]]:
    np.random.seed(0); torch.manual_seed(0)
    env = CognitiveGridworld(mode=None, ctx_num=2, obs_num=5, realization_num=10, state_num=500, KQ_dim=30, hid_dim=1000,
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
    out[R] = {k: float(np.mean(v)) for k, v in acc.items()}
    print(f"Var z = 1/{R:g}: " + "  ".join(f"{k} {v:.3f}" for k, v in out[R].items()) + f"  gap {out[R]['joint'] - out[R]['zblind']:.3f}",
          flush=True)
dst = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale", "zscale_gap.json")
json.dump(out, open(dst, "w"), indent=1)
print("->", dst)

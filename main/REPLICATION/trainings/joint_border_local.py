# Rebuilt 2026-12-17 from the transcripts of the Claude Code session that wrote it ("cluster training", 2026-11-15/16):
# every Write and Edit replayed in order. The original is on the local branch zscale-exp of the worktree
# ~/Desktop/cgw_zscale, never pushed and now unreachable. Below this header is the rebuilt file. It is the local GPU queue
# that trained the Var(z) figure's local runs (runs/bayes_gen/joint_S*_d*_s*_z*.jsonl), kept so the code is not lost: it
# does NOT run against this repository as is. It passes --stop-converged to train_bayes_generator.py, an option of the
# worktree's version of that script (with its other worktree-only changes: --target exact, its task map) that was not
# recovered.
"""More seeds on the law's border, Generator on Joint Bayes' answers (John 11-15: "it seems like it's just a matter of
stochasticity, nothing else. Let's just put our compute onto filling out more seeds onto the border of the law (with joint
Bayes)"). The 16 border cells of ZTASKS 307-338 (per world, the last tested |S| below the law's threshold and the first at
or above it) have seeds 0-3 on the cluster; this queue adds seeds 4, 5, ... on the local GPUs, two runs per GPU, every cell
once per seed round, cells nearest the threshold (smallest |log lambda|) first. Same runs as the cluster's (label joint,
sampled observations, 8,000 episodes, batch 10k), except that a transfer stops once converged (--stop-converged: past
3,000 episodes, >= .3 and < .02 change over 2,000 episodes; failures run all 8,000).

    nohup setsid python joint_border_local.py > runs/bayes_gen/joint_border_local.out 2>&1 &   # from the worktree root
    nohup setsid python joint_border_local.py --ring > runs/bayes_gen/joint_ring_local.out 2>&1 &
    touch runs/STOP_joint_border                                                                 # launch nothing new (either)
--ring (11-16 05:50 ET, once seeds 0-9 of the border cells were done and the GPUs idle): the cells one step further out,
past the law (and the graded original d_E 90 at |S| 75), which had one to three seeds, filled to ten seeds (0-9, skipping
those the cluster ran), so that one-seed cells beside the border cannot hide a miss.
-> runs/bayes_gen/joint_S<S>_d<d>_s<seed>_z<arm>.jsonl (read by zscale_theory_fig.py), stdout in runs/bayes_gen/border_out/.
"""
import os, sys, time, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
PY = sys.executable
GPUS, PER_GPU, THREADS, EPISODES, SEEDS = (0, 1), 2, 2, 8000, range(4, 10)
BORDER = [(250, 60, "env"), (100, 60, "none"), (125, 60, "env"), (1000, 10, "none"), (125, 20, "none"), (250, 20, "none"),
          (75, 60, "none"), (100, 90, "none"), (75, 30, "none"), (100, 30, "none"), (50, 10, "env"), (50, 20, "env"),
          (75, 20, "env"), (250, 90, "env"), (500, 90, "env"), (125, 90, "none")]


def lam(S, d, arm):
    x = 8 * np.pi ** 2 * (1 / 30 if arm == "env" else 1 / d)
    return (S - S // 10) / (d * np.sinh(x) / x)


RING = [(125, 60, "none"), (125, 30, "none"), (100, 20, "env"), (250, 90, "none"), (75, 10, "env"), (500, 60, "env"),
        (500, 20, "none"), (1000, 90, "env"), (75, 90, "none")]


def name(S, d, arm, seed):
    return f"joint_S{S}_d{d}_s{seed}_z{arm}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ring", action="store_true", help="the RING cells, seeds 0-9 (skipping the cluster's)")
    a = ap.parse_args()
    cells, seeds = (RING, range(10)) if a.ring else (BORDER, SEEDS)
    order = sorted(cells, key=lambda c: abs(np.log(lam(*c))))       # nearest the threshold first, every cell per seed
    full = [(S, d, arm, seed) for seed in seeds for S, d, arm in order]
    cluster = os.path.join(ROOT, "main", "DATA", "experimental", "bayes_gen_zscale")
    out = os.path.join(ROOT, "runs", "bayes_gen", "border_out")
    os.makedirs(out, exist_ok=True)
    stop = os.path.join(ROOT, "runs", "STOP_joint_border")
    queue = [c for c in full if not os.path.exists(os.path.join(out, name(*c) + ".done"))
             and not os.path.exists(os.path.join(cluster, name(*c) + ".jsonl"))]
    slots = {(g, k): None for g in GPUS for k in range(PER_GPU)}
    print(f"{time.strftime('%H:%M:%S')} {len(queue)} of {len(full)} runs to go; order "
          + ", ".join(f"{arm} d{d} S{S} ({lam(S, d, arm):.2f})" for S, d, arm in order), flush=True)
    while queue or any(slots.values()):
        for key, job in slots.items():
            if job is not None and job[0].poll() is not None:
                p, cell, t0 = job
                if p.returncode == 0:
                    open(os.path.join(out, name(*cell) + ".done"), "w").close()
                print(f"{time.strftime('%H:%M:%S')} {name(*cell)} exit {p.returncode} after {(time.time() - t0) / 60:.1f} min",
                      flush=True)
                slots[key] = None
            if slots[key] is None and queue and not os.path.exists(stop):
                S, d, arm, seed = cell = queue.pop(0)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(key[0]), OMP_NUM_THREADS=str(THREADS),
                           MKL_NUM_THREADS=str(THREADS), SLURM_CPUS_PER_TASK=str(THREADS), MPLBACKEND="Agg")
                cmd = [PY, os.path.join(ROOT, "main", "REPLICATION", "trainings", "train_bayes_generator.py"), "--label", "joint",
                       "--S", str(S), "--d", str(d), "--seed", str(seed), "--zscale", arm, "--episodes", str(EPISODES),
                       "--stop-converged"]
                log = open(os.path.join(out, name(*cell) + ".out"), "w")
                slots[key] = (subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), cell, time.time())
                print(f"{time.strftime('%H:%M:%S')} GPU {key[0]}: {name(*cell)}", flush=True)
        if os.path.exists(stop) and not any(slots.values()):
            break
        time.sleep(10)
    print(f"{time.strftime('%H:%M:%S')} done", flush=True)


if __name__ == "__main__":
    main()

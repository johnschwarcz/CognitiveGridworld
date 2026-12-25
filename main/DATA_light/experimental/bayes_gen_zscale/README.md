# The Var(z) figure's published values

`zscale_theory_published.json` holds the values that the paper's Var(z) figure (page 46,
`main/REPLICATION/claude_plots/zscale_theory_fig.py`) plots, **recovered from the submitted figure's vector PDF**
(`figures/PDFs/zscale_theory.pdf`, rendered 2026-11-16). They are not the raw run logs: the logs, their caches and the
code that drew the figure lived only in the git worktree `~/Desktop/cgw_zscale` (local branch `zscale-exp`, never
pushed) on a computer that is no longer available.

## What it holds

One row per run, 296 runs, in the order the original script read the logs (sorted cluster logs, then sorted local runs):

| column | meaning |
|---|---|
| `source` | `cluster`: the ELSC cluster's Var(z) runs (`train_cluster_runs.py`); `local`: runs/bayes_gen on the local GPUs (`joint_border_local.py`) |
| `arm`, `d_E`, `S`, `seed` | the run: `env` = z scaled, `none` = unscaled; d_E; \|S\|; its seed |
| `acc` | the plug-in's goal accuracy at T on novel environments at the run's last test (10,000 episodes: exact) |
| `gap` | the run's Joint - z-blind accuracy, mean over its tests (panel c) |
| `var_z` | Var(z) of the run's own world (panels a-c) |

Also `gap_sim`, the curve of `zscale_gap_sim.py` (Joint - z-blind accuracy at Var(z) = 1/R), and `beeswarm_order`, the
order in which the published figure's panel (e) placed each row's runs: numpy's quicksort leaves the order of equal
lambdas to the machine's sort (the published render used numpy 1.26's generic sort; an AVX-512 machine sorts them
differently), so the order is recorded.

**How exact:** redrawn from this file, the published figure is reproduced to the PDF's precision: every path within
6e-6 pt, every text run and the colour bar identical (checked 2026-12-17 with matplotlib 3.10.0 under stock rc settings,
on numpy 1.26.4 and 2.5.5). The accuracies are exact (multiples of 1e-4); the gaps and Var(z) to ~1e-8. Not recovered,
because the figure does not show them: each run's transfer score n, its Joint and z-blind accuracies separately and its
test history (so `--metric n` and the logged-gap printout need raw logs, `--logs`).

## Redrawing

    python main/data_tools.py light-restore                                                  # this folder -> main/DATA
    python main/REPLICATION/claude_plots/zscale_theory_fig.py --pdf --final-only              # camera-ready (the paper's)
    python main/REPLICATION/claude_plots/zscale_theory_fig.py --pdf --final-only --submitted  # as submitted, exactly

-> `main/REPLICATION/figure_bin/zscale_theory.pdf` and `zscale_theory_submitted.pdf`.

## The code, rebuilt

The scripts were rebuilt on 2026-12-17 from the transcripts of the Claude Code sessions that wrote them (every Write and
Edit replayed in order); the originals are on the unreachable branch `zscale-exp`:

- `claude_plots/zscale_theory_fig.py`: the figure (byte for byte the original's 29,057 bytes in its first commit here);
  `claude_plots/zscale_tradeoff.py`: its first row, panels (a)-(c). On this file they redraw the published figure exactly,
  which tests both.
- `claude_plots/zscale_gap_sim.py`: writes `zscale_gap.json`, the `gap_sim` curve (needs torch and CognitiveGridworld).
  With `--matched` it writes `zscale_gap_matched.json` (2026-12-21, here too): the simulated accuracies behind the band of
  the camera-ready figure's panel (c), one per world, Var(z) and |S|. Not recovered from the PDF: `--matched 3` recomputes
  its 45 worlds at Var(z) = 1/3 and finds them equal to the stored ones.
- `claude_plots/zscale_progress.py`: `STOPPED`, the cluster runs cancelled once converged (18 of its 20 entries are runs
  of the figure; their last test counts as final).
- `trainings/joint_border_local.py`: the local queue that trained the local runs (seeds 4-9 on the law's border, then
  `--ring`: the neighbouring cells filled to seeds 0-9). It passes `--stop-converged` to `train_bayes_generator.py`.
- `trainings/train_bayes_generator.py`: the worktree's additions, rebuilt from the same transcripts (12-17) and added
  off by default: `--stop-converged`, `--target {sampled,exact}`, `--fast-truth` (opt-in here; the worktree applied it
  to every truth run), and the 32 border-seed tasks as 339-370. Tasks 0-338 and the defaults are unchanged.
- `trainings/zscale.sbatch`: the cluster job, reconstructed (the original was never committed).

## Retraining

Retrained runs need not reproduce these numbers exactly (new seeds, new hardware); the published figure is drawn from
`zscale_theory_published.json` above.

- **Cluster runs** (131: tasks 155-203, 225-242, 267, 274-279, 282, 285-294, 325-370 of `train_bayes_generator.py`;
  the other tasks of 155-370 were cancelled or never run): `sbatch main/REPLICATION/trainings/zscale.sbatch` on the ELSC
  cluster, which runs `python main/REPLICATION/trainings/train_bayes_generator.py --task <t>` per array task. Their
  original logs may still be on the cluster, under `~/cgw_zscale/runs/bayes_gen/`
  (`python main/REPLICATION/claude_plots/zscale_progress.py --pull` fetches them into `main/DATA/experimental/bayes_gen_zscale`).
- **Local runs** (seeds 4-9 on the law's border, then the neighbouring cells to seeds 0-9; their logs are lost):
  `python main/REPLICATION/trainings/joint_border_local.py`, then the same with `--ring`. Each queued run is
  `train_bayes_generator.py --label joint --S <S> --d <d_E> --seed <s> --zscale <env|none> --episodes 8000 --stop-converged`.
- **Drawing from raw logs** instead of the published values: `zscale_theory_fig.py --logs` (with `zscale_progress.STOPPED`).

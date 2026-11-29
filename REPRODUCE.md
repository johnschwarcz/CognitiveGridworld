# Reproducing the data and figures

The repository holds code, figures and a small data bundle. The large data lives outside git. Most data is never needed
whole: rebuild only what one analysis needs.

## What is where

| tier | size | where | how to get it |
|---|---|---|---|
| code, figures (`main/REPLICATION/figure_bin`, PNG/SVG) | — | git | clone |
| light: figure-level summary caches | ~185 MB (555 files) | git, `main/DATA_light/` | `python main/data_tools.py light-restore` (enough for some figures only, listed below; most through-training figures also need `analysis/probes.npz` and their per-checkpoint caches from the archive: `plan` / `fetch`) |
| archive: weights, training-run logs, the probe set (375.9 GB in `main/DATA`), and the costly caches: a selection of both (below) | 81 GB (15,823 files) as uploaded on 2026-11-03 | private Hugging Face dataset `johnschwarcz/cognitive-gridworld-data` | `python main/data_tools.py fetch '<pattern>'` (needs a read token: `export HF_TOKEN=...`; access is by request to the author, John Schwarcz, whose e-mail the paper's arXiv listing links: https://arxiv.org/abs/2603.27134) |
| caches: everything else in `main/DATA` | 118.5 GB | the costly ones in the archive (`ARCH_CACHES`, below); the rest not stored | fetch the archived ones (`plan` lists them), regenerate the rest (below) |

`main/DATA` holds 40,050 files, 494.5 GB. `main/DATA_MANIFEST.md` summarises every folder of `main/DATA` (size, tier,
the modules that mention it). `main/DATA_MANIFEST.tsv` lists every file with its size and tier: `archive` 18,566 files,
`cache` 21,089, `light` 395 (`main/DATA_light` also holds 160 small `archive`-tier files of the training runs:
`run.json`, `tests.npz`, `sel.npz`). The tier says what a file is, not whether it is stored: the archive holds a
selection of the `archive` tier and of the caches.

## Setup

1. Create the environment with `conda env create -f environment.yml -n CG`, then `conda activate CG` (exact versions of
   a linux-64 environment with Python 3.12.9; without `-n` it is named `eureka`, as in the file). Alternatively,
   `pip install -r requirements-core.txt` installs torch 2.5.1, numpy 1.26.4, scipy 1.15.1, matplotlib 3.10.0 and the
   rest into the Python that runs pip, which must be 3.11 or 3.12: the code needs Python 3.11 or newer
   (fig_more_channels.py needs 3.12), and numpy 1.26.4 has wheels only up to Python 3.12.
   The README's `conda create --name CG --file packages.txt` (the same conda packages as an explicit linux-64 spec)
   does not install huggingface_hub, which `fetch` needs: run `pip install huggingface_hub` in that environment.
2. `export CGW_ROOT=/path/to/your/clone`. Modules take the clone's path from it (most default to
   `/home/johns/Desktop/CognitiveGridworld`) or find it from their own location. `CGW_PY` overrides the python that a
   few modules use to launch workers. Some scripts in `main/REPLICATION/claude_plots`, and
   `trainings/fr_proxy_runs/capture_batches.py`, also use files under `/tmp/claude-1002/`, the scratch directory of an
   earlier session, which the repository does not hold:
   * hidden_bayes_prs.py reads a logit cache there (the one plot_fig1c_pr_logit.py writes) and fails on another
     machine. So does fig1c_lesion_test.py: it reads files there to compute a network's subspaces when
     `<net>_subspaces.npz` is missing, and the light bundle holds the trained network's but not the
     `trained_subspace_info.json` read with it, which is not archived either.
   * fig1c_scan_credit.py reads a file there only in its `check` mode.
   * plot_fig1c_hidden_pr.py, plot_dynamics_interference_cell.py and plot_fig1c_pr_logit.py use files there only when
     they rebuild their data (`--rebuild`, or the data file missing). Their data files are in the light bundle, so after
     light-restore they redraw their figures. When plot_fig1c_pr_logit.py rebuilds, it reads its logit cache there if
     it exists (`--rebuild` deletes it first); otherwise it computes the logits (~3 min) and then fails writing the
     cache there.
   * td_tt_memlen.py (an optional check) and fig_batch_routes.py (queue files; `CGW_QUEUE_DIR` overrides the folder)
     read files there only when they exist; td_tt_memcuts.py, td_tt_memlen.py and capture_batches.py write their
     worker logs or run folder there.
3. Run `python main/data_tools.py light-restore` to copy the light bundle into `main/DATA`.
4. GPU modules take one GPU each: `CUDA_VISIBLE_DEVICES=0` (or `1`).
5. Every module in `main/REPLICATION/claude_plots` has a docstring: most say how to run the module, and about a third
   how long it takes. Fewer than half of the older scripts at the top of `main/REPLICATION` have one.

## Figures that redraw from the light bundle alone

Checked on 2026-11-29 in a fresh copy of the repository after `light-restore`, with no archive files and no GPU (the
pinned packages, Python 3.12): each of the 119 scripts that write into `main/REPLICATION/figure_bin` was run from the
repository root, without arguments, for at most 5 minutes. These ten drew their figures:

| script (in `main/REPLICATION/claude_plots/`) | writes to `figure_bin/` | time |
|---|---|---|
| `fig2b_fr_panel.py` | `fig2b_fr_panel.pdf`, `fig2b_fr_panel.svg` | 4 s |
| `plot_dynamics_interference_cell.py` | `dynamics_interference_cell_1pct_xcorr.png` | 4 s |
| `plot_fig1c_hidden_pr.py` | `fig1c_hidden_pr.png` | 3 s |
| `plot_fig1c_hidden_vs_bayes.py` | `fig1c_hidden_vs_bayes.png` | 3 s |
| `plot_fig1c_measures_jumps.py` | `fig1c_measures_jumps.png` | 3 s |
| `plot_fig1c_pr.py` | `fig1c_participation_ratio.png`, `fig1c_pr_bars.png` | 4 s |
| `plot_fig1c_pr_logit.py` | `fig1c_participation_ratio_logit.png` | 4 s |
| `plot_fig1c_split_movie.py` | `fig1c_movie_split_pairs.gif` | 37 s |
| `plot_fig1c_splitting.py` | `fig1c_splitting.png` | 4 s |
| `td_tt_learnmask.py` | `td_tt_learnmask.png` | 4 s |

Of the other 109:
* 88 stop at a file of `main/DATA` that the light bundle does not hold: weights, logs or caches to fetch from the
  archive or regenerate (`plan` / `fetch`, above). A script that loads a network with `load_env` names the missing
  `<name>_net.pth`.
* 7 finish without writing a figure: `fig_main_common.py`, `fr_theory_additions_plot.py`, `plot_fig1c_mesh.py`,
  `plot_matched_params_equal_data.py`, `td_tt_lesions.py` (it prints numbers), `td_tt_neural.py` and `td_tt_swaps.py`
  (with no command it prints its docstring).
* `fr_theory.py` and `td_tt_entangled_learning.py` need a command (`td_tt_entangled_learning.py <what> [args]`). The
  theory figures need no data: by its docstring,
  `python main/REPLICATION/claude_plots/fr_theory.py all --out main/DATA/experimental/fr_theory` builds them from
  scratch in about 12 minutes on one core, with the caches that `fr_theory_figure.py` reads (which also needs
  `fr_theory_additions.py data`; until both have run, it stops and says so). Here, on a shared 4-core machine,
  `fr_theory.py figure`, which builds the same caches when they are missing, read no data file but had not finished
  after 30 minutes.
* The other 11 stop with an error on inputs that the light bundle leaves empty or incomplete.

## Minimal regeneration for one analysis

* `python main/data_tools.py plan <name>` prints, for a traced command:
  * the archive files to fetch, including every cache it reads that the archive selection holds;
  * the light files it uses;
  * the commands to run first, in order, with runtimes.

  Example, `plan ipcs_figure` (td_tt_interaction_pcs.png):
  1. fetch the trained run's 114 archived interaction-direction caches
     (`through_training/interaction_pcs/trained_*.npz`, 0.13 GB);
  2. run `figure` (~2 s).
* A cache in the archive selection is fetched even when a trace writes it. To regenerate it instead, plan the command
  that writes it: `plan ipcs_49995` fetches the probe set, the checkpoint and that checkpoint's archived analysis cache
  (`analysis/trained/ck_49995.npz`; 3 files, 0.40 GB), then runs `td_tt_interaction_pcs.py one 49995` (~3 s on a GPU).
  Regenerating all 114 needs the run's 114 checkpoints (4.0 GB). A cache outside the selection is planned through the
  trace that writes it; per-checkpoint families generalise from one traced checkpoint.
* Traces are stored in `main/deps/`. Currently there are three: `ipcs_49995`, `lesfix_49995` and `ipcs_figure`.
* To add a trace, run `python main/data_tools.py trace <name> <script.py> [args]` on a machine that has the inputs. The
  outputs must not exist yet, because resumable harvests skip existing files. The trace records exactly which
  `main/DATA` files the run reads and writes.
* td_tt_interaction_pcs checks itself against `analysis/<run>/ck_*.npz` only when that file exists; `plan ipcs_49995`
  lists the trained run's (archived) one. A file listed under "no trace writes yet" is a cache outside the selection:
  either its producer has not been traced, or it is optional.

## Costs in the training-dynamics family (one GPU)

* Weights: the runs that the through-training analyses use saved 114 checkpoints each (`ckpt_ep*_net.pth`); other runs
  saved between 1 and 683. A checkpoint is about 35 MB for the N=1000 LSTM, so about 4 GB per 114-checkpoint run.
* Per-checkpoint harvests (forward passes over the weights):

  | harvest | per checkpoint |
  |---|---|
  | `analysis/<run>/ck_*.npz` (td_analysis; 38 GB in total; the slowest) | ~65 s |
  | interaction directions | ~3 s |
  | flips, flip ratios | ~4 s |
  | fixed-direction lesions | ~25 s |
  | first lesion pass (109 conditions) | ~11 min |

* Summary caches (`combined`, `ratios`, `numbers`) take seconds to minutes on a CPU. Figures take seconds.
* Rebuilding all caches takes about a day of GPU time. A single analysis usually needs one run's checkpoints and minutes
  to a couple of hours.

## On a weak machine (CPU only)

* Set `CUDA_VISIBLE_DEVICES=""`. Modules fall back to the CPU (`td_tt_intervene._device`); one harvest
  (td_tt_flips) requires a GPU.
* Measured: the interaction-direction harvest takes 10.8 s per checkpoint on 4 CPU threads, using 2.3 GB of RAM. On a
  GPU it takes 2-3 s. Light forward passes are fine on a CPU.
* The per-checkpoint analysis harvest (`td_analysis`, ~65 s per checkpoint on a GPU, including a credit-assignment
  pass) is the step to avoid on a CPU: fetch its archived caches instead.
* Most figures and summary analyses only read caches: seconds to minutes on a CPU, with 8 GB of RAM enough for
  `pairs_v2.npz` (1.2 GB). The largest caches, `cache/gradflow_trained.npz` and `cache/gradflow_echo.npz` (8.6 GB
  each), are loaded whole by gradflow_analysis.py, which needs more RAM than that; every other cache is under 2 GB.
* `plan <name>` lists what to fetch. Fetch archived caches rather than weights whenever a cache exists.

## Tested (2026-11-03)

A fresh copy of the repository was given only the inputs `plan` lists: the probe set, one checkpoint and one 26 MB
reference cache. With `CGW_ROOT` pointing at the copy, it regenerated two caches:

| cache | max relative difference from the original |
|---|---|
| `through_training/interaction_pcs/trained_49995.npz` | 4e-17 |
| `through_training/lesions/trained/fixed_49995.npz` | 4e-16 |

## What the archive holds (`archive_selection` in main/data_tools.py)

As uploaded on 2026-11-03, the archive held 15,823 files (81.4 GB): 38 GB of weights, logs and the probe set and 43 GB
of caches, chosen by the rules below. The sizes below are those of the committed manifest, on which `archive_selection`
now selects 26,188 files (215.4 GB). Whether the files added to `main/DATA` since 2026-11-03 were uploaded cannot be
checked from the repository.

Weights through training (all 114 checkpoints, 14.5 GB) are kept only where through-training analyses use them:
* the Trained RNN and the ESN;
* the width and loss-power replications: N = 50, 200, 100 × 5 seeds, and loss power 1.

Every other run folder (`<name>_s<8 digits>/`) keeps only its last checkpoint. Checkpoint folders named otherwise, such
as `dense500/*_ep505` and `replicate*/*_ep2005`, are not thinned: all their checkpoints are selected (1,720 files,
60.1 GB). Only the last optimizer state (`adam_ep*.pth`) is kept per `<name>_s<8 digits>/` run folder; the folders
named otherwise keep all of theirs (106 files, 2.4 GB). All training logs, the probe set and the other experiments'
networks are kept.

Caches that are expensive or irreplaceable are archived as well (`ARCH_CACHES`, 49.5 GB):
* all through-training analysis caches, `through_training/` (20.5 GB). Lesion passes and memory cuts cost about
  10-13 GPU-hours per GB;
* the per-checkpoint analysis harvest (`analysis/`) of the Trained RNN and the ESN (9.5 GB), the inputs most modules
  read;
* the same harvest for the joint-loss and MLP runs (19 GB). Their intermediate weights are not archived, so these are
  their only through-training record;
* the FF training curves (0.8 GB).

The width and loss-power runs' harvests (13 GB) are not archived. They take about 3 GPU-hours to regenerate from the
archived weights.

Not uploaded, and kept only on John's machine:
* the very wide networks (`ff_deep/widths`, 28 GB; `lazyrich`, 7 GB);
* the other runs' intermediate checkpoints (170 GB; 30 GB on 2026-11-03);
* older optimizer states (3.8 GB).

## Why the full local archive is ~376 GB

| what | size |
|---|---|
| weights through training (8,632 checkpoints of the training-dynamics runs, 1 to 683 per run) | 253.6 GB |
| other weights of those runs (within-episode `ckpt_u*`, `ckpt_latest`, extension checkpoints) | 15.3 GB |
| wide feed-forward networks (`ff_deep/widths`, N = 10,000 units; final, resume and optimizer files) | 28.3 GB |
| large reservoirs and sanity runs (`lazyrich`, `sanity*`) | 17.7 GB |
| optimizer states (1 to 11 per training-dynamics run) | 10.6 GB |
| `final_net` files (weights plus training logs) | 13.3 GB |
| other runs | 25.5 GB |
| training-run logs and tests | 11.3 GB |
| probe set | 0.3 GB |

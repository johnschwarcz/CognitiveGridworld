# Reproducing the data and figures

The repository holds code, figures and a small data bundle. The large data lives outside git. Most data is never needed
whole: rebuild only what one analysis needs.

## What is where

| tier | size | where | how to get it |
|---|---|---|---|
| code, figures (`main/REPLICATION/figure_bin`, PNG/SVG) | — | git | clone |
| light: figure-level summary caches | ~190 MB (568 files) | git, `main/DATA_light/` | `python main/data_tools.py light-restore` (enough for some figures only, listed below; most through-training figures also need `analysis/probes.npz` and their per-checkpoint caches from the archive: `plan` / `fetch`) |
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
2. Modules find the clone from their own location (since 12-17; most used to default to the author's
   `/home/johns/Desktop/CognitiveGridworld`); `export CGW_ROOT=/path/to/a/clone` still overrides that. The scripts in
   `main/REPLICATION/thesis` and `main/REPLICATION/ongoing_research`, and some at the top of `main/REPLICATION`, also
   need the clone on the import path (`export PYTHONPATH=/path/to/your/clone`); without it they stop at `import main`.
   `CGW_PY` overrides the python that a few modules use to launch workers (default: the python running them). Some scripts in `main/REPLICATION/claude_plots`, and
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

## Which script draws which figure of the paper

Numbers as in the submission of 2026-12-13 (51 pages). Scripts are in `main/REPLICATION/`; each one's docstring says what it reads.
Matched on 2026-12-22 by the files' names or, where a name had changed, by the panels' content against the scripts' output. On the
same day the scripts ran in a clean copy of the code plus the light bundle; "drawn" means that the script gave the figure there.

Data: **git** = the light bundle, or nothing; **git, recovered** = values read off the submitted figure's vector PDF, kept in the
light bundle, because the raw logs were on a computer that is gone; **archive** = files to fetch from the private archive;
**missing** = files that none of these hold (note 3). "By hand" = arranged and relabelled in Inkscape from the script's output, so the script
gives these panels, not the finished page.

| figure (page) | file in the paper | script | data | test | by hand |
|---|---|---|---|---|---|
| 1 (4) | `state_space_generator_final_prep_refactor` | `schematics/generation_schematic.py` (a new random example each run) | git | drawn | layout, symbols |
| 2 (4) | `joint_independent_comparison_final_final_prep_FR_unclipped` | `compare_sanity.py`: (a) `plot_likelihood`, (b) `plot_perf`; (b)'s regret: `claude_plots/fig2b_fr_panel.py` | git (over 75 GB of memory) | drawn, note 4 | layout |
| 3 (5) | `network_perf_final_final_prep_2` | (b)-(d) `compare_sanity.py`, `plot_perf`; the same over 5 seeds: `compare_sanity_reps.py` | archive (147 MB); over 5 seeds: git | drawn, note 4 | (a) is a drawing |
| 4 (6) | `net_belief_final_final_prep_3` | `compare_sanity.py`: (a) `plot_belief`, (b) `plot_density_curves` | archive (147 MB) | drawn, note 4 | layout, labels |
| 5 (7) | `generalization_rearrange4` | `schematics/goal_schematic.py` (a new random example each run) | git | drawn | layout, labels |
| 6 (7) | `embedding_RCC_2` | (c) `compare_RL.py`, `plot_RL_training` | archive (98 MB); the submitted run's: missing | (c) drawn, from another run, note 5 | (a), (b) are drawings |
| 7 (8) | `updated_preference_landscape12` | `plot_controllers.py` (other random examples) | archive (98 MB), git history (note 3) | drawn | layout |
| 8 (24) | `KQ_schematic_final4_light` | `schematics/state_schematic_unified.py` (shown on screen only) | git | drawn | layout, labels |
| 9 (26) | `param_control_c` | `claude_plots/plot_matched_params_joint.py --paper` | git, recovered | drawn | |
| 10 (28) | `esn_convex` | `claude_plots/esn_convex_plot.py --pdf` | git, recovered | drawn | |
| 11 (28) | `with_c3v2` | `compare_sanity.py`, `plot_perf`, its part with three context variables | archive (1.8 GB) | drawn, note 4 | layout |
| 12 (28) | `calibration_by_tier` | `claude_plots/fig_supp_diagnostics_print.py`; its numbers: `claude_plots/fig_supp_diagnostics.py`, after its `--harvest 1 ...` and `--harvest 2 ...`; see note 1 | git, recovered; to compute the numbers again: archive (.6 GB) | drawn, both, note 4 | |
| 13 (30) | `fig13_shuffled_routes` | `claude_plots/fig13_shuffled_routes.py --paper` | missing | stops | |
| 14 (30) | `bayes_gen_fr_div_band_e30k` | `claude_plots/bayes_gen_fr_div.py --tag _e30k --band 1 --fr-min .1 --fr-max 10 --pdf` | git, recovered | drawn | |
| 15 (31) | `fig12_default_rcc_paper_top` | `claude_plots/fig12_default_rcc.py --paper --top-only` | git, recovered | drawn | |
| 16 (32) | `updated_controller_learning` | `plot_controllers.py` ((a), (b): another random example) | archive (98 MB), git history (note 3) | drawn | layout |
| 17 (33) | `fig_learn_grids` | `claude_plots/fig_learn_grids.py`; its numbers: `claude_plots/td_grids_fwd.py` (`episodes`, `run trained echo`, `extra trained echo`; a GPU) | git, recovered; to compute the numbers again: archive (2 GB) | drawn, both, note 4 | |
| 18 (34) | `fig_learn_holdout_heat` | `claude_plots/fig_learn_holdout_heat.py` | git | drawn | |
| 19 (34) | `learning_dynamics` | `claude_plots/fig_supp_diagnostics_print.py`; its numbers: the same with `--collect`, after `claude_plots/td_tt_griddim.py` (`full 0 1`, then `merge`) for (c); see note 1 | git; to compute the numbers again: archive (15 GB) | drawn, both, note 4 | |
| 20 (35) | `fig_fr_proxy_big3e_final2` | `claude_plots/fig_fr_proxy.py --paper`; the values of its maps in (b): the same with `--example-maps` | git, recovered; to compute the maps again: archive | drawn | |
| 21 (36) | `supp_manifold_light` | `claude_plots/fig_manifold.py`; its numbers: `claude_plots/fig_manifold_data.py`; see note 2 | git; to compute the numbers again: archive (.4 GB) | drawn, both | |
| 22 (38) | `dynamics` | `supplementary_plotter2.py` (`dynamics_panel.svg`) | archive (.6 GB) | drawn, note 4 | |
| 23 (40) | `fig_fr_theory_all_4x4` | `claude_plots/fr_theory_figure.py 4x4` | git, recovered | drawn | |
| 24 (46) | `zscale_theory` | `claude_plots/zscale_theory_fig.py --pdf --final-only` | git, recovered | drawn | |

Figures 9, 10, 12, 14, 15, 17, 18, 19, 20, 21, 23 and 24 come out in their camera-ready form (December 2026), equal to the camera-ready PDFs in
every pixel at 300 dpi with Matplotlib 3.10.0 and its default settings (on a computer with a `matplotlibrc` of its own, put
`MATPLOTLIBRC=/dev/null` before the command); the submitted versions are in the submission's PDF.

1. The submission's Figures 12 (b) and 19 (c), (f) show an older regret (symmetric KL, probabilities clipped at 1e-15). The
   camera-ready ones show the paper's, KL(Joint || Naive). As submitted: Figure 12 (b), `supplementary_plotter2.py` of commit
   `344c29c` (seven bins; now eight); Figure 19, `claude_plots/fig_supp_diagnostics.py --log` (`diagnostics_panel_log.svg`; the
   paper's page was arranged and relabelled by hand). Figure 12 (a) has the submission's lines.
2. Figure 21's own script (2026-11-05) was never saved. The two named here are a recalculation of 2026-12-22: the first one's docstring
   says what is known about the original and how closely it is matched.
3. In neither the repository's files nor its archive:
   * Figures 7 and 16: `controller/{joint,online_net,offline_net}.pkl` (8 MB each). They are in the git history (deleted on 2026-09-20):
     `mkdir -p main/DATA/controller; for n in joint online_net offline_net; do git show 8674f46:main/DATA/controller/$n.pkl > main/DATA/controller/$n.pkl; done`
   * Figure 6 (c): the network of the submitted run (`RL`, 125,000 episodes, about 1,250 tests). `compare_RL.py` draws the archived
     `RL_2` (101 tests). The submitted drawing is in commit `dfe5b65`, `main/REPLICATE_RESULTS/FIGURE_BIN/acc_surface_black2blue_perc.pdf`.
   * Figure 13: the logs of the cluster runs (`rccpermb1k*.jsonl`, `rccclfpermb1k*.jsonl`). They may still be on the ELSC cluster, in
     `cgw/runs/cluster_runs/`. The finished drawing is `figure_bin/fig13_shuffled_routes.pdf`.
4. Drawn with fewer episodes than the scripts' own settings, so that each test took a few minutes at most on 4 CPU cores: the same
   figure with noisier lines. Figure 2: 400 of 500,000 episodes; Figures 3 and 4: 4,000 of 100,000; Figure 11: 300 of 100,000; Figures 12
   and 22: 8,000 of 500,000 (the calibration at C = 1, 2: 3,000); Figure 17: 2 of 24 trajectories per realization; Figure 19: (c) at 4 of
   114 checkpoints, the rest in full. In full, on a CPU, Figures 12, 17, 19 (c) and 22 take hours. Their summary files (`cache/`,
   `training_dynamics/summary_data/grids/`, `training_dynamics/through_training/griddim_full/`) are in neither the repository nor the archive.
5. `compare_RL.py` stops at its line `from utils import tnp`; for this test, that line read `from main.utils import tnp`.

## Figures that redraw from the light bundle alone

Checked on 2026-11-29 in fresh copies of the repository after `light-restore`, with no archive files, no GPU and no
network (the pinned packages, Python 3.12): every script in `main/REPLICATION` and its folders except those in
`trainings/` (264 scripts; the eight `claude_plots/zscale_*.py` came later, see the end of this section) was run from
the repository root without arguments, with `CGW_ROOT` set and `PYTHONPATH` set to the root and `main/REPLICATION`, on
one thread, with an 8 GB address-space limit and 5 minutes, each starting from the same light-restored copy. Each figure
that a script wrote into `main/REPLICATION/figure_bin` was looked at, and compared with the committed figure of that
name where there is one. These 18 drew all their figures in full (the two schematics need no data):

| script (in `main/REPLICATION/`) | writes to `figure_bin/` | time |
|---|---|---|
| `claude_plots/explain_interaction_decay.py` | `explain_interaction_decay.png`, `explain_interaction_decay_median.png` | 4 s |
| `claude_plots/fig2b_fr_panel.py` | `fig2b_fr_panel.pdf`, `fig2b_fr_panel.svg` | 4 s |
| `claude_plots/fig_fr_proxy_training.py` | `fig_fr_proxy_training.png` | 4 s |
| `claude_plots/fig_learn_holdout_heat.py` | `fig_learn_holdout_heat.pdf`, `fig_learn_holdout_heat.png` | 5 s |
| `claude_plots/fig_learn_interaction.py` | `fig_learn_interaction.png` | 4 s |
| `claude_plots/fig_learn_profile.py` | `fig_learn_profile.png` | 4 s |
| `claude_plots/fr_theory_observables.py` | `fr_theory_observables.png` | 4 s |
| `claude_plots/plot_dynamics_interference_cell.py` | `dynamics_interference_cell_1pct_xcorr.png` | 4 s |
| `claude_plots/plot_fig1c_hidden_pr.py` | `fig1c_hidden_pr.png` | 3 s |
| `claude_plots/plot_fig1c_hidden_vs_bayes.py` | `fig1c_hidden_vs_bayes.png` | 4 s |
| `claude_plots/plot_fig1c_measures_jumps.py` | `fig1c_measures_jumps.png` | 4 s |
| `claude_plots/plot_fig1c_pr.py` | `fig1c_participation_ratio.png`, `fig1c_pr_bars.png` | 4 s |
| `claude_plots/plot_fig1c_pr_logit.py` | `fig1c_participation_ratio_logit.png` | 4 s |
| `claude_plots/plot_fig1c_split_movie.py` | `fig1c_movie_split_pairs.gif` | 39 s |
| `claude_plots/plot_fig1c_splitting.py` | `fig1c_splitting.png` | 4 s |
| `compare_sanity_reps.py` | `sanity_default_reps_perf.svg` | 4 s |
| `schematics/generation_schematic.py` | `generation_schematic.svg` | 5 s |
| `schematics/goal_schematic.py` | `goal_schematic.svg`, `evaluate_0.png`, `evaluate_1.png`, `evaluate_2.png` | 26 s |

Two more draw some of their figures in full, then stop at `experimental/fig1c_compression/scan_meta.npz` (cache tier,
not in the archive), which their other figures need. `claude_plots/fig1c_mechanisms.py` draws
`fig1c_readout_merging.png`, `fig1c_entanglement_steps.png` and `fig1c_reevaluation.png` (11 s), but not its
`fig1c_montage_{entanglement,fr}.png`. `claude_plots/fig_minimal_set.py` draws `fig_mechanism_memory.png` and
`fig_mechanism_esn_readout.png` (4 s), but not `fig_minimal_set.png`; with the arguments `memory readout` it draws only
those two and finishes.

These 17, all in `claude_plots/`, finish but draw empty panels, or curves that stop early, because the training-run logs
or caches they plot are not in the light bundle: `bayes_gen_arch_plot.py`, `bayes_gen_controls_plot.py`,
`cluster_runs_plot.py`, `fig13_fresh_generator.py`, `fig13_transfer.py`, `fig_c3_routes.py`, `fig_channel_swap.py`
(its panels a and b are complete), `fig_dream_effect.py`, `fig_fr_proxy_batch.py` (three of its four runs stop early:
their `_b.npz` continuation caches are not in the bundle), `fig_grid_d20_paths.py`, `fig_imagination.py`,
`fig_imagination_fair.py`, `fig_matched_learners.py`, `fig_new_sensor.py`, `fig_nostruct_train.py`,
`fig_route_fr_profile.py` and `td_tt_learnmask.py`. Run after `light-restore` alone, each replaces the committed figure
of the same name with its incomplete one; `git checkout -- main/REPLICATION/figure_bin` puts the committed figures back.
Only the inputs of `td_tt_learnmask.py`, its per-checkpoint caches, are in the archive (`plan` / `fetch`, above). The
others plot run logs and caches that are not stored, which only rerunning their runs brings back, and the committed
`fig_dream_effect.png`, `fig_nostruct_train.png` and `fig_route_fr_profile.png` also draw logs that are not in
`DATA_MANIFEST.tsv` at all. Run one after another, scripts also see what earlier ones wrote: `plot_ablation.py`, at
the top of `main/REPLICATION`, builds `main/DATA/cache/bayes_bounds_ctx2_T30.npy` before it stops, and after it four
more in `claude_plots/` (`fig_order_invariant.py`, `fig13_rcc_arm.py`, `fig_shared_control.py` and `fig_shared_lr.py`)
also finish, with empty panels that replace their committed figures.

The other 227 drew nothing (a script named without a folder is in `claude_plots/`, except `compare_RL.py`,
`compare_RL_state_num.py`, `compare_sanity.py` and `td_analysis.py`, which are at the top of `main/REPLICATION`):
* 148 stopped at a file they could not find. For 144 it is a file of `main/DATA` that the light bundle does not hold:
  weights, logs or caches to fetch from the archive or regenerate (`plan` / `fetch`, above). A script that loads a
  network with `load_env` names the missing `<name>_net.pth`. The other four look outside `main/DATA`:
  `fig_batch_routes.py` and `fig_b1k_status.py` for the cluster runs' `runs` folder in the repository root, which the
  repository does not hold, `compare_RL_state_num.py` for `RL_state_num_reps` next to itself and in the working folder,
  not in `main/DATA`, where `fetch` puts it, and `thesis/FR_vs_acc.py` for a cache that it writes only with its
  `REBUILD_DATA` set to True.
* 29 stopped with another error, on inputs that the light bundle leaves empty or incomplete (a folder with no runs in
  it, say).
* 25 need a command or an argument. `fr_theory.py` and `td_tt_entangled_learning.py` (`<what> [args]`) say so;
  `td_tt_intervene.py`, `td_tt_lesions.py`, `td_tt_memcuts.py` and `td_tt_swaps.py` print their docstrings;
  `rcc_answer_accuracy.py` stops without `--out`; `fig1c_lesion_test.py`, `fig1c_scan_credit.py`, `td_grids_fwd.py`,
  `td_tt_learnmask_grad.py`, `td_tt_mixed_diff0.py`, `td_tt_mixed_diff_deep.py`, `td_tt_order.py` and `td_analysis.py`
  stop at the missing `sys.argv[1]`; and `plot_fig1c_mesh.py`, `plot_matched_params_equal_data.py` (`--draw`),
  `td_tt_neural.py`, `td_time_within.py` and the six `td_entanglement_*.py` finish without doing anything.
* 18 finished without drawing anything by design: helper modules, scripts that only show their figures on screen, and
  scripts that print checks or numbers.
* 4 stopped for other reasons: `fr_theory_figure.py` until the theory caches exist (below), `td_tt_count_var.py` for
  want of a GPU, and `compare_RL.py` and `ongoing_research/event_analysis.py` on their own code (an import that does
  not resolve, and set-up lines left commented out).
* 3 were still computing after 5 minutes: `fr_theory_additions.py`, which with no command builds its caches from
  scratch and then draws; `thesis/bayes_acc.py`, which needs far more than the 8 GB limit (rerun with 14 GB, it was
  still in the first of its three contexts, and its third runs out even of 14 GB); and `compare_sanity.py`, whose Bayes
  observers were in the second of their four contexts. At the third they allocate arrays of 7.45 GiB, at the fourth
  of 74.5 GiB, and the script saves no figure anyway: it only shows them on screen.

The theory figures need no data beyond the light bundle. `python main/REPLICATION/claude_plots/fr_theory.py all --out
main/DATA/experimental/fr_theory` builds them from scratch, with the caches that `fr_theory_figure.py` reads (which also
needs `fr_theory_additions.py data`; until both have run, it stops and says so). That takes far longer than the "~ 12
min (one core, ...)" in its docstring: here `fr_theory.py figure`, which builds the same 14 caches when they are
missing, spent 20 minutes on four of them, which it builds in a single process, and had not finished the fifth 10
minutes later. Most of the later ones run in up to `FR_WORKERS` forked processes (12 unless it is set), whatever the
number of cores. Without `--out` it writes its caches to `./fr_theory_cache`, where `fr_theory_figure.py` does not
look.

The eight `claude_plots/zscale_*.py` came after that check, with the Var(z) runs (`--zscale`): tasks 155-338 of
`trainings/train_bayes_generator.py`, 8,000 episodes each, logged as `runs/bayes_gen/<name>.jsonl` with names
`joint_S<|S|>_d<d_E>_s<seed>_z<arm>` (arm `none`, `env` or `both`; `_zenv20` for the runs with `--z-ref-dim 20`).
These logs are neither in `DATA_MANIFEST.tsv` nor in the light bundle, so only rerunning those tasks brings them
back. `zscale_law.py`, `zscale_progress.py`, `zscale_table.py` and `zscale_tests.py` read them from
`main/DATA/experimental/bayes_gen_zscale` (`--logs DIR` for another folder). Without them, `zscale_law.py` and
`zscale_table.py` find no runs, and `zscale_progress.py` and `zscale_tests.py` write `zscale_progress.png` and
`zscale_tests.png` into `figure_bin` with every panel "not started" (new files: no figure of those names is
committed). `zscale_proxy.py` (about 2 minutes), `zscale_lstsq_check.py` (21 s) and `zscale_goal_only.py` (5 s) need
no data and print numbers; `zscale_bootstrap.py` was still computing after 5 minutes.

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

* Set `CUDA_VISIBLE_DEVICES=""`. Modules that pick their device with `td_tt_intervene._device` fall back to the CPU,
  but some harvests need a GPU all the same: `td_tt_flips` asserts one, and `td_tt_count_var`, `td_tt_count_code` and
  the `td_entanglement_*` runs, among others, ask for a CUDA device by name.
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

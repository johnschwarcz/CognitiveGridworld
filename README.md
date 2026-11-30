# CognitiveGridworld

**CognitiveGridworld** is a stationary POMDP for studying compositional generalization in latent space.
The associated article can be found here https://arxiv.org/abs/2603.27134.

A lightweight implementation of the task alone can be found here https://github.com/johnschwarcz/coggrid, and the
network architecture of the article (Representation Classification Chains) as a package here
https://github.com/johnschwarcz/rcc.

To reproduce the article's data and figures, see [REPRODUCE.md](REPRODUCE.md). The trained weights are not in git: they
are in a private Hugging Face dataset, and access is by request to the author, whose e-mail the arXiv listing above
links.

## Installation

The project needs Python 3.11 or newer; the environment files pin Python 3.12.9 (one figure script,
`main/REPLICATION/claude_plots/fig_more_channels.py`, needs 3.12). To reproduce the environment do:

```sh
   conda create --name CG --file packages.txt
   conda activate CG
```

`packages.txt` is an explicit conda spec for linux-64 (with CUDA 12.1 builds of PyTorch), so this works on Linux only.
`packages.txt` does not include `huggingface_hub`, which `python main/data_tools.py fetch` needs to download data from
the archive ([REPRODUCE.md](REPRODUCE.md)): add it with `pip install huggingface_hub`.

Alternatively, `conda env create -f environment.yml -n CG` creates an environment with the same conda packages (by
version) plus `huggingface_hub` (without `-n` it is named `eureka`, as in the file), and
`pip install -r requirements-core.txt` installs the core packages into a Python 3.11 or 3.12 (numpy 1.26.4 has wheels
only up to Python 3.12). See the Setup section of [REPRODUCE.md](REPRODUCE.md).

## Quick start

The two examples are in `main/` and run as modules from the repository root (`python main/example_no_network.py`
fails with `ModuleNotFoundError: No module named 'main'`):

```sh
   python -m main.example_no_network
   python -m main.example_train_network
```

* `example_no_network` preprocesses and simulates an environment (500 latent variables, one batch of 8,000 episodes)
  with its Bayesian observers only (`mode = None`). It prints nothing (apart from the runtime of a step that takes
  longer than `showtime`, 0.1 min here) and shows four diagnostic figures (`show_plots`: `plt.show()`, nothing is
  saved).
* `example_train_network`, as committed, is a GPU-scale run: it trains a reservoir network of 2,000 units, given the
  true embeddings, in mode `"SANITY"` for 150,000 iterations of 500 episodes on `cuda = 1`, and saves it to
  `main/DATA/sanity/reservoir_ctx_2_2k_net.pth`.

Default values of most tune-able hyperparameters can be found in `main/CognitiveGridworld.py` (the examples pass the
sizes they use: e.g. `state_num` 500 and `step_num` 30, where the defaults are 5000 and 100). A few options of specific
experiments (`allow_repeated_vars`, `readin_shared`, `readin_channels`, `readin_perm`, `z_raw`, `z_full`, `z_attn`,
`z_attn_heads`) take their defaults where they are read, in `main/env/env_generators.py` and `main/model/`.

When initializing a `CognitiveGridworld`, you can pass a dictionary of keyword arguments.  Notable options include:
* `episodes`: number of iterations of a network run (`mode` not `None`), each a batch of `batch_num` episodes; a test
  batch every `checkpoint_every` iterations. Trained if `training=True` (default `False`: every batch is a test).
* `batch_num`: number of episodes simulated in parallel (default 1000).
* `state_num`: size of the State Space (i.e. the number of latent variables).
* `test_states`: the first `test_states` variables (default `state_num // 10`) are held out: test batches, and runs
  with `mode = None`, draw their variables from them only; a training episode has at most one (not as its goal if
  `ctx_num` > 1).
* `obs_num`: dimensionality of the Observation Space.
* `ctx_num`: number of active states per context.
* `realization_num`: number of potential realizations of an active state.
* `step_num`: number of inference steps per episode.
* `hid_dim`: size of the hidden layer used in neural models.
* `learn_embeddings`: whether to learn the embeddings (`True`) or provide the true embeddings (`False`).
* `reservoir`: if `True`, the classifier's LSTM stays at its random initialization (a reservoir); its read-in, read-out
  and initial state are trained.
* `show_plots`: If `True` some useful diagnostic plots will be displayed (`plt.show()`): the network's performance at
  every `plot_every`-th test batch (default 2; i.e. every `checkpoint_every` × `plot_every` iterations), and at the end
  the likelihood, the Bayesian observers' performance and an example trial.
* `save_env` / `load_env`: a name under `main/DATA`; the environment and network are saved to (loaded from)
  `main/DATA/<name>_net.pth`.
* `cuda`: which GPU to utilize for (CUDA‑enabled) training. If CUDA is not available, the code will automatically fall
  back to the CPU (except with `reservoir_fp16` or `reservoir_dedup`, which need a GPU); an index that does not exist
  falls back to `cuda:0`, with a warning.
* `mode` (names are case-sensitive and not checked):
  * `None` (default): no network, only the Bayesian observers, on one batch of `batch_num` episodes;
  * `"SANITY"`: supervised: the classifier learns to match the joint Bayesian observer's belief about the goal
    variable at every step;
  * `"RL"`: the classifier learns from reward, whether its final-step choice for the goal variable is correct;
  * `"oracle"`: the classifier learns the true values of all active variables at every step (cross-entropy), and the
    generator is given those values;
  * `"FF"`: a feed-forward classifier (no recurrence; it reads the episode's mean observation), trained like
    `"SANITY"` on the last step only;
  * `"lazyrich"`: a rate-RNN classifier trained by Langevin gradient flow on the `"SANITY"` target (the same loss,
    raised to the power 1 instead of 0.5), lazy or rich depending on `gamma` (Clark, Bordelon, Zavatone-Veth &
    Pehlevan); only the RNN is trained.

With `learn_embeddings=True` (the default), a generator, which predicts the observations from the classifier's beliefs
(from the true values in `"oracle"`), is trained by self-supervision together with the embeddings in every mode but
`"lazyrich"`, `"SANITY"` included. With `learn_embeddings=False` there is no generator.

## Directory structure

```text
CognitiveGridworld/
├── README.md
├── REPRODUCE.md              ← how to reproduce the article's data and figures (data tiers, the private archive)
├── LICENSE
├── packages.txt              ← Conda environment specification (explicit, linux-64)
├── environment.yml           ← the same conda environment, plus huggingface_hub
├── requirements-core.txt     ← core packages for pip
└── main/
    ├── CognitiveGridworld.py ← top‑level class containing default hyperparameters
    ├── example_no_network.py ← example: the environment and its Bayesian observers
    ├── example_train_network.py ← example: training a network (GPU-scale)
    ├── env/                  ← Preprocessing / generating trials / running Bayesian and network simulations
    ├── env_plotting/         ← plotting helpers
    ├── model/                ← neural networks
    ├── utils.py              ← utility functions
    ├── data_tools.py         ← data tools: manifest, light bundle, archive upload / fetch, traced minimal rebuilds
    ├── DATA_MANIFEST.tsv     ← every file of main/DATA (not in git) with its size and tier
    ├── DATA_MANIFEST.md      ← main/DATA folder by folder
    ├── DATA_light/           ← small figure-level caches, copied into main/DATA by data_tools.py light-restore
    ├── deps/                 ← traced commands (the data they read and write), for data_tools.py plan
    └── REPLICATION/          ← scripts for the article's experiments: training, analyses, figures
        ├── claude_plots/     ← analysis and figure modules, each with a docstring
        ├── figure_bin/       ← rendered figures (PNG, SVG, PDF)
        ├── ongoing_research/ ← exploratory analyses
        ├── schematics/       ← scripts for the task's schematic figures
        ├── thesis/           ← scripts for the thesis figures
        └── trainings/        ← training scripts (train_...py), cluster job files, fr_proxy_runs/
```

## Customization
* ...`_Customization.py` files are located in env/ & model/.
* ...`_Customization.py` files are checked before default functions are run.
* ...`_Customization.py` files are designed for modification to environments, Bayesian observers and neural networks.

## Overview

The repository is organised into several modules. The `main` folder is divided into:

- **`env`** – For generating an environment and its corresponding Bayesian agents.  These files construct the joint likelihood, sample contexts and generate observations.
- **`env_plotting`** – Some helpful visualizations for sanity checking and monitoring performance.
- **`model`** – Network architectures.  The `Model_architecture` class includes a classifier, generator & controller. 
- **`REPLICATION`** – Scripts for replicating experiments from the associated research paper: `trainings/` holds the `train_...py` scripts for training, the scripts at its top level and in `claude_plots/` collect, analyse and visualize data.
- **`data_tools.py`, `DATA_MANIFEST.*`, `DATA_light`, `deps`** – The data (`main/DATA`, not in git): what it holds, the small part kept in git, and how to fetch or rebuild the rest ([REPRODUCE.md](REPRODUCE.md)).
- **`utils.py`** – A small utility file with helper functions used throughout the project.

When you instantiate a `CognitiveGridworld`:
-  The environment is preprocessed
-  The embedding space is generated
-  With `mode = None`, one batch of episodes (contexts, realizations and observations) is generated and the Bayesian agents are run
-  Otherwise the network is built and run for `episodes` iterations, each a new batch of episodes, with a test batch every `checkpoint_every` iterations and, if `show_plots`, diagnostic plots every `checkpoint_every` × `plot_every` iterations.

## License

MIT; see [LICENSE](LICENSE).

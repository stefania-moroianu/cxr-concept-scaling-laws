# AGENTS.md

chexscale is the code for "Concept-Level Scaling Laws for Medical Text-to-Image Generative Models"
(MIDL 2027). It measures and fits how well an SD3.5 model fine-tuned on chest radiographs renders
each radiographic concept as training exposure grows.

## Where things are
- `src/chexscale/core/`: contracts for the tables passed between stages (`artifacts.py`), artifact
  locations (`locations.py`), exact CSV reading and checksums (`io.py`).
- `src/chexscale/observations.py`: seed averaging, from run to checkpoint observations.
- `src/chexscale/analysis/scaling/`: the Richards fit (`models/richards.py`), the multistart
  least-squares engine it runs on (`engine.py`), and the pooled fits from contract tables, one
  curve per format and concept (`pooled.py`).
- `src/chexscale/analysis/select.py`: which checkpoints a fit uses (all; `matched`, those at a
  rung and step every format reached; `train`, all but the held-out rungs), and the published
  concepts.
- `src/chexscale/analysis/heldout.py`: scores of a fit on the held-out rungs: support flags,
  per-cell RMSE and MacroRMSE.
- `src/chexscale/analysis/plotting.py`: figures drawn from a saved fit; recipes (panels, order,
  sizes) in `experiments/midl2027/figures.yaml`.
- `src/chexscale/cli.py`: the `chexscale` command.
- `experiments/midl2027/release/`: maintainer scripts that build the released dataset from
  internal files; users never need them.
- `tests/structure/`: repository checks. `guard.py` blocks credentialed data, cluster paths,
  identity tokens and secrets; `test_imports.py` keeps CPU modules free of GPU stacks.

## Commands (defined in the Makefile; `make help` lists them)
- `make setup-analysis`: CPU environment from `uv.lock` (into the active venv, else `.venv`).
- `make test T=tests/structure/test_paths.py`: one file, test or `-k` expression.
- `make check`: lint, structure checks, all CPU tests. CI runs this.
- `make download`: the dataset `stanfordmimi/cxr-concept-scaling-research-artifacts`, at the
  revision pinned in the Makefile, into `DATA` (default
  `~/data/cxr-concept-scaling-research-artifacts`). Needs approved access on Hugging Face and
  `make hf-login` once.
- `make test T="-m release"`: tests against that download, found through `locations.yaml`.
- `make fit OUT=<folder>`: the pooled Richards fits (`chexscale fit`) of the folder that
  `locations.yaml` lists as `observations`; writes `parameters.csv`, `predictions.csv` and
  `manifest.json` into a new or empty OUT. `CHECKPOINTS=matched` fits the matched checkpoints
  only (Figure C); `CHECKPOINTS=train` fits all but rungs 1, 4 and 7, and also writes the fit's
  scores on them (`heldout.csv`, `cells.csv`, `macro_rmse.csv`).
- `make plot FIT=<fit folder> OUT=<folder>`: the figures in `experiments/midl2027/figures.yaml`
  whose `model` and `checkpoints` are that fit's, drawn from it (`chexscale plot`).
- `make format`: apply ruff fixes and formatting.
- `make lock`: re-resolve `uv.lock` after changing dependencies in `pyproject.toml`.
- `make hooks`: install the git hooks: the repo guard and ruff on commit, and the history guard
  (every pushed file and commit identity) on push.

## Rules the code does not make obvious
- CPU modules (`core`, `metrics`, `evaluation`, `observations`, `analysis`) never import torch,
  diffusers, transformers or `chexscale.{generators,encoders,judges}`, even indirectly.
- A checkpoint's seeds are generation replicates, not training runs. Fits use checkpoint-level
  observations (seeds averaged, `n_seeds` kept). Never count seeds as independent points.
- A change that moves a published number needs the maintainer's sign-off.
- In a held-out fit, rungs 1, 4 and 7 never enter the fit; only its predictions are scored on
  them. MacroRMSE covers the published 9 concepts unless a caller names others.
- Plotting reads a saved fit and never refits. Plot tests compare the plot inputs and the drawn
  artists (found by gid), never pixels.
- No absolute paths. Code names artifacts by ID; the untracked `locations.yaml` (template:
  `locations.example.yaml`) maps IDs to local paths. Other paths come in as arguments.

## Data that must never be committed
Images, report or prompt text, per-image labels, embeddings or predictions, cohort ID lists, and
anything keyed by `dicom_id`. MIMIC-CXR and CheXpert are credentialed; the ID lists are shared only
on request. Cluster usernames, accounts, host and site names and absolute machine paths are never
committed either, in files or file names.

The guard (`tests/structure/guard.py`) runs on commit, on push (every pushed file and commit, so a
file committed and then deleted is still caught) and in CI. Tables, arrays, weights, images,
PDFs, archives, binaries and symlinks are blocked unless `tests/structure/allowed_files.txt` lists
the path with its sha256. Private names are matched from `~/.config/chexscale/guard_tokens.txt` (or
`$CHEXSCALE_GUARD_TOKENS`), which is never in git; without it the guard skips that rule and CI
checks it. Commits must use a GitHub noreply address
(`git config user.email <id>+<user>@users.noreply.github.com`). The guard blocks the common cases
but does not replace care. Never bypass it (`--no-verify`, allow-list entries, weakened patterns)
without the maintainer.

## Environments
Do not install torch or other GPU stacks into the CPU analysis environment. `make setup-analysis`,
`make lock` and `make download` need internet.

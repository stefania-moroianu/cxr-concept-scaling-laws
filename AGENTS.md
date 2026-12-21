# AGENTS.md

chexscale is the code for "Concept-Level Scaling Laws for Medical Text-to-Image Generative
Models". It measures and fits how well an SD3.5 model fine-tuned on chest radiographs renders each
radiographic concept as training exposure grows.

## Where things are
- `src/chexscale/core/`: contracts for the tables passed between stages (`artifacts.py`), artifact
  locations (`locations.py`), exact CSV reading and checksums (`io.py`).
- `src/chexscale/observations.py`: seed averaging, from run to checkpoint observations.
- `src/chexscale/analysis/scaling/`: the Richards fit (`models/richards.py`), its extension in U
  (`models/richards_extension.py`), the KID power law (`models/power_law.py`), the coverage
  Richards curve with floor 0 (`models/coverage.py`) and the Vendi sigmoid with its linear
  comparator (`models/vendi.py`); the multistart least-squares engine they run on (`engine.py`);
  and their fits from contract tables, one curve per format and concept (`pooled.py`,
  `extension.py`), and for KID, coverage and the Vendi ratio per encoder and image group too
  (`distributional.py`).
- `src/chexscale/analysis/select.py`: which checkpoints a fit uses (all; `matched`, those at a
  rung and step every format reached; `train`, all but the held-out rungs), and the published
  concepts.
- `src/chexscale/analysis/heldout.py`: scores of a fit on the held-out rungs: support flags,
  per-cell RMSE and MacroRMSE.
- `src/chexscale/analysis/plotting/`: figures drawn from a saved fit, one module per fit model
  (`pooled.py`: Figures A and C; `extension.py`: the held-out extension figure; `allfits.py`: the
  KID, coverage and Vendi all-fits figures) on what they share (`common.py`); recipes (panels,
  order, sizes) in `experiments/midl2027/figures.yaml`, read by `recipes.py`. `metrics.py`: the
  metrics figure, drawn from four fits (`chexscale plot-metrics`, recipe in
  `experiments/midl2027/metrics.yaml`).
- `src/chexscale/cli.py`: the `chexscale` command.
- `docs/reproduce.md`: the steps from download to the paper's fits and figures, with every option
  and output of `make fit`, `make plot` and `make plot-metrics`.
- `docs/tables.md`: every column of the tables chexscale reads and writes.
- `experiments/midl2027/release/`: maintainer scripts that build the released dataset from
  internal files; users never need them.
- `tests/structure/`: repository checks. `guard.py` blocks credentialed data, cluster paths,
  identity tokens and secrets; `test_imports.py` keeps chexscale free of GPU stacks;
  `test_instructions.py` checks that every path, make target and variable, and `chexscale`
  subcommand and model named in the AGENTS.md files, README.md and `docs/` exists;
  `test_tables_doc.py` checks that `docs/tables.md` describes every column of every contract.

## Commands (defined in the Makefile; `make help` lists them)
- `make setup-analysis`: CPU environment from `uv.lock` (into the active venv, else `.venv`).
- `make test T=tests/structure/test_paths.py`: one file, test or `-k` expression.
- `make check`: lint, structure checks, all CPU tests. CI runs this.
- `make download`: the dataset `stanfordmimi/cxr-concept-scaling-research-artifacts`, at the
  revision pinned in the Makefile, into `DATA` (default
  `~/data/cxr-concept-scaling-research-artifacts`). Needs approved access on Hugging Face and
  `make hf-login` once.
- `make test T="-m release"`: tests against that download, found through `locations.yaml`
  (about 4 minutes).
  `make release-check` runs only the one that checks every downloaded file against the dataset's
  MANIFESTs.
- `make fit OUT=<folder>` and `make plot FIT=<fit folder> OUT=<folder>`: the fits (`chexscale
  fit`) and figures (`chexscale plot`); `make plot-metrics` draws the metrics figure from four
  fits; options and outputs in `docs/reproduce.md`.
- `make format`: apply ruff fixes and formatting.
- `make lock`: re-resolve `uv.lock` after changing dependencies in `pyproject.toml`.
- `make hooks`: install the git hooks: the repo guard and ruff on commit, and the history guard
  (every pushed file and commit identity) on push.

## Rules the code does not make obvious
- chexscale never imports torch, diffusers or transformers, even indirectly.
- A checkpoint's seeds are generation replicates, not training runs. Fits use checkpoint-level
  observations (seeds averaged, `n_seeds` kept). Never count seeds as independent points.
- A change that moves a published number needs the maintainer's sign-off.
- Read `src/chexscale/analysis/AGENTS.md` before changing the fits or figures: it has their rules.
- No absolute paths. Code names artifacts by ID; the untracked `locations.yaml` (template:
  `locations.example.yaml`) maps IDs to local paths. Other paths come in as arguments.

## Data that must never be committed
Images, report or prompt text, per-image labels, embeddings or predictions, cohort ID lists, and
anything keyed by `dicom_id`: MIMIC-CXR and CheXpert are credentialed. Cluster usernames,
accounts, host and site names and absolute machine paths are never committed either, in files or
file names.

The guard (`tests/structure/guard.py`) runs on commit, on push and in CI. Tables, arrays, weights,
images, PDFs, archives, binaries and symlinks are blocked unless `tests/structure/allowed_files.txt`
lists the path with its sha256. Commits must use a GitHub noreply address
(`git config user.email <id>+<user>@users.noreply.github.com`). The guard blocks the common cases
but does not replace care. Never bypass it (`--no-verify`, allow-list entries, weakened patterns)
without the maintainer.

## Environments
`make setup-analysis`, `make lock` and `make download` need internet.

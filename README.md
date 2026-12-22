# Concept-Level Scaling Laws For Medical Text-to-Image Generative Models

[![Project website](https://img.shields.io/badge/-WEBSITE-1f6feb?style=for-the-badge&logo=githubpages&logoColor=white&logoSize=auto&labelColor=555)](https://stanfordmimi.github.io/cxr-concept-scaling/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.32625-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.32625)
[![Models on Hugging Face](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-md.svg)](https://huggingface.co/collections/stanfordmimi/cxr-concept-scaling-laws)

The paper asks how a text-to-image model's rendering of each radiographic finding improves with
training data. We fine-tuned Stable Diffusion 3.5 Medium on nested subsets of 384,476 chest
radiographs. There are 11 subsets ("rungs"), each half the size of the one before. Each run was
prompted either with the report's impression or with its finding labels. Every checkpoint is
scored for each finding, by a panel of three classifiers and by distribution metrics in two
embeddings. Scaling curves then model each score against how often the finding's training images
were shown.

## Three levels of use

| level | you can | you need | compute |
|---|---|---|---|
| **Shallow** | refit the paper's scaling curves, try other checkpoint selections or curve models, redraw the figures | the research-artifacts dataset | a laptop CPU, minutes |
| **Medium** | generate radiographs with the released generators and score them with the released judge panel | the model repositories as well, and approved access to MIMIC-CXR, CheXpert and SRRG for the real test images | a GPU for generation and embedding; a CPU for the rest |
| **Deep** | rebuild the study from the raw datasets and retrain the generators | the full datasets | a GPU cluster |

Each level starts from what the deeper levels release. The shallow level fits the released
observations, and the medium level uses the released models. Go only as deep as your question
needs. To start at the shallow level, see [docs/reproduce.md](docs/reproduce.md).

## Released data and models

| Hugging Face repository | contents | licence |
|---|---|---|
| [research-artifacts](https://huggingface.co/datasets/stanfordmimi/cxr-concept-scaling-research-artifacts) | per-checkpoint observations, training exposure, real-image references, and the paper's fits as they were run | CC BY 4.0 |
| [generators](https://huggingface.co/stanfordmimi/cxr-concept-scaling-generators) | 24 fine-tuned SD3.5 Medium checkpoints, covering every rung and both prompt formats | Stability AI Community License |
| [judge-panel](https://huggingface.co/stanfordmimi/cxr-concept-scaling-judge-panel) | 165 finding classifiers: 55 findings, each with 3 image encoders | non-commercial research terms |

Access requests are reviewed by hand. Nothing here is for clinical use.

## How the code is organized

- **Contracts between stages.** Every table a stage reads or writes has a declared contract
  (`src/chexscale/core/artifacts.py`), checked on every read and write. `docs/tables.md` describes
  every column.
- **Data by ID, not by path.** Code names datasets by ID. An untracked `locations.yaml` maps each
  ID to a folder on your machine, so no path is hard-coded.
- **Fit once, plot from the saved fit.** Figures are drawn from fit folders, never refitted. Their
  panels, order and sizes are recipes in `experiments/midl2027/`.
- **Light analysis.** The analysis code never imports torch or any model library, so it runs on any
  CPU.
- **One place for commands.** The Makefile defines every command, and `make help` lists them.

```text
src/chexscale/
├── core/             table contracts, data locations, exact CSV reading and checksums
├── observations.py   from per-seed to per-checkpoint observations
├── analysis/
│   ├── scaling/      the curve models and the least-squares engine they share
│   ├── select.py     which checkpoints and concepts a fit uses
│   ├── heldout.py    scores on held-out rungs
│   └── plotting/     figures drawn from saved fits
└── cli.py            the command-line interface
experiments/midl2027/ figure recipes for the paper
docs/                 how to reproduce the paper, and every table column
tests/                unit tests, release tests against the dataset, repository checks
```

## Reproducibility

- **Pinned inputs.** `uv.lock` pins the analysis environment. The Makefile pins the dataset
  revision the tests were verified against.
- **Checked downloads.** `make release-check` checks the size and sha256 of every downloaded file
  against the dataset's manifests.
- **The paper's numbers as tests.** The release tests (`make test T="-m release"`) refit the
  paper's curves from the released observations. They compare the results with the fits behind
  the paper, which the dataset keeps as they were run.
- **Provenance on every output.** Each fit and figure writes a manifest of its settings, the git
  commit, package versions and the sha256 of its inputs.
- **Continuous checks.** CI runs `make check` on Python 3.12 and 3.13. It also runs the CPU tests
  on the oldest supported dependencies.
- **No credentialed data.** A guard blocks images, report text, patient identifiers and machine
  paths on every commit, push and CI run.
- **Ready for coding agents.** `AGENTS.md` maps the code for coding agents. A test checks that
  every file, command and option it names exists.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
make setup-analysis   # CPU environment from uv.lock (into the active venv, else .venv)
make check            # lint, repository checks, all CPU tests
make help             # every target
```

## Licence

The code is MIT-licensed (`LICENSE`). The data and models carry their own Hugging Face
repository's licence, listed above.

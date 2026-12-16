# cxr-concept-scaling-laws
Codebase For "Concept-Level Scaling Laws For Medical Text-to-Image Generative Models"

> **Status: under construction.** Only the pooled Richards fits below can be reproduced so far.

## Development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 or newer.

```bash
make setup-analysis   # CPU environment from uv.lock (into the active venv, else .venv)
make check            # lint, repository checks, all CPU tests
make help             # every target
```

## Reproduce the Richards fits

`make fit` fits the 20 pooled Richards curves (10 concepts × 2 conditioning formats) to the
released observation tables; the release tests compare them with the historical fits. `make plot`
draws the paper's Figures A and C from them. Set up the environment first (above).

1. Request access to the dataset
   [stanfordmimi/cxr-concept-scaling-research-artifacts](https://huggingface.co/datasets/stanfordmimi/cxr-concept-scaling-research-artifacts)
   on Hugging Face (requests are reviewed by hand). Once approved, log in with the same account:

   ```bash
   make hf-login
   ```

2. Download the dataset revision the tests were verified against (pinned in the Makefile) to
   `~/data/cxr-concept-scaling-research-artifacts`:

   ```bash
   make download
   ```

   For another folder, run `make download DATA=<folder>` and change that prefix in every path of
   `locations.yaml` (next step).

3. Tell the code where the data is. The untracked `locations.yaml` maps artifact IDs to folders:

   ```bash
   cp locations.example.yaml locations.yaml
   ```

4. Run the release tests. All should pass; a failure that names `locations.yaml` means it lacks an
   entry.

   ```bash
   make test T="-m release"
   ```

5. Write the fits to a new or empty folder: `parameters.csv` (one curve per concept and format,
   and where it reaches the real-image AUROC), `predictions.csv` (the curve at each observation)
   and `manifest.json` (inputs, settings, versions). It fits the folder `locations.yaml` lists as
   `observations`, and refuses files that differ from that folder's `MANIFEST.yaml`.

   ```bash
   make fit OUT=<folder>
   ```

   Figure C compares the formats on the checkpoints both reached (the keyword runs stopped
   earlier). Fit those into another folder:

   ```bash
   make fit CHECKPOINTS=matched OUT=<folder>
   ```

   To score a fit on rungs it never saw, fit all but rungs 1, 4 and 7 into another folder. Besides
   the files above it writes `heldout.csv` (the curve at each held-out observation, and whether
   that observation lies within the fitted ones' range of U, range of P and joint hull),
   `cells.csv` (RMSE per format, concept and held-out rung) and `macro_rmse.csv` (per format, the
   root mean square of the cell RMSEs over the 9 published concepts).

   ```bash
   make fit CHECKPOINTS=train OUT=<folder>
   ```

6. Draw the figures of a fit into another new or empty folder: Figure A from the fit of all
   checkpoints, Figure C from the matched one. Each figure gets `<figure>.png`, `<figure>.pdf` and
   `<figure>.json` (inputs, recipe, font, versions). The panels, order and sizes are in
   `experiments/midl2027/figures.yaml`. The paper used the Nimbus Roman font; without it, text
   widths differ slightly.

   ```bash
   make plot FIT=<fit folder> OUT=<folder>
   ```

# Reproduce the fits and figures

`make fit` fits the 20 pooled Richards curves (10 concepts × 2 conditioning formats) to the
released observation tables; the release tests compare them with the historical fits. `make plot`
draws the paper's figures from them. Everything here runs on a CPU, in the environment
`make setup-analysis` builds.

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
   entry. They take about 4 minutes. One of them compares every downloaded file with the
   dataset's MANIFESTs; `make release-check` runs only that one.

   ```bash
   make test T="-m release"
   ```

5. Write the fits to a new or empty folder: `parameters.csv` (one curve per concept and format,
   and where it reaches the real-image AUROC), `predictions.csv` (the curve at each observation)
   and `manifest.json` (inputs, settings, versions). It fits the folder `locations.yaml` lists as
   `observations`, and refuses files that differ from that folder's `MANIFEST.yaml`. Every
   column of these tables, and of the observations, is described in `docs/tables.md`.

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

   The extension lets each curve's plateau, steepness and inflection change with the concept's
   number of unique positive training images, U. Fit and score it the same way, then compare the
   two `macro_rmse.csv`. Its `parameters.csv` gives each curve's natural parameters at U_ref, the
   geometric mean of the training rungs' U.

   ```bash
   make fit MODEL=richards_extension CHECKPOINTS=train OUT=<folder>
   ```

   `MODEL=kid_power_law` fits the KID of BioViL-T embeddings, separately for the positive and
   negative images of each concept (`group`): a power law of exposure whose floor, amplitude and
   exponent change with U, and a benchmark that does not depend on U. Both are in one folder
   (`model` column), with each series' Huber threshold in `thresholds.csv`, and every table names
   the embeddings' `encoder`. The fit takes about 3 minutes.

   ```bash
   make fit MODEL=kid_power_law CHECKPOINTS=train OUT=<folder>
   ```

   `MODEL=coverage_richards` fits the coverage of BioViL-T embeddings the same way, per concept,
   format and group: a Richards curve of exposure that rises from 0 to a plateau, with plateau,
   steepness and inflection that change with U, and a comparator that does not depend on U. Its
   `parameters.csv` marks plateaus moved onto 0 or 1 (`snapped`) and fits rerun from a second
   start (`retry`). The fit takes a few seconds.

   ```bash
   make fit MODEL=coverage_richards CHECKPOINTS=train OUT=<folder>
   ```

   `MODEL=vendi_sigmoid` fits the Vendi ratio (synthetic over real images' Vendi score) of
   BioViL-T and of CheXzero embeddings the same way, per encoder, concept, format and group: a
   logistic curve of exposure from a floor to a plateau, with amplitude, steepness and inflection
   that change with U, and a comparator linear in log10 exposure, log10 U and their product. In
   `parameters.csv` each model's row leaves the other's coefficients empty. The fit takes a few
   seconds.

   ```bash
   make fit MODEL=vendi_sigmoid CHECKPOINTS=train OUT=<folder>
   ```

6. Draw the figures of a fit into another new or empty folder: Figure A from the fit of all
   checkpoints, Figure C from the matched one, and the extension's predictions for the held-out
   rungs from its fit on the training rungs. From each KID, coverage and Vendi fit on the training
   rungs it draws one figure per encoder, format and image group with every checkpoint and the
   curve at each rung's U: solid over the fitted rungs, dashed over the held-out ones, and dotted
   beyond them. Each figure gets `<figure>.png`, `<figure>.pdf` and `<figure>.json` (inputs,
   recipe, font, versions). The panels, order and sizes are in `experiments/midl2027/figures.yaml`.
   The paper used the Nimbus Roman font; without it, text widths differ slightly.

   ```bash
   make plot FIT=<fit folder> OUT=<folder>
   ```

7. Draw the metrics figure (Cardiomegaly's judge-panel AUROC, KID, coverage and Vendi ratio in
   one figure) from four fits on the training rungs: richards_extension, kid_power_law,
   coverage_richards and vendi_sigmoid, made from the same observations. A vertical line marks
   the smallest exposure at which an AUROC curve reaches the real AUROC. Its recipe is in
   `experiments/midl2027/metrics.yaml`.

   ```bash
   make plot-metrics AUROC=<folder> KID=<folder> COVERAGE=<folder> VENDI=<folder> OUT=<folder>
   ```

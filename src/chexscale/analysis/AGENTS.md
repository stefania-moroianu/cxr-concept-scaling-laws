# AGENTS.md: analysis

Rules for the fits and figures, on top of the root `AGENTS.md`.

- A scaling model is one file in `scaling/models/`: its curve, starts, `Settings` and the fit of
  one series. `scaling/engine.py` is shared by every model; model logic stays out of it. Fits from
  contract tables are in `scaling/pooled.py`, `scaling/extension.py` and
  `scaling/distributional.py`. A new table is a contract in `src/chexscale/core/artifacts.py`,
  described in `docs/tables.md`; `src/chexscale/cli.py` names each model `chexscale fit` runs.
- Fits are deterministic: fixed starts, observations in a fixed order, no random numbers.
- In a held-out fit, rungs 1, 4 and 7 never enter the fit; only its predictions are scored on
  them. MacroRMSE covers the published 9 concepts unless a caller names others.
- The extension's U_ref belongs to the concept, not the curve: the geometric mean of the fitted
  rungs' U, one value per rung, shared by both formats.
- Values pinned in tests, and the release tests' tolerances (measured across platforms), change
  only with the maintainer's sign-off, never to make a test pass.
- Plotting reads a saved fit and never refits. A figure is a recipe in
  `experiments/midl2027/figures.yaml`, drawn by the `plotting/` module of its fit's model
  (`TABLES`, `panels`, `draw`). Plot tests compare the plot inputs and the drawn artists (found by
  gid), never pixels.

# Tables

The CSV tables chexscale reads and writes, column by column. Each table has a contract in
`src/chexscale/core/artifacts.py`, checked whenever the table is read or written, and a test
keeps this page listing the same columns. Below, x = log10 P, z = log10(U / U_ref) and
expit(t) = 1 / (1 + exp(-t)). The docstrings of the model files in
`src/chexscale/analysis/scaling/models/` say more about each curve.

## Columns several tables share

- `checkpoint_id`: a training checkpoint, `<run>/step_<step>`.
- `concept`: one of the 10 fitted concepts, such as `cardiomegaly`. The paper reports 9: all but
  `lung_collapse`.
- `format`: how the training captions were written, `impression` or `keyword`.
- `metric`: `auroc_panel` (the judge panel's AUROC), `kid`, `coverage` or `vendi_ratio` (the
  synthetic images' Vendi score over the real images'); in `reference` also `vendi`, the real
  images' Vendi score.
- `encoder`: the representation a metric is computed in: `panel` for the judge panel's AUROC, and
  `biovilt` or `chexzero` embeddings for the others.
- `group`: the images a metric covers: `all` for the AUROC, and `pos` or `neg` (the images with or
  without the concept) for the others.
- `model`: which of a fit's two models the row belongs to: `extension` or `benchmark` (KID),
  `extension` or `comparator` (coverage), `sigmoid` or `linear` (Vendi).
- `rung`: the training subset, from 0 (the largest) to 10 (the smallest), each about half the
  size of the one before.
- `U`: the number of unique training images with the concept in the rung's subset.
- `P`: how often those images were presented up to the checkpoint, round(U × epoch).
- `value`: the observed value of the metric.
- `fitted`: the curve's value at the observation.
- `n_obs`: the number of observations a curve was fitted to.
- `x_min`, `x_max`: the range of x over those observations.
- `U_ref`: the concept's centre: the geometric mean of the fitted rungs' U, one value per rung,
  shared by both formats.
- `z_lo`, `z_hi`: the range of z over the fitted rungs.
- `branch`: the form of the curve that was selected: `interior` (every coefficient free) or one
  with a coefficient fixed at a limit, named in each table.
- `n_free`: the number of coefficients the selected form depends on.
- `non_estimable`: the coefficients the selected form leaves undefined, separated by `;`. Their
  columns are empty.
- `objective`: the minimised loss, the sum of the Huber losses of the residuals.
- `rmse`: the root mean square of the residuals of the fitted observations.
- `delta`: the series' Huber threshold, from `thresholds`.
- `status`, `nfev`: the status and number of function evaluations scipy's `least_squares`
  reported for the selected fit.
- `retry`: why the fit was rerun from its retry start; empty if it was not.
- `bound_flags`: the coefficients at or near a bound, as `<name>_lower` or `<name>_upper`,
  separated by `;`.
- `selected_start`: the index of the start whose fit was selected.
- `n_valid_starts`: the number of starts whose fit ended with finite values.
- `reference`, `reference_ci_lo`, `reference_ci_hi`: the concept's real-image value and its
  interval, from `reference`.

## The released observations

The dataset's `observations` folder.

### run_observations

`run_observations.csv`: one row per generation seed of a checkpoint, metric and concept.

Columns: `checkpoint_id`, `seed`, `concept`, `metric`, `encoder`, `group`, `value`.

- `seed`: the generation seed. Seeds are replicates of one checkpoint, not training runs.

### checkpoint_observations

`checkpoint_observations.csv`: the mean over a checkpoint's seeds, which the fits use.

Columns: `checkpoint_id`, `concept`, `metric`, `encoder`, `group`, `value`, `value_sd`,
`value_min`, `value_max`, `n_seeds`.

- `value_sd`: the standard deviation over the seeds (ddof 1); empty with one seed.
- `value_min`, `value_max`: the lowest and highest seed's value.
- `n_seeds`: the number of seeds.

### exposure

`exposure.csv`: the training exposure of each concept at each checkpoint.

Columns: `checkpoint_id`, `concept`, `format`, `rung`, `step`, `U`, `epoch`, `P`.

- `step`: the training step of the checkpoint.
- `epoch`: the passes over the rung's subset up to that step.

### reference

`reference.csv`: per concept, the real-image value its synthetic curves are compared with.

Columns: `concept`, `metric`, `encoder`, `group`, `value`, `ci_lo`, `ci_hi`.

- `value`: the panel AUROC on the real test images; the median of real-vs-real draws for KID and
  coverage; the real images' Vendi score for `vendi`.
- `ci_lo`, `ci_hi`: the interval: the bootstrap CI of the panel AUROC, the 2.5th and 97.5th
  percentiles of the real-vs-real draws for KID and coverage, and none for `vendi`.

## Fits

The tables `chexscale fit` writes. `heldout.csv`, `cells.csv` and `macro_rmse.csv` come only
from fits on the training rungs (`--checkpoints train`).

### richards_parameters

`parameters.csv` of `--model richards_pooled`: one curve per format and concept,
mu = 0.5 + (H - 0.5) [1 + nu exp(-k (x - x0))]^(-1/nu).

Columns: `format`, `concept`, `n_obs`, `x_min`, `x_max`, `H`, `k`, `x0`, `nu`, `objective`,
`rmse`, `r2`, `bound_flags`, `selected_start`, `n_valid_starts`, `reference`, `reference_ci_lo`,
`reference_ci_hi`, `crossing_status`, `x_cross`.

- `H`, `k`, `x0`, `nu`: the plateau, the steepness per decade of P, the inflection point and the
  asymmetry (1 for a logistic curve).
- `r2`: the R² of the fitted values.
- `crossing_status`: where the curve reaches `reference`: `within_support`,
  `extrapolated_below_support` or `extrapolated_above_support` of [x_min, x_max];
  `no_finite_crossing_reference_ge_H` if it never does; `reference_unavailable`,
  `reference_at_or_below_lower_asymptote` or `inversion_failed` if no crossing is computed.
  `|reconstruction_mismatch` is appended if the curve at x_cross misses the reference by more than
  the tolerance.
- `x_cross`: x at that crossing; empty if there is none.

### extension_parameters

`parameters.csv` of `--model richards_extension`: one curve per format and concept,
mu = 0.5 + (H(U) - 0.5) [1 + nu exp(-k(U) (x - x0(U)))]^(-1/nu), with
H(U) = 0.5 + 0.5 expit(h + beta_H z), k(U) = k_ref exp(beta_k z) and x0(U) = a + beta_x z.

Columns: `format`, `concept`, `n_obs`, `x_min`, `x_max`, `U_ref`, `z_lo`, `z_hi`, `branch`,
`H_ref`, `h`, `k_ref`, `a`, `nu`, `beta_H`, `beta_k`, `beta_x`, `objective`, `rmse`, `saturated`,
`bound_flags`, `selected_start`, `n_valid_starts`, `reference`, `reference_ci_lo`,
`reference_ci_hi`.

- `branch`: `interior`, or `ceiling` where the plateau is 1 at every U (then `h` and `beta_H` are
  empty).
- `H_ref`: the plateau at U_ref.
- `h`, `beta_H`: the intercept and slope in z of logit(2 H(U) - 1).
- `k_ref`, `beta_k`: the steepness at U_ref, and the slope of ln k in z.
- `a`, `beta_x`: the inflection point at U_ref, and its slope in z.
- `nu`: the asymmetry.
- `saturated`: the plateau is 1 to within 1.4e-11 at an end of [z_lo, z_hi], so `h` and `beta_H`
  are not determined.

### power_law_parameters

`parameters.csv` of `--model kid_power_law`: per encoder, format, concept and group, the extension
mu = F(U) + A(U) P^(-alpha(U)), with F(U) = F_ref exp(beta_F z), A(U) = A_ref exp(beta_A z) and
alpha(U) = alpha_ref exp(beta_alpha z), and the benchmark, the same curve with every beta 0.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `n_obs`, `x_min`, `x_max`, `U_ref`,
`z_lo`, `z_hi`, `branch`, `n_free`, `F_ref`, `A_ref`, `alpha_ref`, `beta_F`, `beta_A`,
`beta_alpha`, `non_estimable`, `delta`, `objective`, `rmse`, `status`, `nfev`, `selected_start`,
`n_valid_starts`, `reference`, `reference_ci_lo`, `reference_ci_hi`.

- `branch`: `interior`, `zero_floor` (F_ref = 0), `zero_amplitude` (A_ref = 0) or `zero_both`.
- `F_ref`, `A_ref`, `alpha_ref`: the floor, amplitude and exponent at U_ref.
- `beta_F`, `beta_A`, `beta_alpha`: the slopes in z of their logarithms.

### coverage_parameters

`parameters.csv` of `--model coverage_richards`: per encoder, format, concept and group, the
extension mu = H(U) [1 + nu exp(-k(U) (x - x0(U)))]^(-1/nu), with
H(U) = expit(logit H_ref + beta_H z), k(U) = k_ref exp(beta_k z) and x0(U) = a + beta_x z, and the
comparator, the same curve with every beta 0.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `n_obs`, `x_min`, `x_max`, `U_ref`,
`z_lo`, `z_hi`, `branch`, `n_free`, `H_ref`, `k_ref`, `a`, `nu`, `beta_H`, `beta_k`, `beta_x`,
`non_estimable`, `delta`, `objective`, `rmse`, `status`, `nfev`, `snapped`, `retry`,
`unresolved`, `reference`, `reference_ci_lo`, `reference_ci_hi`.

- `branch`: `interior`, `ceiling` (H_ref = 1) or `zero` (H_ref = 0: the curve is 0).
- `H_ref`, `k_ref`, `a`, `nu`: the plateau, steepness and inflection point at U_ref, and the
  asymmetry.
- `beta_H`, `beta_k`, `beta_x`: the slopes in z of logit H, ln k and x0.
- `snapped`: H_ref was moved onto 0 or 1 after the fit.
- `unresolved`: the extension's objective still exceeds the comparator's after the retry.

`delta` is empty, and `objective` 0, where every training value is 0 and nothing was fitted.

### vendi_parameters

`parameters.csv` of `--model vendi_sigmoid`: per encoder, format, concept and group, the sigmoid
mu = L + G(U) expit(k(U) (x - x0(U))), with G(U) = G_ref exp(beta_H z), k(U) = k_ref exp(beta_k z)
and x0(U) = a + beta_x z, and the linear comparator mu = aL + bL xL + cL z + dL xL z, with
xL = log10 P - log10 P_ref. Each model's row leaves the other's coefficients empty.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `n_obs`, `x_min`, `x_max`, `U_ref`,
`z_lo`, `z_hi`, `P_ref`, `branch`, `n_free`, `L`, `G_ref`, `k_ref`, `a`, `beta_H`, `beta_k`,
`beta_x`, `aL`, `bL`, `cL`, `dL`, `non_estimable`, `delta`, `objective`, `rmse`, `status`, `nfev`,
`retry`, `reference`, `reference_ci_lo`, `reference_ci_hi`.

- `P_ref`: the geometric mean of the series' fitted P.
- `branch`: `interior`, or for the sigmoid `flat` (G_ref = 0: the curve is the constant L).
- `L`: the floor.
- `G_ref`, `k_ref`, `a`: the amplitude, steepness and inflection point at U_ref.
- `beta_H`, `beta_k`, `beta_x`: the slopes in z of ln G, ln k and x0.
- `aL`, `bL`, `cL`, `dL`: the linear comparator's coefficients.

`reference` is 1, the real images' own ratio.

### thresholds

`thresholds.csv` of the KID, coverage and Vendi fits: the Huber threshold of each encoder, format,
concept and group, delta = 1.345 s.

Columns: `encoder`, `format`, `concept`, `group`, `n_obs`, `s`, `rule`, `delta`.

- `s`: the scale of the residuals of a preliminary least-squares fit.
- `rule`: how `s` was estimated: `MAD`, else `IQR` if the MAD is 0, else `RMS`; `none` where
  nothing was fitted (`s` and `delta` empty).

### predictions

`predictions.csv` of the pooled and extension fits: the curve at each fitted observation.

Columns: `format`, `concept`, `checkpoint_id`, `rung`, `U`, `P`, `value`, `fitted`.

### heldout

`heldout.csv` of the pooled and extension fits: the curve at each observation of the held-out
rungs.

Columns: `format`, `concept`, `checkpoint_id`, `rung`, `U`, `P`, `value`, `fitted`,
`in_U_range`, `in_P_range`, `in_joint_hull`.

- `in_U_range`, `in_P_range`: the observation lies within the range of log10 U, or of log10 P,
  of the fitted observations of its format and concept.
- `in_joint_hull`: it lies in the convex hull of their (log10 U, log10 P).

### cells

`cells.csv` of the pooled and extension fits: the held-out error of each format, concept and
held-out rung.

Columns: `format`, `concept`, `rung`, `n`, `rmse`.

- `n`: the number of held-out observations.
- `rmse`: their root mean square error.

### macro_rmse

`macro_rmse.csv` of the pooled and extension fits: per format, the root mean square of the cell
RMSEs over the published concepts and the held-out rungs.

Columns: `format`, `n_cells`, `macro_rmse`.

- `n_cells`: the number of cells.
- `macro_rmse`: the root mean square of their RMSEs.

### distributional_predictions

`predictions.csv` of the KID, coverage and Vendi fits, as `predictions` with `encoder`, `group`
and `model`.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `checkpoint_id`, `rung`, `U`, `P`,
`value`, `fitted`.

### distributional_heldout

`heldout.csv` of the KID, coverage and Vendi fits, as `heldout` with `encoder`, `group` and
`model`.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `checkpoint_id`, `rung`, `U`, `P`,
`value`, `fitted`, `in_U_range`, `in_P_range`, `in_joint_hull`.

### distributional_cells

`cells.csv` of the KID, coverage and Vendi fits, as `cells` with `encoder`, `group` and `model`.

Columns: `encoder`, `format`, `concept`, `group`, `model`, `rung`, `n`, `rmse`.

### distributional_macro_rmse

`macro_rmse.csv` of the KID, coverage and Vendi fits, as `macro_rmse` with `encoder`, `group` and
`model`.

Columns: `encoder`, `format`, `group`, `model`, `n_cells`, `macro_rmse`.

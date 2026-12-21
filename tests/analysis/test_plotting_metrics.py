"""The metrics figure: the plot inputs and the drawn artists, never pixels."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors

from chexscale.analysis import heldout, select
from chexscale.analysis.plotting import allfits, common, metrics
from chexscale.analysis.plotting.recipes import METRICS_PANELS, MetricsRecipe, load_metrics_recipes
from chexscale.analysis.scaling import extension
from chexscale.analysis.scaling.models import richards, richards_extension
from chexscale.core.io import read_csv
from tests.analysis.test_plotting import REPO, by_gid
from tests.analysis.test_plotting_allfits import fit_tables, r2_rmse
from tests.analysis.test_plotting_extension import HELD_OUT, NORM
from tests.analysis.test_pooled import reference, study

RECIPE = MetricsRecipe(
    name="metrics_cardiomegaly",
    concept="cardiomegaly",
    concept_name="Cardiomegaly",
    format="impression",
    encoder="biovilt",
    group="pos",
    title="Cardiomegaly Metrics",
    n_train_images=1200,
    size_in=(8.0, 6.0),
    xlim_log10=(1.0, 6.0),
    ylim={"auroc": (0.25, 1.0), "kid": (-0.5, 5.0), "coverage": (-0.02, 1.0), "vendi": (0.0, 1.5)},
    yticks={"auroc": (0.2, 0.1), "kid": (1.0, 0.5), "coverage": (0.2, 0.1), "vendi": (0.5, 0.25)},
    note_corner={
        "auroc": "upper left",
        "kid": "upper right",
        "coverage": "lower left",
        "vendi": "lower right",
    },
    font_pt=10,
    large_font_pt=11,
    dpi=50,
)
X_LABEL = "Number of Real Examples Seen During Training\nLabeled Positive for {} ($P_i$, log scale)"


def extension_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The Richards extension's parameters, predictions and held-out predictions."""
    train, test = select.split(*study(), HELD_OUT)
    parameters, predictions = extension.fit(*train, reference())
    return (
        parameters,
        predictions,
        heldout.support(predictions, extension.predict(parameters, *test)),
    )


@pytest.fixture(scope="module")
def fits() -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    """The tables of each panel's fit, as `chexscale fit --checkpoints train` writes them."""
    out = {"auroc": extension_tables()}
    return out | {key: fit_tables(metrics.FITS[key]) for key in METRICS_PANELS[1:]}


@pytest.fixture(scope="module")
def shown(fits) -> metrics.Shown:
    return metrics.panels(fits, RECIPE)


@pytest.fixture(scope="module")
def figure(shown):
    return metrics.draw(shown, RECIPE)


def test_each_panel_reads_its_own_settings_from_the_recipe() -> None:
    for key in METRICS_PANELS:
        r = metrics.panel_recipe(RECIPE, key)
        assert (r.model, r.checkpoints, r.formats) == (metrics.FITS[key], "train", ("impression",))
        assert (r.ylim, r.yticks) == (RECIPE.ylim[key], RECIPE.yticks[key])
        assert (r.note_corner, r.panels) == (
            RECIPE.note_corner[key],
            {"cardiomegaly": "Cardiomegaly"},
        )
        assert (r.encoder, r.group, r.xlim_log10) == ("biovilt", "pos", RECIPE.xlim_log10)
    assert list(metrics.FITS.values()) == [
        "richards_extension",
        "kid_power_law",
        "coverage_richards",
        "vendi_sigmoid",
    ]


def test_plot_inputs_are_the_fits(fits, shown) -> None:
    assert list(shown.panels) == list(METRICS_PANELS)
    assert (shown.rungs, shown.held_out) == ((0, 1, 2, 3), HELD_OUT)
    assert shown.x_label == X_LABEL.format("Cardiomegaly")

    # a: every checkpoint of the extension's fit, and its curve at each rung's U
    parameters, predictions, held = fits["auroc"]

    def rows(t: pd.DataFrame) -> pd.DataFrame:
        return t[(t["format"] == "impression") & (t["concept"] == "cardiomegaly")]

    row, train, test = rows(parameters).iloc[0], rows(predictions), rows(held)
    d = pd.concat([train, test]).sort_values("rung", kind="mergesort")
    a = shown.panels["auroc"]
    np.testing.assert_array_equal(a.P, d["P"])
    np.testing.assert_array_equal(a.value, d["value"])
    np.testing.assert_array_equal(a.rung, d["rung"])
    assert a.reference == (0.8, 0.78, 0.82)
    for k, want in {"fitted": r2_rmse(train, 1.0), "held_out": r2_rmse(test, 1.0)}.items():
        assert a.scores[k] == pytest.approx(want, rel=1e-12)
    p = {q: float(row[q]) for q in richards_extension.PARAMS}
    assert [(c.rung, c.held_out) for c in a.curves] == [
        (0, False),
        (1, True),
        (2, False),
        (3, True),
    ]
    for c in a.curves:
        g = d[d["rung"] == c.rung]
        z = np.log10(np.float64(g["U"].iloc[0]) / float(row["U_ref"]))
        x = np.log10(g["P"].to_numpy(dtype=np.float64))
        xs = np.linspace(x.min(), x.max(), common.CURVE_POINTS)
        np.testing.assert_array_equal(c.fit[0], 10**xs)
        np.testing.assert_allclose(c.fit[1], richards_extension.curve(xs, z, **p), rtol=1e-14)
        np.testing.assert_allclose(richards_extension.curve(x, z, **p), g["fitted"], atol=1e-12)

    # b-d: the all-fits figure's panel of the same series
    for key in METRICS_PANELS[1:]:
        (want,) = allfits.panels(*fits[key], metrics.panel_recipe(RECIPE, key)).panels
        got = shown.panels[key]
        for field in ("P", "value", "rung"):
            np.testing.assert_array_equal(getattr(got, field), getattr(want, field))
        assert (got.scores, got.note) == (want.scores, want.note)
        assert got.reference == pytest.approx(want.reference, nan_ok=True)
        for c, w in zip(got.curves, want.curves, strict=True):
            assert (c.rung, c.held_out) == (w.rung, w.held_out)
            for line, other in zip((c.fit, *c.extrapolated), (w.fit, *w.extrapolated), strict=True):
                np.testing.assert_array_equal(np.concatenate(line), np.concatenate(other))


def test_the_crossing_is_where_a_drawn_auroc_curve_first_reaches_the_real_auroc(shown) -> None:
    a = shown.panels["auroc"]
    real = a.reference[0]
    assert shown.crossing is not None
    met = False
    for P, y in (line for c in a.curves for line in (c.fit, *c.extrapolated)):
        x = np.log10(P)
        assert (y[x < shown.crossing] < real).all()  # nothing reaches it sooner
        if x[0] <= shown.crossing <= x[-1]:
            met |= abs(np.interp(shown.crossing, x, y) - real) < 1e-12
    assert met


def test_the_crossing_may_be_on_an_extrapolation(fits, shown) -> None:
    """A real AUROC that only the dotted extrapolations reach is crossed there."""
    a = shown.panels["auroc"]
    solid = max(float(c.fit[1].max()) for c in a.curves)
    dotted = max(float(y.max()) for c in a.curves for _, y in c.extrapolated)
    assert solid < dotted
    parameters, predictions, held = fits["auroc"]
    higher = parameters.copy()
    cardiomegaly = (higher["format"] == "impression") & (higher["concept"] == "cardiomegaly")
    higher.loc[cardiomegaly, "reference"] = (solid + dotted) / 2
    crossed = metrics.panels(fits | {"auroc": (higher, predictions, held)}, RECIPE)
    assert crossed.crossing is not None
    assert crossed.crossing > max(np.log10(c.fit[0][-1]) for c in a.curves if c.rung == 0)


def test_first_crossing_interpolates_on_the_grid() -> None:
    P = 10 ** np.array([1.0, 2.0, 3.0])
    rising, falling = (P, np.array([0.0, 1.0, 2.0])), (P, np.array([2.0, 1.0, 0.0]))
    assert metrics.first_crossing([rising], 0.5) == pytest.approx(1.5)
    assert metrics.first_crossing([rising], 1.0) == 2.0  # on a point of the grid
    assert metrics.first_crossing([falling], 0.5) == pytest.approx(2.5)
    assert metrics.first_crossing([falling, rising], 0.5) == pytest.approx(1.5)
    assert metrics.first_crossing([rising], 3.0) is None
    assert metrics.first_crossing([], 0.5) is None


def test_without_a_real_auroc_there_is_no_crossing(fits) -> None:
    shown = metrics.panels(fits, dataclasses.replace(RECIPE, concept="edema", concept_name="Edema"))
    assert shown.panels["auroc"].reference is None
    assert shown.crossing is None
    assert shown.x_label == X_LABEL.format("Edema")
    figure = metrics.draw(shown, RECIPE)
    assert not [a for ax in figure.axes for a in by_gid(ax, "crossing")]
    (legend,) = figure.legends
    assert "Real-AUROC Crossing" not in [t.get_text() for t in legend.get_texts()]


def _first(where):
    return lambda t: t.index == t.index[where(t)][0]


def test_fits_it_cannot_show_together_are_refused(fits) -> None:
    def refused(message: str, recipe: MetricsRecipe = RECIPE, **tables) -> None:
        with pytest.raises(ValueError, match=message):
            metrics.panels(fits | tables, recipe)

    refused(
        r"^impression/lung_collapse: not in the fit$",
        dataclasses.replace(RECIPE, concept="lung_collapse"),
    )
    tight = dataclasses.replace(RECIPE, ylim=RECIPE.ylim | {"auroc": (0.6, 1.0)})
    refused(r"^impression/cardiomegaly: \d+ checkpoint\(s\) outside the axes$", tight)

    parameters, predictions, held = fits["auroc"]
    cardiomegaly = _first(
        lambda t: (t["format"] == "impression") & (t["concept"] == "cardiomegaly")
    )
    off = predictions.copy()
    off.loc[cardiomegaly(off), "fitted"] += 1e-6
    refused(r"^impression/cardiomegaly: the curve is 1e-06 from", auroc=(parameters, off, held))

    def ours(t: pd.DataFrame) -> pd.Series:
        keep = (t["encoder"] == "biovilt") & (t["format"] == "impression") & (t["group"] == "pos")
        return keep & (t["concept"] == "cardiomegaly") & (t["model"] == "extension")

    parameters, predictions, held = fits["kid"]
    fewer = held.drop(held.index[ours(held) & (held["rung"] == 3)])
    message = r"^metrics_cardiomegaly: the kid fit holds out rungs \[1\], the AUROC fit \[1, 3\]$"
    refused(message, kid=(parameters, predictions, fewer))
    parameters, predictions, held = fits["coverage"]
    fewer = predictions.drop(predictions.index[ours(predictions) & (predictions["rung"] == 2)][:1])
    message = r"^metrics_cardiomegaly: the coverage fit shows other checkpoints than AUROC's$"
    refused(message, coverage=(parameters, fewer, held))


def test_drawn_artists_are_the_plot_inputs(figure, shown) -> None:
    axes = {ax.get_gid(): ax for ax in figure.axes}
    assert [ax.get_gid() for ax in figure.axes] == [*METRICS_PANELS, "colour_bar"]
    for key, panel in shown.panels.items():
        ax = axes[key]
        r = metrics.panel_recipe(RECIPE, key)
        assert ax.get_title() == metrics.TITLES[key]
        (letter,) = by_gid(ax, "letter")
        assert letter.get_text() == metrics.LETTERS[key]
        np.testing.assert_allclose(ax.get_xlim(), (10.0, 1e6), rtol=1e-12)
        assert ax.get_ylim() == RECIPE.ylim[key]
        for locator, step in zip(
            (ax.yaxis.get_major_locator(), ax.yaxis.get_minor_locator()), r.yticks, strict=True
        ):
            np.testing.assert_allclose(np.diff(locator.tick_values(*r.ylim)), step)
        decades = [ax.xaxis.get_major_formatter()(10.0**e, 0) for e in (1, 2)]
        assert decades == [r"$\mathdefault{10^{1}}$", r"$\mathdefault{10^{2}}$"]  # every one
        (points,) = by_gid(ax, "checkpoints")
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack([panel.P, panel.value]))
        np.testing.assert_array_equal(points.get_array(), panel.rung)
        assert points.get_sizes()[0] == metrics.MARKER_SIZE
        for c in panel.curves:
            kind = "prediction" if c.held_out else "fit"
            (line,) = by_gid(ax, f"{kind}/{c.rung}")
            np.testing.assert_array_equal(line.get_xydata(), np.column_stack(c.fit))
            assert line.get_linewidth() == metrics.CURVE_LW
            assert mcolors.to_rgba(line.get_color()) == common.CMAP(NORM(c.rung))
            assert len(by_gid(ax, f"extrapolated/{c.rung}")) == len(c.extrapolated)
        (note,) = by_gid(ax, "note")
        assert note.get_text() == panel.note
        assert note.get_position() == common.CORNERS[RECIPE.note_corner[key]][:2]
        (crossing,) = by_gid(ax, "crossing")
        assert list(crossing.get_xdata()) == [10**shown.crossing] * 2
        lines = by_gid(ax, "reference") + by_gid(ax, "chance")
        assert {line.get_linewidth() for line in lines} <= {metrics.REFERENCE_LW}
        real = [] if panel.reference is None else [panel.reference[0]]
        assert [line.get_ydata()[0] for line in by_gid(ax, "reference")] == real
        if key == "auroc":
            assert [line.get_ydata()[0] for line in by_gid(ax, "chance")] == [richards.FLOOR]
        else:
            assert not by_gid(ax, "chance")
    assert [shown.panels[key].reference is None for key in METRICS_PANELS] == [
        False,
        True,
        True,
        False,
    ]
    assert not by_gid(axes["vendi"], "ci")  # the line at 1, without a range
    bar = axes["colour_bar"]
    assert bar.get_xlabel() == "Training\nDataset\nSize"
    assert [t.get_text() for t in bar.get_yticklabels()] == ["100%", "50%", "25%", "12.5%"]
    assert figure.get_suptitle() == RECIPE.title
    assert figure.get_supxlabel() == shown.x_label
    (legend,) = figure.legends
    assert tuple(t.get_text() for t in legend.get_texts()) == metrics.LEGEND


def test_the_paper_recipe_loads() -> None:
    (recipe,) = load_metrics_recipes(REPO / "experiments" / "midl2027" / "metrics.yaml").values()
    assert recipe.name == "metrics_cardiomegaly"
    assert (recipe.concept, recipe.concept_name, recipe.format) == (
        "cardiomegaly",
        "Cardiomegaly",
        "impression",
    )
    assert (recipe.encoder, recipe.group, recipe.n_train_images) == ("biovilt", "pos", 384476)
    assert recipe.xlim_log10 == (1.0, 6.4138)
    assert recipe.ylim == {
        "auroc": (0.4, 1.0),
        "kid": (-0.225, 4.5),
        "coverage": (-0.02, 1.0),
        "vendi": (-0.025, 1.25),
    }
    assert recipe.columns == 2


GOOD = """\
m:
  concept: cardiomegaly
  concept_name: Cardiomegaly
  format: impression
  encoder: biovilt
  group: pos
  title: T
  n_train_images: 1200
  size_in: [8, 6]
  xlim_log10: [1, 6]
  ylim: {auroc: [0.4, 1.0], kid: [0, 5], coverage: [0, 1], vendi: [0, 1.5]}
  yticks: {auroc: [0.2, 0.1], kid: [1, 0.5], coverage: [0.2, 0.1], vendi: [0.5, 0.25]}
  note_corner: {auroc: upper left, kid: upper right, coverage: upper left, vendi: lower right}
  font_pt: 10
  large_font_pt: 11
  dpi: 50
"""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (GOOD + "  columns: 2\n", r"m: missing keys \[\], unknown keys \['columns'\]$"),
        (GOOD.replace("  dpi: 50\n", ""), r"m: missing keys \['dpi'\], unknown keys \[\]$"),
        ("[]\n", "expected a mapping of figure name to recipe"),
        (GOOD.replace("format: impression", "format: labels"), r"m: format must be one of \['imp"),
        (GOOD.replace("encoder: biovilt", "encoder: x"), r"m: encoder must be one of \['biovilt'"),
        (GOOD.replace("group: pos", "group: all"), r"m: group must be one of \['neg', 'pos'\]$"),
        (GOOD.replace("concept: cardiomegaly", "concept: ''"), "m: concept must be a non-empty"),
        (GOOD.replace("vendi: [0, 1.5]", "vendi: [1.5, 0]"), r"m: ylim must be two increasing"),
        (GOOD.replace(", vendi: [0, 1.5]", ""), r"m: ylim must be .* for each of \['auroc', 'kid'"),
        (
            GOOD.replace("{auroc: [0.4, 1.0], kid: [0, 5]", "{kid: [0, 5], auroc: [0.4, 1.0]"),
            r"m: ylim must be two increasing numbers for each of \['auroc', 'kid', 'cov",
        ),
        (GOOD.replace("kid: [1, 0.5]", "kid: [1, 0]"), "m: yticks must be two positive numbers"),
        (GOOD.replace("kid: upper right", "kid: top"), r"m: note_corner must be one of \['lower"),
        (
            GOOD.replace("size_in: [8, 6]", "size_in: [8]").replace("dpi: 50", "dpi: 0"),
            r"m: size_in must be two positive numbers; dpi must be a positive integer$",
        ),
    ],
)
def test_bad_recipes_are_refused(tmp_path, text: str, message: str) -> None:
    path = tmp_path / "metrics.yaml"
    path.write_text(GOOD)
    (recipe,) = load_metrics_recipes(path).values()
    assert recipe.ylim["vendi"] == (0, 1.5)
    assert recipe.note_corner["kid"] == "upper right"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_metrics_recipes(path)


# The paper's figure, drawn from fits of the released observations: 237 checkpoints in each panel,
# and the R² and RMSE of its notes and its AUROC crossing as the paper shows them. Changing the
# last bit of every Cardiomegaly AUROC observation (25 random patterns) moves the crossing by up to
# 1.5e-8 and the AUROC scores by up to 4.1e-9; other math libraries moved the crossing by 5.8e-9.
# The KID, coverage and Vendi fits agree across platforms within their release tests' tolerances
# (up to 5.3e-7 in KID's display units).
PAPER_SCORES = {  # fitted, held-out: R², RMSE
    "auroc": ((0.9238789363008304, 0.04292935416953691), (0.8893400347884299, 0.05281945709643803)),
    "kid": ((0.6401983604416692, 0.43526723317752586), (0.6690122258570481, 0.38612638816083317)),
    "coverage": (
        (0.847272185168881, 0.0717017968385016),
        (0.8559575922930301, 0.07401120777606833),
    ),
    "vendi": ((0.8153243866698936, 0.09257173962546483), (0.8209222628005179, 0.09945516726754115)),
}
PAPER_CROSSING = 4.645214903025944  # log10 P
SCORE_ATOL, CROSSING_ATOL = 1e-6, 2e-7


@pytest.mark.release
def test_the_paper_figure_is_reproduced(train_fit) -> None:
    (recipe,) = load_metrics_recipes(REPO / "experiments" / "midl2027" / "metrics.yaml").values()
    tables = {
        key: [read_csv(train_fit(model) / name) for name in metrics.TABLES]
        for key, model in metrics.FITS.items()
    }
    shown = metrics.panels(tables, recipe)
    assert (shown.rungs, shown.held_out) == (tuple(range(11)), select.HELD_OUT)
    for key, (fitted, held_out) in PAPER_SCORES.items():
        p = shown.panels[key]
        assert len(p.P) == 237
        assert p.scores["fitted"] == pytest.approx(fitted, abs=SCORE_ATOL)
        assert p.scores["held_out"] == pytest.approx(held_out, abs=SCORE_ATOL)
    assert shown.crossing == pytest.approx(PAPER_CROSSING, abs=CROSSING_ATOL)
    metrics.draw(shown, recipe)

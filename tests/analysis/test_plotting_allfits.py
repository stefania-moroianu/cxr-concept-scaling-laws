"""The all-fits figures of the KID, coverage and Vendi fits: the plot inputs and the drawn artists,
never pixels."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors
from matplotlib.ticker import MultipleLocator

from chexscale.analysis import select
from chexscale.analysis.plotting import allfits, common
from chexscale.analysis.plotting.recipes import AllFitsRecipe, load_recipes
from chexscale.analysis.scaling import distributional
from chexscale.analysis.scaling.models import coverage, power_law, vendi
from chexscale.core.io import read_csv
from tests.analysis.test_distributional import VENDI, coverage_study, kid_study, vendi_study
from tests.analysis.test_plotting import by_gid
from tests.analysis.test_plotting_extension import HELD_OUT, NORM, bar_highlights
from tests.analysis.test_pooled import reference
from tests.analysis.test_power_law import SMALL

PAPER = Path(__file__).resolve().parents[2] / "experiments" / "midl2027" / "figures.yaml"

SHARED = {
    "checkpoints": "train",
    "formats": ("impression",),
    "panels": {"cardiomegaly": "Cardiomegaly", "edema": "Edema"},
    "n_train_images": 1200,
    "columns": 3,
    "size_in": (9.0, 3.5),
    "xlim_log10": (1.0, 6.0),
    "font_pt": 10,
    "large_font_pt": 11,
    "dpi": 50,
    "group": "pos",
}
RECIPES = {
    "kid_power_law": AllFitsRecipe(
        name="allfits_kid",
        model="kid_power_law",
        title="KID",
        encoder="biovilt",
        ylim=(-0.5, 5.0),
        yticks=(1.0, 0.5),
        note_corner="upper right",
        **SHARED,
    ),
    "coverage_richards": AllFitsRecipe(
        name="allfits_coverage",
        model="coverage_richards",
        title="Coverage",
        encoder="biovilt",
        ylim=(-0.02, 1.0),
        yticks=(0.2, 0.1),
        note_corner="upper left",
        **SHARED,
    ),
    "vendi_sigmoid": AllFitsRecipe(
        name="allfits_vendi",
        model="vendi_sigmoid",
        title="Vendi",
        encoder="chexzero",
        ylim=(0.0, 1.5),
        yticks=(0.5, 0.25),
        note_corner="lower right",
        **SHARED,
    ),
}
FIT = {  # the study, and the options its fit and its predictions take
    "kid_power_law": (kid_study, {"settings": SMALL}, {}),
    "coverage_richards": (coverage_study, {"metric": "coverage"}, {"metric": "coverage"}),
    "vendi_sigmoid": (vendi_study, VENDI, VENDI),
}
Y_LABEL = {
    "kid_power_law": "BioViL-T KID, Real vs.\nSynthetic CXRs (\N{MULTIPLICATION SIGN}10$^{-3}$)",
    "coverage_richards": "BioViL-T Coverage of Real CXRs\nby Synthetic CXRs (Fraction)",
    "vendi_sigmoid": "CheXzero Vendi Diversity Ratio\n(Synthetic / Real)",
}
LEGEND = {
    "kid_power_law": ("Power-Law", "Real-vs-Real KID (95% Range)"),
    "coverage_richards": ("Richards", "Real-vs-Real Coverage (95% Range)"),
    "vendi_sigmoid": ("Sigmoid", "Real Reference (Ratio = 1)"),
}


def fit_tables(model: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parameters, predictions and held-out predictions, as `chexscale fit` writes them."""
    study, fit_options, predict_options = FIT[model]
    obs, exposure, metric_reference = study()
    train, test = select.split(obs, exposure, HELD_OUT)
    ref = pd.concat([reference(), metric_reference])
    parameters, _, predictions = distributional.fit(*train, ref, **fit_options)
    scored = distributional.predict(parameters, *test, **predict_options)
    scored, _, _ = distributional.score(predictions, scored, ["cardiomegaly", "edema"])
    return parameters, predictions, scored


@pytest.fixture(scope="module", params=list(RECIPES))
def fit(request) -> tuple[AllFitsRecipe, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]]:
    return RECIPES[request.param], fit_tables(request.param)


def ours(recipe: AllFitsRecipe, concept: str):
    """The rows of a table that a panel of the recipe shows."""
    model = allfits.METRICS[recipe.model].model

    def where(t: pd.DataFrame) -> pd.Series:
        return (
            (t["encoder"] == recipe.encoder)
            & (t["format"] == recipe.formats[0])
            & (t["concept"] == concept)
            & (t["group"] == recipe.group)
            & (t["model"] == model)
        )

    return where


def curve(recipe: AllFitsRecipe, row: pd.Series, P, U) -> np.ndarray:
    """A parameters row's curve, from its model's own function, in display units."""
    m = allfits.METRICS[recipe.model]
    U_ref = float(row["U_ref"])
    if m.metric == "kid":
        p = {q: float(row[q]) for q in power_law.PARAMS}
        return power_law.curve_at(P, U, U_ref, **p) * m.scale
    if m.metric == "coverage":
        p = {q: float(row[q]) for q in coverage.PARAMS}
        return coverage.curve_at(P, U, U_ref, m.model, **p) * m.scale
    p = {q: float(row[q]) for q in vendi.PARAMS}
    return vendi.curve_at(P, U, U_ref, float(row["P_ref"]), m.model, **p) * m.scale


def r2_rmse(d: pd.DataFrame, scale: float) -> tuple[float, float]:
    res = (d["value"] - d["fitted"]) * scale
    centred = (d["value"] - d["value"].mean()) * scale
    return 1 - (res**2).sum() / (centred**2).sum(), math.sqrt((res**2).mean())


def test_plot_inputs_are_the_fit(fit) -> None:
    recipe, (parameters, predictions, held) = fit
    m = allfits.METRICS[recipe.model]
    shown = allfits.panels(parameters, predictions, held, recipe)
    assert (shown.rungs, shown.held_out) == ((0, 1, 2, 3), HELD_OUT)
    assert shown.y_label == Y_LABEL[recipe.model]
    name, ref_label = LEGEND[recipe.model]
    fit_label, prediction_label = (
        f"{name} Fit (Fitted Rungs)",
        f"{name} Prediction (Held-Out Rungs)",
    )
    assert shown.legend == ("Model Checkpoint", fit_label, prediction_label, ref_label)
    assert shown.band == (recipe.model != "vendi_sigmoid")
    titles = [p.title for p in shown.panels]
    assert titles == ["Cardiomegaly (prev. 25.0%)", "Edema (prev. 12.5%)"]
    lo, hi = recipe.xlim_log10
    for panel in shown.panels:
        where = ours(recipe, panel.concept)
        (i,) = parameters.index[where(parameters)]
        row = parameters.loc[i]
        train, test = predictions[where(predictions)], held[where(held)]
        d = pd.concat([train, test]).sort_values("rung", kind="mergesort")
        np.testing.assert_array_equal(panel.P, d["P"])
        np.testing.assert_array_equal(panel.value, d["value"] * m.scale)
        np.testing.assert_array_equal(panel.rung, d["rung"])
        scores = {"fitted": r2_rmse(train, m.scale), "held_out": r2_rmse(test, m.scale)}
        assert list(panel.scores) == list(scores)
        for k, want in scores.items():
            assert panel.scores[k] == pytest.approx(want, rel=1e-12)
        (r2, rmse), (r2_test, rmse_test) = panel.scores.values()
        assert panel.note == (
            f"Fitted $R^2$ {r2:.2f} · RMSE {rmse:.3f}\n"
            f"Held-out $R^2$ {r2_test:.2f} · RMSE {rmse_test:.3f}"
        )

        assert [c.rung for c in panel.curves] == [0, 1, 2, 3]
        assert [c.held_out for c in panel.curves] == [False, True, False, True]
        for c in panel.curves:
            g = d[d["rung"] == c.rung]
            U = np.float64(g["U"].iloc[0])
            x = np.log10(g["P"].to_numpy(dtype=np.float64))
            xs = np.linspace(x.min(), x.max(), common.CURVE_POINTS)
            np.testing.assert_array_equal(c.fit[0], 10**xs)
            np.testing.assert_array_equal(c.fit[1], curve(recipe, row, 10**xs, np.full_like(xs, U)))
            # The curve through the rung's checkpoints is the one that fitted or predicted them.
            mu = curve(recipe, row, g["P"].to_numpy(dtype=np.float64), g["U"].to_numpy())
            np.testing.assert_allclose(mu, g["fitted"] * m.scale, rtol=0, atol=allfits.CURVE_ATOL)
            spans = ((lo, x.min()), (x.max(), hi))
            edges = [np.linspace(a, b, common.EDGE_POINTS) for a, b in spans]
            assert len(c.extrapolated) == 2
            for (P, y), e in zip(c.extrapolated, edges, strict=True):
                np.testing.assert_array_equal(P, 10**e)
                np.testing.assert_array_equal(y, curve(recipe, row, 10**e, np.full_like(e, U)))

    cardiomegaly, edema = shown.panels
    if recipe.model == "vendi_sigmoid":  # the line at 1, without a range
        for p in shown.panels:
            assert p.reference[0] == 1.0
            assert all(map(math.isnan, p.reference[1:]))
    else:  # the study gives a reference for pos edema alone
        assert cardiomegaly.reference is None
        want = {"kid_power_law": (2e-5, 1e-5, 4e-5), "coverage_richards": (0.8, 0.75, 0.85)}
        assert edema.reference == pytest.approx(tuple(v * m.scale for v in want[recipe.model]))


def _first(where):
    return lambda t: t.index == t.index[where(t)][0]


def _rung_0(where):
    return lambda t: t.index == t.index[where(t) & (t["rung"] == 0)][0]


def _set(table: pd.DataFrame, where, column: str, value) -> pd.DataFrame:
    table = table.copy()
    table.loc[where(table), column] = value
    return table


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"panels": {"lung_collapse": "Lung collapse"}}, r"impression/lung_collapse/pos: not in"),
        ({"xlim_log10": (2.5, 6.0)}, r"cardiomegaly/pos: \d+ checkpoint\(s\) outside the axes$"),
        ({"formats": ("impression", "keyword")}, r"^allfits_\w+: the all-fits figure shows one"),
        ({"model": "richards_pooled"}, r"no all-fits figure is drawn from richards_pooled fits$"),
    ],
)
def test_recipes_it_cannot_follow_are_refused(fit, change: dict, message: str) -> None:
    recipe, tables = fit
    with pytest.raises(ValueError, match=message):
        allfits.panels(*tables, dataclasses.replace(recipe, **change))


def test_a_series_outside_the_fit_or_the_axes_is_refused(fit) -> None:
    recipe, tables = fit
    other = "chexzero" if recipe.encoder == "biovilt" else "biovilt"
    if recipe.model == "kid_power_law":  # one encoder in the fit
        with pytest.raises(ValueError, match=r"^chexzero/impression/cardiomegaly/pos: not in"):
            allfits.panels(*tables, dataclasses.replace(recipe, encoder=other))
    top = recipe.ylim[1]
    with pytest.raises(ValueError, match=r"cardiomegaly/pos: \d+ checkpoint\(s\) outside"):
        allfits.panels(*tables, dataclasses.replace(recipe, ylim=(top - 1e-3, top)))


def test_tables_it_cannot_show_are_refused(fit) -> None:
    recipe, (parameters, predictions, held) = fit
    m = allfits.METRICS[recipe.model]
    edema, cardiomegaly = ours(recipe, "edema"), ours(recipe, "cardiomegaly")
    first = _first(cardiomegaly)
    where = f"{recipe.encoder}/impression/cardiomegaly/pos"

    def refused(message: str, p=parameters, f=predictions, h=held) -> None:
        with pytest.raises(ValueError, match=message):
            allfits.panels(p, f, h, recipe)

    refused(
        rf"^{recipe.encoder}/impression/edema/pos: held-out rungs \[1\], not \[1, 3\]$",
        h=held.drop(held.index[edema(held) & (held["rung"] == 3)]),
    )
    off = predictions.copy()
    off.loc[first(off), "fitted"] += 1e-6 / m.scale
    refused(rf"^{where}: the curve is 1e-06 from the stored predictions$", f=off)
    off = held.copy()
    off.loc[first(off), "fitted"] += 1e-6 / m.scale
    refused(rf"^{where}: the curve is 1e-06 from the stored predictions$", h=off)
    bad = _set(parameters, cardiomegaly, "reference", 6 / m.scale)
    refused(rf"^{where}: the reference 6 is outside the axes$", p=bad)
    refused(r"rung\(s\) \[11\] have no training-set share", h=held.replace({"rung": {3: 11}}))
    bad = _set(predictions, _rung_0(cardiomegaly), "U", 301)
    refused(rf"^{where}: the prevalence needs one rung-0 count U, found 2$", f=bad)

    # A second U at a rung, with predictions that follow it, leaves the rung's curve undefined.
    rung_1 = _first(lambda t: cardiomegaly(t) & (t["rung"] == 1))
    bad = held.copy()
    bad.loc[rung_1(bad), "U"] += 1
    (i,) = parameters.index[cardiomegaly(parameters)]
    P, U = bad.loc[rung_1(bad), "P"].to_numpy(), bad.loc[rung_1(bad), "U"].to_numpy()
    bad.loc[rung_1(bad), "fitted"] = curve(recipe, parameters.loc[i], P, U) / m.scale
    refused(rf"^{where}: rung 1 has more than one U$", h=bad)


@pytest.fixture(scope="module")
def drawn(fit):
    recipe, tables = fit
    shown = allfits.panels(*tables, recipe)
    return recipe, shown, allfits.draw(shown, recipe)


def test_drawn_artists_are_the_plot_inputs(drawn) -> None:
    recipe, shown, figure = drawn
    axes = {ax.get_gid(): ax for ax in figure.axes}
    visible = [ax.get_gid() for ax in figure.axes if ax.get_visible()]
    assert visible == ["cardiomegaly", "edema", "colour_bar"]
    x, y, ha, va = common.CORNERS[recipe.note_corner]
    for panel in shown.panels:
        ax = axes[panel.concept]
        assert ax.get_title() == panel.title
        np.testing.assert_allclose(ax.get_xlim(), (10.0, 1e6), rtol=1e-12)
        assert ax.get_ylim() == recipe.ylim
        for locator, step in zip(
            (ax.yaxis.get_major_locator(), ax.yaxis.get_minor_locator()), recipe.yticks, strict=True
        ):
            assert isinstance(locator, MultipleLocator)
            np.testing.assert_allclose(np.diff(locator.tick_values(*recipe.ylim)), step)
        (points,) = by_gid(ax, "checkpoints")
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack([panel.P, panel.value]))
        np.testing.assert_array_equal(points.get_array(), panel.rung)
        assert (points.norm.vmin, points.norm.vmax) == (0, 3)
        for c in panel.curves:
            colour = common.CMAP(NORM(c.rung))
            kind, ls = ("prediction", "--") if c.held_out else ("fit", "-")
            (line,) = by_gid(ax, f"{kind}/{c.rung}")
            assert not by_gid(ax, f"{'fit' if c.held_out else 'prediction'}/{c.rung}")
            np.testing.assert_array_equal(line.get_xdata(), c.fit[0])
            np.testing.assert_array_equal(line.get_ydata(), c.fit[1])
            assert line.get_linestyle() == ls
            assert mcolors.to_rgba(line.get_color()) == colour
            dotted = by_gid(ax, f"extrapolated/{c.rung}")
            assert len(dotted) == len(c.extrapolated)
            for d, (xs, ys) in zip(dotted, c.extrapolated, strict=True):
                np.testing.assert_array_equal(d.get_xdata(), xs)
                np.testing.assert_array_equal(d.get_ydata(), ys)
                assert mcolors.to_rgba(d.get_color()) == colour
                assert d.get_zorder() < line.get_zorder()
        (note,) = by_gid(ax, "note")
        assert note.get_text() == panel.note
        assert (*note.get_position(), note.get_ha(), note.get_va()) == (x, y, ha, va)
        assert not by_gid(ax, "chance")
        if panel.reference is None:
            assert not by_gid(ax, "reference")
            assert not by_gid(ax, "ci")
        else:
            (line,) = by_gid(ax, "reference")
            assert list(line.get_ydata()) == [panel.reference[0]] * 2
            assert len(by_gid(ax, "ci")) == (recipe.model != "vendi_sigmoid")

    bar = axes["colour_bar"]
    labels = bar.get_yticklabels()
    assert [t.get_text() for t in labels] == ["100%", "50%", "25%", "12.5%"]
    assert [t.get_fontweight() for t in labels] == ["normal", "bold", "normal", "bold"]
    assert figure.get_suptitle() == recipe.title
    assert figure.get_supylabel() == shown.y_label
    (legend,) = figure.legends
    assert tuple(t.get_text() for t in legend.get_texts()) == shown.legend


def test_each_held_out_rung_is_highlighted_on_the_colour_bar(drawn) -> None:
    recipe, _, figure = drawn
    assert sorted(bar_highlights(figure, recipe)) == list(HELD_OUT)


def paper_figures(fit: Path, model: str) -> list[allfits.Shown]:
    """The paper's all-fits figures of a model, built from a fit folder: each refuses a
    checkpoint or reference off its axes, and a curve off its stored predictions. The release
    tests of each model call it on their fit."""
    recipes = [r for r in load_recipes(PAPER).values() if r.model == model]
    tables = [read_csv(fit / name) for name in allfits.TABLES]
    shown = [allfits.panels(*tables, r) for r in recipes]
    for s in shown:
        assert [p.concept for p in s.panels] == list(select.PUBLISHED)
        assert (s.rungs, s.held_out) == (tuple(range(11)), select.HELD_OUT)
    return shown

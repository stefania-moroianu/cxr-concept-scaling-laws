"""The extension's held-out figure: the plot inputs and the drawn artists, never pixels."""

from __future__ import annotations

import dataclasses
import math

import matplotlib
import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors

from chexscale.analysis import heldout, select
from chexscale.analysis.plotting import common, extension
from chexscale.analysis.plotting.recipes import Recipe
from chexscale.analysis.scaling import extension as fits
from chexscale.analysis.scaling.models import richards, richards_extension
from tests.analysis.test_plotting import by_gid
from tests.analysis.test_pooled import reference, study

RECIPE = Recipe(
    name="extension_heldout",
    model="richards_extension",
    checkpoints="train",
    formats=("impression",),
    title="Predictions for {sizes} held out",
    panels={"cardiomegaly": "Cardiomegaly", "edema": "Edema"},
    n_train_images=1200,
    columns=3,
    size_in=(9.0, 3.5),
    xlim_log10=(1.0, 6.0),
    ylim=(0.25, 1.0),
    font_pt=10,
    large_font_pt=11,
    dpi=50,
)
HELD_OUT = (1, 3)  # of the study's rungs 0 to 3
NORM = mcolors.Normalize(0, 3)


@pytest.fixture(scope="module")
def tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Parameters, predictions and held-out predictions, as `chexscale fit` writes them."""
    train, test = select.split(*study(), HELD_OUT)
    parameters, predictions = fits.fit(*train, reference())
    scored = heldout.support(predictions, fits.predict(parameters, *test))
    return parameters, predictions, scored


@pytest.fixture(scope="module")
def shown(tables) -> extension.Shown:
    return extension.panels(*tables, RECIPE)


@pytest.fixture(scope="module")
def figure(shown):
    return extension.draw(shown, RECIPE)


def curve_of(table: pd.DataFrame, concept: str) -> pd.DataFrame:
    return table[(table["format"] == "impression") & (table["concept"] == concept)]


def test_plot_inputs_are_the_fit(tables, shown) -> None:
    parameters, _, held = tables
    assert shown.title == "Predictions for 50% and 12.5% held out"
    assert (shown.rungs, shown.held_out) == ((0, 1, 2, 3), HELD_OUT)
    titles = [p.title for p in shown.panels]
    assert titles == ["Cardiomegaly (prev. 25.0%)", "Edema (prev. 12.5%)"]
    lo, hi = RECIPE.xlim_log10
    for panel in shown.panels:
        row = curve_of(parameters, panel.concept).iloc[0]
        d = curve_of(held, panel.concept)
        np.testing.assert_array_equal(panel.P, d["P"])
        np.testing.assert_array_equal(panel.auroc, d["value"])
        np.testing.assert_array_equal(panel.rung, d["rung"])
        res = d["value"] - d["fitted"]
        r2 = 1 - (res**2).sum() / ((d["value"] - d["value"].mean()) ** 2).sum()
        rmse = math.sqrt((res**2).mean())
        assert (panel.r2, panel.rmse) == pytest.approx((r2, rmse), rel=1e-12)
        assert panel.note == f"Held-out $R^2$ {panel.r2:.2f} · RMSE {panel.rmse:.3f}"

        p = {q: float(row[q]) for q in richards_extension.PARAMS}
        assert [c.rung for c in panel.curves] == list(HELD_OUT)
        for c in panel.curves:
            g = d[d["rung"] == c.rung]
            z = np.log10(np.float64(g["U"].iloc[0]) / float(row["U_ref"]))
            x = np.log10(g["P"].to_numpy(dtype=np.float64))
            xs = np.linspace(x.min(), x.max(), common.CURVE_POINTS)
            np.testing.assert_array_equal(c.fit[0], 10**xs)
            np.testing.assert_array_equal(c.fit[1], richards_extension.curve(xs, z, **p))
            # The curve through the rung's checkpoints is the one that predicted them.
            mu = richards_extension.curve(x, z, **p)
            np.testing.assert_allclose(mu, g["fitted"], rtol=0, atol=1e-12)
            spans = ((lo, x.min()), (x.max(), hi))
            edges = [np.linspace(a, b, common.EDGE_POINTS) for a, b in spans]
            assert len(c.extrapolated) == 2
            for (P, y), e in zip(c.extrapolated, edges, strict=True):
                np.testing.assert_array_equal(P, 10**e)
                np.testing.assert_array_equal(y, richards_extension.curve(e, z, **p))

    cardiomegaly, edema = shown.panels
    assert cardiomegaly.reference == (0.8, 0.78, 0.82)
    assert edema.reference is None


def test_one_held_out_rung_is_named_alone(tables) -> None:
    parameters, predictions, held = tables
    shown = extension.panels(parameters, predictions, held[held["rung"] == 1], RECIPE)
    assert shown.title == "Predictions for 50% held out"
    assert (shown.rungs, shown.held_out) == ((0, 1, 2), (1,))


def _set(table: pd.DataFrame, where, column: str, value) -> pd.DataFrame:
    table = table.copy()
    table.loc[where(table), column] = value
    return table


def _cardiomegaly(t: pd.DataFrame) -> pd.Series:
    return t["concept"] == "cardiomegaly"


def _first_cardiomegaly(t: pd.DataFrame) -> pd.Series:
    return t.index == t.index[_cardiomegaly(t)][0]


def _rung_0_cardiomegaly(t: pd.DataFrame) -> pd.Series:
    return t.index == t.index[_cardiomegaly(t) & (t["rung"] == 0)][0]


@pytest.mark.parametrize(
    ("recipe", "message"),
    [
        ({"panels": {"lung_collapse": "Lung collapse"}}, "impression/lung_collapse: not in the"),
        ({"xlim_log10": (2.5, 6.0)}, r"impression/cardiomegaly: \d+ checkpoint\(s\) outside"),
        ({"ylim": (0.6, 1.0)}, r"impression/cardiomegaly: \d+ checkpoint\(s\) outside"),
        ({"formats": ("impression", "keyword")}, "extension_heldout: the extension figure shows"),
        ({"title": "No shares"}, r"extension_heldout: the title must be one line with \{sizes"),
        ({"title": "{sizes}, {sizes}"}, r"the title must be one line with \{sizes\} once"),
        ({"title": "Held out\n{sizes}"}, r"the title must be one line with \{sizes\} once"),
    ],
)
def test_recipes_it_cannot_follow_are_refused(tables, recipe: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extension.panels(*tables, dataclasses.replace(RECIPE, **recipe))


def test_tables_it_cannot_show_are_refused(tables) -> None:
    parameters, predictions, held = tables

    def refused(message: str, p=parameters, f=predictions, h=held) -> None:
        with pytest.raises(ValueError, match=message):
            extension.panels(p, f, h, RECIPE)

    refused(
        r"^impression/edema: held-out rungs \[1\], not \[1, 3\]$",
        h=held.drop(held.index[(held["concept"] == "edema") & (held["rung"] == 3)]),
    )
    off = _set(
        held, _first_cardiomegaly, "fitted", held.loc[_first_cardiomegaly(held), "fitted"] + 1e-6
    )
    refused(r"^impression/cardiomegaly: the curve is 1e-06 from the held-out predictions$", h=off)
    columns = ["reference", "reference_ci_lo", "reference_ci_hi"]
    bad = parameters.copy()
    bad.loc[_cardiomegaly(bad), columns] = [0.2, 0.18, 0.22]
    refused(r"^impression/cardiomegaly: the reference 0\.2 is outside the axes$", p=bad)
    refused(r"rung\(s\) \[11\] have no training-set share", h=held.replace({"rung": {3: 11}}))
    bad = _set(predictions, _rung_0_cardiomegaly, "U", 301)
    refused(r"^impression/cardiomegaly: the prevalence needs one rung-0 count U, found 2$", f=bad)

    # A second U at a rung, with predictions that follow it, leaves the rung's curve undefined.
    bad = _set(held, _first_cardiomegaly, "U", held.loc[_first_cardiomegaly(held), "U"] + 1)
    row = curve_of(parameters, "cardiomegaly").iloc[0]
    p = {q: float(row[q]) for q in richards_extension.PARAMS}
    first = _first_cardiomegaly(bad)
    mu = richards_extension.curve_at(bad.loc[first, "P"], bad.loc[first, "U"], row["U_ref"], **p)
    bad.loc[first, "fitted"] = mu
    refused(r"^impression/cardiomegaly: rung 1 has more than one U$", h=bad)


def test_drawn_artists_are_the_plot_inputs(figure, shown) -> None:
    axes = {ax.get_gid(): ax for ax in figure.axes}
    visible = [ax.get_gid() for ax in figure.axes if ax.get_visible()]
    assert visible == ["cardiomegaly", "edema", "colour_bar"]
    for panel in shown.panels:
        ax = axes[panel.concept]
        assert ax.get_title() == panel.title
        np.testing.assert_allclose(ax.get_xlim(), (10.0, 1e6), rtol=1e-12)
        assert ax.get_ylim() == (0.25, 1.0)
        (points,) = by_gid(ax, "checkpoints")
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack([panel.P, panel.auroc]))
        np.testing.assert_array_equal(points.get_array(), panel.rung)
        assert (points.norm.vmin, points.norm.vmax) == (0, 3)  # every rung, not the shown ones
        for c in panel.curves:
            colour = common.CMAP(NORM(c.rung))
            (line,) = by_gid(ax, f"prediction/{c.rung}")
            np.testing.assert_array_equal(line.get_xdata(), c.fit[0])
            np.testing.assert_array_equal(line.get_ydata(), c.fit[1])
            assert line.get_linestyle() == "--"
            assert mcolors.to_rgba(line.get_color()) == colour
            assert line.get_zorder() < points.get_zorder()  # under the checkpoints
            dotted = by_gid(ax, f"extrapolated/{c.rung}")
            assert len(dotted) == len(c.extrapolated)
            for d, (xs, ys) in zip(dotted, c.extrapolated, strict=True):
                np.testing.assert_array_equal(d.get_xdata(), xs)
                np.testing.assert_array_equal(d.get_ydata(), ys)
                assert mcolors.to_rgba(d.get_color()) == colour
        (note,) = by_gid(ax, "note")
        assert note.get_text() == panel.note
        (chance,) = by_gid(ax, "chance")
        assert list(chance.get_ydata()) == [richards.FLOOR] * 2
        assert not [a for a in ax.get_children() if a.get_gid() in ("inflection", "crossing")]

    (line,) = by_gid(axes["cardiomegaly"], "reference")
    assert list(line.get_ydata()) == [0.8, 0.8]
    assert by_gid(axes["cardiomegaly"], "ci")
    assert not by_gid(axes["edema"], "reference")

    bar = axes["colour_bar"]
    labels = bar.get_yticklabels()
    assert [t.get_text() for t in labels] == ["100%", "50%", "25%", "12.5%"]
    assert [t.get_fontweight() for t in labels] == ["normal", "bold", "normal", "bold"]
    assert figure.get_suptitle() == shown.title
    (legend,) = figure.legends
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["Model Checkpoint", "Richards Prediction", "Real AUROC (95% CI)", "Chance"]


def boxes(figure, kind: str) -> dict:
    """The highlight boxes of a kind, by rung, in display units."""
    renderer = figure.canvas.get_renderer()
    out = {}
    for a in figure.artists:
        gid = a.get_gid() or ""
        if gid.startswith(kind + "/"):
            assert mcolors.to_rgba(a.get_facecolor()) == pytest.approx(
                (*common.CMAP(NORM(int(gid.split("/")[1])))[:3], common.HIGHLIGHT_ALPHA)
            )
            out[int(gid.split("/")[1])] = a.get_window_extent(renderer)
    return out


def test_each_held_out_share_in_the_title_is_highlighted(tables) -> None:
    """Behind the share itself, even where the same share is also in the rest of the title."""
    recipe = dataclasses.replace(RECIPE, title="Not 50%, 12.5%: {sizes}")
    shown = extension.panels(*tables, recipe)
    assert shown.title == "Not 50%, 12.5%: 50% and 12.5%"
    figure = extension.draw(shown, recipe)
    renderer = figure.canvas.get_renderer()
    (title,) = [t for t in figure.texts if t.get_text() == shown.title]
    pad = extension.TITLE_PAD_PT / 72 * figure.dpi
    # Measured under the figure's style: matplotlib 3.8 caches text sizes by the generic family
    # ("serif"), not by the font it resolves to.
    with matplotlib.rc_context(common.style(recipe)):
        extent = title.get_window_extent(renderer)
        probe = figure.text(0, 0, "", fontproperties=title.get_fontproperties())

        def width(s: str) -> float:
            probe.set_text(s)
            return probe.get_window_extent(renderer).width

        found = boxes(figure, "title_highlight")
        assert sorted(found) == list(HELD_OUT)
        for rung, before in ((1, "Not 50%, 12.5%: "), (3, "Not 50%, 12.5%: 50% and ")):
            size = common.RUNG_SIZE[rung]
            box = found[rung]
            assert box.x0 == pytest.approx(extent.x0 + width(before) - pad, abs=0.5)
            assert box.x1 == pytest.approx(extent.x0 + width(before + size) + pad, abs=0.5)
            assert (box.y0, box.y1) == pytest.approx((extent.y0, extent.y1))


def bar_highlights(figure, recipe: Recipe) -> dict:
    """The colour bar's highlight boxes, by rung, each checked to span its rung's step and to
    reach from the bar's left edge past its label."""
    renderer = figure.canvas.get_renderer()
    (bar,) = [ax for ax in figure.axes if ax.get_gid() == "colour_bar"]
    with matplotlib.rc_context(common.style(recipe)):  # as above
        edge = bar.get_window_extent(renderer)
        labels = {k: t.get_window_extent(renderer) for k, t in enumerate(bar.get_yticklabels())}
        found = boxes(figure, "colour_bar_highlight")
    for rung, box in found.items():
        tick = bar.transData.transform((0, rung))[1]
        assert (box.y0 + box.y1) / 2 == pytest.approx(tick)
        step = abs(bar.transData.transform((0, rung + 1))[1] - tick)
        assert box.height == pytest.approx(step)
        assert box.x0 < edge.x0
        assert labels[rung].x1 < box.x1 <= figure.bbox.x1
    return found


def test_each_held_out_rung_is_highlighted_on_the_colour_bar(figure) -> None:
    assert sorted(bar_highlights(figure, RECIPE)) == list(HELD_OUT)

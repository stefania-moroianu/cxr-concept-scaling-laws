"""Figures A and C, and the recipes: the plot inputs and the drawn artists, never pixels."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib import colors as mcolors

from chexscale.analysis import select
from chexscale.analysis.plotting import common, pooled
from chexscale.analysis.plotting.recipes import AllFitsRecipe, Recipe, load_recipes
from chexscale.analysis.scaling import pooled as fits
from chexscale.analysis.scaling.models import richards
from tests.analysis.test_pooled import reference, study

REPO = Path(__file__).resolve().parents[2]
RECIPE = Recipe(
    name="figure_a",
    model="richards_pooled",
    checkpoints="all",
    formats=("impression",),
    title="Synthetic study",
    panels={"cardiomegaly": "Cardiomegaly", "edema": "Edema"},
    n_train_images=1200,
    columns=3,  # two panels in three columns: the third axes is hidden
    size_in=(9.0, 3.5),
    xlim_log10=(1.0, 6.0),
    ylim=(0.25, 1.0),
    font_pt=10,
    large_font_pt=11,
    dpi=50,
)
OVERLAY = dataclasses.replace(
    RECIPE, name="figure_c", checkpoints="matched", formats=("impression", "keyword")
)


@pytest.fixture(scope="module")
def fitted() -> tuple[pd.DataFrame, pd.DataFrame]:
    return fits.fit(*study(), reference())


@pytest.fixture(scope="module")
def shown(fitted) -> list[pooled.Panel]:
    return pooled.panels(*fitted, RECIPE)


@pytest.fixture(scope="module")
def figure(shown):
    return pooled.draw(shown, RECIPE)


def row(parameters: pd.DataFrame, concept: str, fmt: str = "impression") -> pd.Series:
    return parameters[(parameters["format"] == fmt) & (parameters["concept"] == concept)].iloc[0]


@pytest.mark.parametrize("fmt", ["impression", "keyword"])
def test_plot_inputs_are_the_fit(fitted, fmt: str) -> None:
    parameters, predictions = fitted
    shown = pooled.panels(parameters, predictions, dataclasses.replace(RECIPE, formats=(fmt,)))
    assert [p.title for p in shown] == ["Cardiomegaly (prev. 25.0%)", "Edema (prev. 12.5%)"]
    for panel in shown:
        (p,) = panel.series
        assert p.format == fmt
        r = row(parameters, panel.concept, fmt)
        d = predictions[(predictions["format"] == fmt) & (predictions["concept"] == panel.concept)]
        np.testing.assert_array_equal(p.P, d["P"])
        np.testing.assert_array_equal(p.auroc, d["value"])
        np.testing.assert_array_equal(p.rung, d["rung"])

        q = {name: r[name] for name in richards.PARAMS}
        xs = np.linspace(r["x_min"], r["x_max"], common.CURVE_POINTS)
        np.testing.assert_array_equal(p.fit[0], 10**xs)
        np.testing.assert_array_equal(p.fit[1], richards.curve(xs, **q))
        # The dotted extensions run from each axis edge to the fitted support. Rebuild each one
        # as it is drawn: 10**x over an array and 10**x of one number can differ in the last bit
        # on some CPUs, and so can log10(10**x) and x.
        lo, hi = RECIPE.xlim_log10
        spans = ((lo, r["x_min"]), (r["x_max"], hi))
        edges = [np.linspace(a, b, common.EDGE_POINTS) for a, b in spans]
        assert len(p.extrapolated) == 2
        for (P, y), e in zip(p.extrapolated, edges, strict=True):
            np.testing.assert_array_equal(P, 10**e)
            np.testing.assert_array_equal(y, richards.curve(e, **q))
        x0 = float(r["x0"])  # as drawn: a Python float
        assert p.inflection == (10**x0, richards.curve(np.array([x0]), **q)[0])
        assert p.note == f"$R^2$ {r['r2']:.2f} · RMSE {r['rmse']:.3f}"

    cardiomegaly, edema = shown
    x_cross = float(row(parameters, "cardiomegaly", fmt)["x_cross"])
    assert cardiomegaly.series[0].crossing == (10**x_cross, 0.8)
    assert cardiomegaly.reference == (0.8, 0.78, 0.82)
    assert edema.series[0].crossing is None  # no reference for edema
    assert edema.reference is None


def test_panels_follow_the_recipe_order(fitted) -> None:
    recipe = dataclasses.replace(RECIPE, panels={"edema": "E", "cardiomegaly": "C"})
    assert [p.concept for p in pooled.panels(*fitted, recipe)] == ["edema", "cardiomegaly"]


def test_markers_off_the_axes_or_doubtful_are_left_out(fitted) -> None:
    parameters, predictions = fitted
    parameters = parameters.copy()
    parameters.loc[parameters["concept"] == "edema", "x0"] = 6.5  # right of the axes
    is_cardiomegaly = parameters["concept"] == "cardiomegaly"
    parameters.loc[is_cardiomegaly, "crossing_status"] = "within_support|reconstruction_mismatch"
    cardiomegaly, edema = pooled.panels(parameters, predictions, RECIPE)
    assert edema.series[0].inflection is None
    assert cardiomegaly.series[0].crossing is None
    assert cardiomegaly.reference == (0.8, 0.78, 0.82)  # the real AUROC is still drawn


def test_an_inflection_below_the_axes_is_left_out(fitted) -> None:
    parameters, predictions = fitted
    parameters = parameters.copy()
    is_edema = parameters["concept"] == "edema"
    parameters.loc[is_edema, "H"] = 0.52  # the curve, inflection included, stays below 0.52
    predictions = predictions.assign(value=predictions["value"].clip(lower=0.6))
    recipe = dataclasses.replace(RECIPE, ylim=(0.55, 1.0))
    _, edema = pooled.panels(parameters, predictions, recipe)
    assert recipe.xlim_log10[0] <= row(parameters, "edema")["x0"] <= recipe.xlim_log10[1]
    assert edema.series[0].inflection is None


def test_a_reference_off_the_axes_is_refused(fitted) -> None:
    parameters, predictions = fitted
    parameters = parameters.copy()
    columns = ["reference", "reference_ci_lo", "reference_ci_hi"]
    parameters.loc[parameters["concept"] == "cardiomegaly", columns] = [0.2, 0.18, 0.22]
    with pytest.raises(ValueError, match=r"impression/cardiomegaly: the reference 0\.2 is outside"):
        pooled.panels(parameters, predictions, RECIPE)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"panels": {"lung_collapse": "Lung collapse"}}, "impression/lung_collapse: not in the"),
        ({"xlim_log10": (2.0, 6.0)}, r"impression/cardiomegaly: 1 checkpoint\(s\) outside the"),
        ({"ylim": (0.5, 1.0)}, r"impression/cardiomegaly: \d+ checkpoint\(s\) outside the"),
    ],
)
def test_panels_refuse_what_they_cannot_show(fitted, change: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pooled.panels(*fitted, dataclasses.replace(RECIPE, **change))


def test_rungs_need_a_share_and_one_full_set_count(fitted) -> None:
    parameters, predictions = fitted
    bad = predictions.assign(rung=predictions["rung"].replace({3: 11}))
    with pytest.raises(ValueError, match=r"impression/cardiomegaly: rung\(s\) \[11\]"):
        pooled.panels(parameters, bad, RECIPE)
    shown = (predictions["format"] == "impression") & (predictions["concept"] == "cardiomegaly")
    bad = predictions.copy()
    bad.loc[predictions.index[shown & (predictions["rung"] == 0)][0], "U"] += 1
    with pytest.raises(ValueError, match="one rung-0 count U, found 2"):
        pooled.panels(parameters, bad, RECIPE)


def test_an_overlay_shows_each_formats_series(fitted) -> None:
    alone = {
        f: pooled.panels(*fitted, dataclasses.replace(RECIPE, formats=(f,)))
        for f in OVERLAY.formats
    }
    for i, panel in enumerate(pooled.panels(*fitted, OVERLAY)):
        first = alone["impression"][i]
        assert (panel.concept, panel.title, panel.reference) == (
            first.concept,
            first.title,
            first.reference,
        )
        assert [s.format for s in panel.series] == ["impression", "keyword"]
        for s in panel.series:
            (want,) = alone[s.format][i].series
            for f in dataclasses.fields(pooled.Series):
                np.testing.assert_equal(getattr(s, f.name), getattr(want, f.name))


def test_an_overlay_needs_one_reference_and_one_full_set_count(fitted) -> None:
    parameters, predictions = fitted
    bad = parameters.copy()
    bad.loc[(bad["format"] == "keyword") & (bad["concept"] == "cardiomegaly"), "reference"] = 0.81
    with pytest.raises(ValueError, match=r"^cardiomegaly: the formats have different references$"):
        pooled.panels(bad, predictions, OVERLAY)
    bad = predictions.copy()
    rung_0 = (bad["format"] == "keyword") & (bad["concept"] == "cardiomegaly") & (bad["rung"] == 0)
    bad.loc[rung_0, "U"] += 1
    with pytest.raises(ValueError, match=r"^cardiomegaly: the prevalence needs one rung-0 count U"):
        pooled.panels(parameters, bad, OVERLAY)


def by_gid(ax, gid: str) -> list:
    return [a for a in ax.get_children() if a.get_gid() == gid]


def test_drawn_artists_are_the_plot_inputs(figure, shown) -> None:
    axes = {ax.get_gid(): ax for ax in figure.axes}
    assert [ax.get_gid() for ax in figure.axes if ax.get_visible()] == [
        "cardiomegaly",
        "edema",
        "colour_bar",
    ]
    for i, panel in enumerate(shown):
        ax = axes[panel.concept]
        (p,) = panel.series
        assert ax.get_title() == panel.title
        assert ax.get_xscale() == "log"
        np.testing.assert_allclose(ax.get_xlim(), (10.0, 1e6), rtol=1e-12)
        assert ax.get_ylim() == (0.25, 1.0)
        shown_labels = [t.get_text() for t in ax.get_yticklabels() if t.get_visible()]
        assert bool(shown_labels) == (i == 0)  # AUROC values on the first column only

        (points,) = by_gid(ax, "checkpoints/impression")
        np.testing.assert_array_equal(points.get_offsets(), np.column_stack([p.P, p.auroc]))
        np.testing.assert_array_equal(points.get_array(), p.rung)
        (fit,) = by_gid(ax, "fit/impression")
        np.testing.assert_array_equal(fit.get_xdata(), p.fit[0])
        np.testing.assert_array_equal(fit.get_ydata(), p.fit[1])
        lines = by_gid(ax, "extrapolated/impression")
        assert len(lines) == len(p.extrapolated) == 2
        for line, (xs, ys) in zip(lines, p.extrapolated, strict=True):
            np.testing.assert_array_equal(line.get_xdata(), xs)
            np.testing.assert_array_equal(line.get_ydata(), ys)
        (inflection,) = by_gid(ax, "inflection/impression")
        assert (inflection.get_xdata()[0], inflection.get_ydata()[0]) == p.inflection
        (chance,) = by_gid(ax, "chance")
        assert list(chance.get_ydata()) == [richards.FLOOR] * 2
        (note,) = by_gid(ax, "note/impression")
        assert note.get_text() == p.note

    cardiomegaly, edema = axes["cardiomegaly"], axes["edema"]
    (crossing,) = by_gid(cardiomegaly, "crossing/impression")
    assert (crossing.get_xdata()[0], crossing.get_ydata()[0]) == shown[0].series[0].crossing
    (line,) = by_gid(cardiomegaly, "reference")
    assert list(line.get_ydata()) == [0.8, 0.8]
    (ci,) = by_gid(cardiomegaly, "ci")
    y = ci.get_patch_transform().transform(ci.get_path().vertices)[:, 1]  # data units
    assert (y.min(), y.max()) == pytest.approx((0.78, 0.82), abs=1e-12)
    assert not any(by_gid(edema, gid) for gid in ("crossing/impression", "reference", "ci"))

    bar = axes["colour_bar"]
    assert [t.get_text() for t in bar.get_yticklabels()] == ["100%", "50%", "25%", "12.5%"]
    assert bar.yaxis_inverted()  # rung 0 at the top
    assert "1,200 real images" in bar.get_xlabel().replace("\n", " ")
    assert figure.get_suptitle() == "Synthetic study"
    (legend,) = figure.legends
    assert tuple(t.get_text() for t in legend.get_texts()) == pooled.LEGEND


def test_an_overlay_draws_each_format_in_its_own_style(fitted) -> None:
    shown = pooled.panels(*fitted, OVERLAY)
    figure = pooled.draw(shown, OVERLAY)
    visible = [ax for ax in figure.axes if ax.get_visible()]
    assert [ax.get_gid() for ax in visible] == list(OVERLAY.panels)  # the colour bar is for rungs
    for panel, ax in zip(shown, visible, strict=True):
        gids = [a.get_gid() for a in ax.get_children() if a.get_gid()]
        assert not [g for g in gids if g.startswith("note")]
        for s in panel.series:
            colour = common.FORMAT_COLOUR[s.format]
            (points,) = by_gid(ax, f"checkpoints/{s.format}")
            np.testing.assert_array_equal(points.get_offsets(), np.column_stack([s.P, s.auroc]))
            assert points.get_array() is None  # one colour per format, not by rung
            assert mcolors.to_hex(points.get_facecolor()[0]) == colour.lower()
            (fit,) = by_gid(ax, f"fit/{s.format}")
            np.testing.assert_array_equal(fit.get_ydata(), s.fit[1])
            assert fit.get_color() == colour
        styles = [by_gid(ax, f"fit/{f}")[0].get_linestyle() for f in OVERLAY.formats]
        assert styles == ["-", "--"]
    (legend,) = figure.legends
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels == ["Impression", "Keyword", *pooled.LEGEND[2:]]


def test_save_writes_a_png_and_a_pdf_that_repeats(figure, tmp_path: Path) -> None:
    png, pdf = common.save(figure, RECIPE, tmp_path)
    assert (png.name, pdf.name) == ("figure_a.png", "figure_a.pdf")
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    first = pdf.read_bytes()
    assert first[:5] == b"%PDF-"
    assert b"/CreationDate" not in first  # the date would make every save differ
    common.save(figure, RECIPE, tmp_path)
    assert pdf.read_bytes() == first


def test_save_does_not_log_font_embedding_noise(figure, tmp_path: Path, caplog) -> None:
    fonttools = logging.getLogger("fontTools")
    level = fonttools.level
    with caplog.at_level(logging.WARNING):
        common.save(figure, RECIPE, tmp_path)
    assert [r.getMessage() for r in caplog.records if r.name.startswith("fontTools")] == []
    assert fonttools.level == level  # restored for the rest of the process


def test_the_paper_recipes_load() -> None:
    recipes = load_recipes(REPO / "experiments" / "midl2027" / "figures.yaml")
    assert list(recipes)[:3] == ["figure_a", "figure_c", "extension_heldout"]
    a, c, e = recipes["figure_a"], recipes["figure_c"], recipes["extension_heldout"]
    assert (a.model, a.checkpoints, a.formats) == ("richards_pooled", "all", ("impression",))
    assert (c.model, c.checkpoints, c.formats) == (
        "richards_pooled",
        "matched",
        ("impression", "keyword"),
    )
    assert list(a.panels) == [
        "no_finding",
        "simple_pleural_effusion",
        "atelectasis",
        "cardiomegaly",
        "edema",
        "simple_pneumothorax",
        "pulmonary_congestion",
        "pneumonia",
        "emphysema",
    ]
    assert tuple(a.panels) == select.PUBLISHED
    assert (e.model, e.checkpoints, e.formats) == ("richards_extension", "train", ("impression",))
    assert c.panels == a.panels == e.panels
    for r in (a, c, e):
        assert type(r) is Recipe
        assert (r.columns, r.n_train_images) == (3, 384476)
        assert isinstance(r.size_in, tuple)

    # One all-fits figure per metric, encoder, format and image group, on its metric's y range.
    all_fits = list(recipes.values())[3:]
    ylim = {
        ("kid_power_law", "biovilt"): (-0.225, 6.508),
        ("coverage_richards", "biovilt"): (-0.02, 1.0),
        ("vendi_sigmoid", "biovilt"): (0.0987, 1.7697),
        ("vendi_sigmoid", "chexzero"): (0.0714, 1.2565),
    }
    shown = [(*k, f, g) for k in ylim for f in ("impression", "keyword") for g in ("pos", "neg")]
    assert [(r.model, r.encoder, *r.formats, r.group) for r in all_fits] == shown
    metric = {"kid_power_law": "KID", "coverage_richards": "Coverage"}
    metric |= {"vendi_sigmoid": "Vendi Diversity ({encoder})"}
    conditioning = {"impression": "Report Impression", "keyword": "Keywords"}
    for r in all_fits:
        assert type(r) is AllFitsRecipe
        name = f"allfits_{r.model.split('_')[0]}"
        name += f"_{r.model.split('_')[1]}_{r.encoder}" if r.model == "vendi_sigmoid" else ""
        assert r.name == f"{name}_{r.formats[0]}_{r.group}"
        assert (r.checkpoints, r.panels, r.n_train_images) == ("train", a.panels, 384476)
        assert (r.columns, r.xlim_log10, r.ylim) == (3, (-0.15, 6.4138), ylim[r.model, r.encoder])
        assert isinstance(r.yticks, tuple)
        group = {"pos": "Positive", "neg": "Negative"}[r.group]
        what = metric[r.model].format(encoder=common.ENCODER[r.encoder])
        assert r.title == (
            f"Synthetic {what}, {group}-Conditioned (Conditioning: {conditioning[r.formats[0]]})"
        )


GOOD = """\
f:
  model: richards_pooled
  checkpoints: all
  formats: [impression]
  title: T
  panels: {cardiomegaly: Cardiomegaly}
  n_train_images: 1200
  columns: 1
  size_in: [4, 3]
  xlim_log10: [1, 6]
  ylim: [0.25, 1.0]
  font_pt: 10
  large_font_pt: 11
  dpi: 50
"""


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (GOOD + "  colour: red\n", r"f: missing keys \[\], unknown keys \['colour'\]"),
        (GOOD.replace("  dpi: 50\n", ""), r"f: missing keys \['dpi'\]"),
        (GOOD + "  dpi: 60\n", r"figures\.yaml: repeated key\(s\) \['dpi'\]"),
        (GOOD.replace("[impression]", "[labels]"), r"f: formats must be distinct, from \['imp"),
        (GOOD.replace("[impression]", "[impression, impression]"), "f: formats must be distinct"),
        (GOOD.replace("[impression]", "[]"), "f: formats must be distinct"),
        (GOOD.replace("[impression]", "impression"), "f: formats must be distinct"),
        (GOOD.replace("[impression]", "[[impression]]"), "f: formats must be distinct"),
        (GOOD.replace("checkpoints: all", "checkpoints: some"), "f: checkpoints must be one of"),
        (GOOD.replace("{cardiomegaly: Cardiomegaly}", "{}"), "f: panels must map"),
        ("[]\n", "expected a mapping of figure name to recipe"),
        (GOOD.replace("columns: 1", "columns: 0"), "f: columns must be a positive integer$"),
        (GOOD.replace("columns: 1", "columns: '1'"), "f: columns must be a positive integer$"),
        (GOOD.replace("dpi: 50", "dpi: true"), "f: dpi must be a positive integer$"),
        (GOOD.replace("title: T", "title: ''"), "f: title must be a non-empty string$"),
        (GOOD.replace("size_in: [4, 3]", "size_in: [4]"), "f: size_in must be two positive"),
        (GOOD.replace("size_in: [4, 3]", "size_in: [4, -3]"), "f: size_in must be two positive"),
        (GOOD.replace("ylim: [0.25, 1.0]", "ylim: [1.0, 0.25]"), "f: ylim must be two increasing"),
        (GOOD.replace("xlim_log10: [1, 6]", "xlim_log10: [1, .nan]"), "xlim_log10 must be two"),
        (
            GOOD.replace("font_pt: 10", "font_pt: 0").replace("dpi: 50", "dpi: 5.0"),
            r"f: dpi must be a positive integer; font_pt must be a positive number$",
        ),
    ],
)
def test_bad_recipes_are_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "figures.yaml"
    path.write_text(GOOD)
    assert load_recipes(path)["f"].panels == {"cardiomegaly": "Cardiomegaly"}
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_recipes(path)


def test_a_recipe_can_merge_another_and_override_its_keys(tmp_path: Path) -> None:
    path = tmp_path / "figures.yaml"
    text = GOOD.replace("f:\n", "f: &f\n") + "g:\n  <<: *f\n  title: U\n"
    path.write_text(text)
    recipes = load_recipes(path)
    assert recipes["g"] == dataclasses.replace(recipes["f"], name="g", title="U")
    path.write_text(text + "  title: V\n")
    with pytest.raises(ValueError, match=r"figures\.yaml: repeated key\(s\) \['title'\]"):
        load_recipes(path)


ALL_FITS = GOOD.replace("richards_pooled", "kid_power_law").replace("all\n", "train\n") + (
    "  encoder: biovilt\n  group: pos\n  yticks: [2, 1]\n  note_corner: upper right\n"
)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (ALL_FITS.replace("  group: pos\n", ""), r"f: missing keys \['group'\], unknown keys \[\]"),
        (GOOD + "  group: pos\n", r"f: missing keys \[\], unknown keys \['group'\]"),
        (ALL_FITS.replace("biovilt", "dinov2"), r"f: encoder must be one of \['biovilt', 'chex"),
        (
            ALL_FITS.replace("group: pos", "group: all"),
            r"f: group must be one of \['neg', 'pos'\]$",
        ),
        (ALL_FITS.replace("[2, 1]", "[2]"), "f: yticks must be two positive numbers$"),
        (ALL_FITS.replace("[2, 1]", "[2, 0]"), "f: yticks must be two positive numbers$"),
        (ALL_FITS.replace("upper right", "centre"), r"f: note_corner must be one of \['lower l"),
    ],
)
def test_bad_all_fits_recipes_are_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "figures.yaml"
    path.write_text(ALL_FITS)
    (recipe,) = load_recipes(path).values()
    assert type(recipe) is AllFitsRecipe
    assert (recipe.encoder, recipe.group, recipe.yticks) == ("biovilt", "pos", (2, 1))
    assert recipe.note_corner == "upper right"
    path.write_text(text)
    with pytest.raises(ValueError, match=message):
        load_recipes(path)

"""Render recipes: from which fit a figure is drawn, its panels in order, and its frozen sizes."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from pathlib import Path

from chexscale.analysis import select
from chexscale.analysis.plotting.common import CORNERS, ENCODER, FORMAT_COLOUR
from chexscale.core.io import read_yaml


@dataclass(frozen=True)
class Recipe:
    """How one figure is drawn: from which fit, which panels in which order, at what size."""

    name: str
    model: str  # the `model` named in the fit's manifest.json
    checkpoints: str  # the fit's checkpoint selection, also in its manifest.json
    formats: tuple[str, ...]
    title: str
    panels: Mapping[str, str]  # concept ID -> panel name, in display order
    n_train_images: int  # rung 0, the full real training set: prevalence and colour bar label
    columns: int
    size_in: tuple[float, float]
    xlim_log10: tuple[float, float]
    ylim: tuple[float, float]
    font_pt: float
    large_font_pt: float  # titles, axis labels and the legend
    dpi: int


@dataclass(frozen=True)
class AllFitsRecipe(Recipe):
    """A recipe for the all-fits figure of a distributional fit: also which encoder and image
    group it shows, its y tick steps and the corner of each panel's note."""

    encoder: str
    group: str
    yticks: tuple[float, float]  # major, minor step
    note_corner: str


@dataclass(frozen=True)
class MetricsRecipe:
    """How the metrics figure of one concept is drawn: its AUROC, KID, coverage and Vendi panels,
    each from its own fit; the y range, y tick steps and note corner are per panel."""

    name: str
    concept: str  # concept ID
    concept_name: str  # in the x label
    format: str
    encoder: str  # of the KID, coverage and Vendi panels
    group: str  # of the KID, coverage and Vendi panels
    title: str
    n_train_images: int  # rung 0, the full real training set: the prevalence
    size_in: tuple[float, float]
    xlim_log10: tuple[float, float]
    ylim: Mapping[str, tuple[float, float]]  # by panel
    yticks: Mapping[str, tuple[float, float]]  # by panel: major, minor step
    note_corner: Mapping[str, str]  # by panel
    font_pt: float
    large_font_pt: float  # titles, axis labels and the legend
    dpi: int

    @property
    def columns(self) -> int:
        return 2


ALL_FITS = ("kid_power_law", "coverage_richards", "vendi_sigmoid")  # models drawn as all-fits
GROUPS = ("neg", "pos")
METRICS_PANELS = ("auroc", "kid", "coverage", "vendi")  # the metrics figure's panels, in order


def _text(v: object) -> bool:
    return isinstance(v, str) and bool(v)


def _count(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _number(v: object) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def _size(v: object) -> bool:
    return _number(v) and v > 0


def _sizes(v: object) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_size, v))


def _range(v: object) -> bool:
    return isinstance(v, list) and len(v) == 2 and all(map(_number, v)) and v[0] < v[1]


# What each recipe value must be, checked before anything is drawn.
_VALUES = {
    "model": (_text, "a non-empty string"),
    "title": (_text, "a non-empty string"),
    "n_train_images": (_count, "a positive integer"),
    "columns": (_count, "a positive integer"),
    "dpi": (_count, "a positive integer"),
    "font_pt": (_size, "a positive number"),
    "large_font_pt": (_size, "a positive number"),
    "size_in": (_sizes, "two positive numbers"),
    "xlim_log10": (_range, "two increasing numbers"),
    "ylim": (_range, "two increasing numbers"),
}


def _one_of(options) -> tuple:
    return (lambda v: isinstance(v, str) and v in options), f"one of {list(options)}"


_ALL_FITS_VALUES = {
    "encoder": _one_of(ENCODER),
    "group": _one_of(GROUPS),
    "yticks": (_sizes, "two positive numbers"),
    "note_corner": _one_of(CORNERS),
}


def load_recipes(path: str | Path) -> dict[str, Recipe]:
    """The recipes in a YAML file, by figure name. Missing or unknown keys, and values of the
    wrong kind, are refused."""
    raw = read_yaml(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a mapping of figure name to recipe")
    recipes = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: {name}: expected a mapping")
        all_fits = isinstance(entry.get("model"), str) and entry["model"] in ALL_FITS
        kind = AllFitsRecipe if all_fits else Recipe
        keys = {f.name for f in fields(kind)} - {"name"}
        missing, unknown = sorted(keys - set(entry)), sorted(set(entry) - keys)
        if missing or unknown:
            raise ValueError(f"{path}: {name}: missing keys {missing}, unknown keys {unknown}")
        panels = entry["panels"]
        if not (isinstance(panels, dict) and panels) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in panels.items()
        ):
            raise ValueError(f"{path}: {name}: panels must map concept IDs to panel names")
        formats = entry["formats"]
        if not (
            isinstance(formats, list)
            and formats
            and all(isinstance(f, str) and f in FORMAT_COLOUR for f in formats)
            and len(set(formats)) == len(formats)
        ):
            raise ValueError(
                f"{path}: {name}: formats must be distinct, from {sorted(FORMAT_COLOUR)}"
            )
        if entry["checkpoints"] not in select.CHECKPOINTS:
            raise ValueError(
                f"{path}: {name}: checkpoints must be one of {list(select.CHECKPOINTS)}"
            )
        values = _VALUES | (_ALL_FITS_VALUES if all_fits else {})
        wrong = [f"{k} must be {what}" for k, (ok, what) in values.items() if not ok(entry[k])]
        if wrong:
            raise ValueError(f"{path}: {name}: " + "; ".join(wrong))
        pairs = ("formats", "size_in", "xlim_log10", "ylim", *(("yticks",) if all_fits else ()))
        recipes[name] = kind(name=str(name), **(entry | {k: tuple(entry[k]) for k in pairs}))
    return recipes


def _by_panel(ok) -> object:
    return lambda v: (
        isinstance(v, dict) and list(v) == list(METRICS_PANELS) and all(map(ok, v.values()))
    )


_METRICS_VALUES = {
    "concept": (_text, "a non-empty string"),
    "concept_name": (_text, "a non-empty string"),
    "format": _one_of(FORMAT_COLOUR),
    "encoder": _one_of(ENCODER),
    "group": _one_of(GROUPS),
    "title": (_text, "a non-empty string"),
    "n_train_images": (_count, "a positive integer"),
    "size_in": (_sizes, "two positive numbers"),
    "xlim_log10": (_range, "two increasing numbers"),
    "ylim": (_by_panel(_range), f"two increasing numbers for each of {list(METRICS_PANELS)}"),
    "yticks": (_by_panel(_sizes), f"two positive numbers for each of {list(METRICS_PANELS)}"),
    "note_corner": (
        _by_panel(_one_of(CORNERS)[0]),
        f"one of {list(CORNERS)} for each of {list(METRICS_PANELS)}",
    ),
    "font_pt": (_size, "a positive number"),
    "large_font_pt": (_size, "a positive number"),
    "dpi": (_count, "a positive integer"),
}


def load_metrics_recipes(path: str | Path) -> dict[str, MetricsRecipe]:
    """The metrics figure recipes in a YAML file, by figure name. Missing or unknown keys, and
    values of the wrong kind, are refused; each per-panel value names the panels in order."""
    raw = read_yaml(path)
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"{path}: expected a mapping of figure name to recipe")
    recipes = {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: {name}: expected a mapping")
        keys = {f.name for f in fields(MetricsRecipe)} - {"name"}
        missing, unknown = sorted(keys - set(entry)), sorted(set(entry) - keys)
        if missing or unknown:
            raise ValueError(f"{path}: {name}: missing keys {missing}, unknown keys {unknown}")
        wrong = [
            f"{k} must be {what}" for k, (ok, what) in _METRICS_VALUES.items() if not ok(entry[k])
        ]
        if wrong:
            raise ValueError(f"{path}: {name}: " + "; ".join(wrong))
        pairs = {k: tuple(entry[k]) for k in ("size_in", "xlim_log10")}
        pairs |= {k: {p: tuple(v) for p, v in entry[k].items()} for k in ("ylim", "yticks")}
        recipes[name] = MetricsRecipe(name=str(name), **(entry | pairs))
    return recipes

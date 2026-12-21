"""The `chexscale` command."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

from chexscale.analysis import heldout, plotting, select
from chexscale.analysis.plotting import common, metrics
from chexscale.analysis.plotting.recipes import load_metrics_recipes, load_recipes
from chexscale.analysis.scaling import distributional, extension, pooled
from chexscale.analysis.scaling.models import (
    coverage,
    power_law,
    richards,
    richards_extension,
    vendi,
)
from chexscale.core import locations
from chexscale.core.io import read_csv, sha256

OBSERVATIONS = "observations"  # artifact ID of the released observation tables
INPUTS = ("checkpoint_observations.csv", "exposure.csv", "reference.csv")
SELECTION = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}
GROUPS = ("neg", "pos")
DISTRIBUTIONAL = {  # model: selection and settings
    "kid_power_law": ({"metric": "kid", "encoders": ("biovilt",), "groups": GROUPS}, power_law),
    "coverage_richards": (
        {"metric": "coverage", "encoders": ("biovilt",), "groups": GROUPS},
        coverage,
    ),
    "vendi_sigmoid": (
        {"metric": "vendi_ratio", "encoders": ("biovilt", "chexzero"), "groups": GROUPS},
        vendi,
    ),
}
MODELS = ("richards_pooled", "richards_extension", *DISTRIBUTIONAL)
REPO = Path(__file__).resolve().parents[2]
RECIPES = Path("experiments/midl2027/figures.yaml")  # in REPO
METRICS_RECIPES = Path("experiments/midl2027/metrics.yaml")  # in REPO


def _git_commit(repo: Path = REPO) -> str | None:
    """The commit chexscale runs from, '+dirty' with uncommitted changes; None outside a clone."""

    def git(*args: str) -> str:
        cmd = ["git", "-C", str(repo), *args]
        done = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=10)
        return done.stdout.strip()

    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != repo.resolve():
            return None
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain")
    except (OSError, subprocess.SubprocessError):
        return None
    return commit + ("+dirty" if dirty else "")


def _input_hashes(folder: Path) -> dict[str, str]:
    """sha256 of each input. Refuses files that differ from the folder's MANIFEST.yaml, if any."""
    hashes = {name: sha256(folder / name) for name in INPUTS}
    manifest = folder / "MANIFEST.yaml"
    if manifest.is_file():
        files = yaml.safe_load(manifest.read_text())["files"]
        listed = {Path(f["path"]).name: f["sha256"] for f in files}
        changed = [name for name in INPUTS if name in listed and listed[name] != hashes[name]]
        if changed:
            raise ValueError(f"{folder}: {changed} differ from MANIFEST.yaml; download again")
    return hashes


def _provenance(*packages: str) -> dict:
    """The code and software a result was made with; no host names or paths."""
    return {
        "code": {"chexscale": version("chexscale"), "git_commit": _git_commit()},
        "software": {"python": platform.python_version()}
        | {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", *packages)}
        | {"platform": f"{platform.system()} {platform.machine()}"},
    }


def _new_folder(out: Path) -> Path:
    out = out.expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} exists and is not an empty folder")
    return out


def _write_into(out: Path, write: Callable[[Path], None]) -> None:
    """Run `write` on a folder next to `out`, then move it into place: `out` never holds partial
    results."""
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
    partial.mkdir()
    try:
        write(partial)
        if out.exists():
            out.rmdir()
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise


Split = tuple[pd.DataFrame, pd.DataFrame]


def _richards(
    model: str,
    observations: pd.DataFrame,
    exposure: pd.DataFrame,
    reference: pd.DataFrame,
    held_out: Split | None,
) -> tuple[dict, object, dict[str, pd.DataFrame]]:
    """The selection, settings and tables of a Richards fit; scored if rungs are held out."""
    if model == "richards_pooled":
        settings, scaling = richards.Settings(), pooled
    else:
        settings, scaling = richards_extension.Settings(), extension
    parameters, predictions = scaling.fit(
        observations, exposure, reference, settings=settings, **SELECTION
    )
    tables = {"parameters.csv": parameters, "predictions.csv": predictions}
    if held_out is not None:
        scored = scaling.predict(parameters, *held_out, **SELECTION)
        scored = heldout.support(predictions, scored)
        cells = heldout.cells(scored)
        tables |= {"heldout.csv": scored, "cells.csv": cells}
        tables["macro_rmse.csv"] = heldout.macro_rmse(cells, select.PUBLISHED)
    return SELECTION, settings, tables


def _distributional(
    model: str,
    observations: pd.DataFrame,
    exposure: pd.DataFrame,
    reference: pd.DataFrame,
    held_out: Split | None,
) -> tuple[dict, object, dict[str, pd.DataFrame]]:
    """The selection, settings and tables of a KID, coverage or Vendi fit; scored if rungs are
    held out."""
    selection, curves = DISTRIBUTIONAL[model]
    settings = curves.Settings()
    parameters, thresholds, predictions = distributional.fit(
        observations, exposure, reference, settings=settings, **selection
    )
    tables = {"parameters.csv": parameters, "thresholds.csv": thresholds}
    tables["predictions.csv"] = predictions
    if held_out is not None:
        scored = distributional.predict(parameters, *held_out, **selection)
        scored, cells, macro = distributional.score(predictions, scored, select.PUBLISHED)
        tables |= {"heldout.csv": scored, "cells.csv": cells, "macro_rmse.csv": macro}
    return selection, settings, tables


def fit(
    locations_file: Path, out: Path, checkpoints: str = "all", model: str = "richards_pooled"
) -> None:
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}")
    if checkpoints not in select.CHECKPOINTS:
        raise ValueError(f"checkpoints must be one of {list(select.CHECKPOINTS)}")
    out = _new_folder(out)
    folder = locations.load(locations_file.expanduser())[OBSERVATIONS]
    hashes = _input_hashes(folder)
    observations, exposure, reference = (read_csv(folder / name) for name in INPUTS)
    held_out = None
    if checkpoints == "matched":
        observations, exposure = select.matched(observations, exposure)
    elif checkpoints == "train":
        (observations, exposure), held_out = select.split(observations, exposure)
    if model in DISTRIBUTIONAL:
        fitted = _distributional(model, observations, exposure, reference, held_out)
        selection, settings, tables = fitted
    else:
        selection, settings, tables = _richards(model, observations, exposure, reference, held_out)
    manifest = {
        "model": model,
        "checkpoints": checkpoints,
        "selection": selection,
        "settings": dataclasses.asdict(settings),
        "inputs": {OBSERVATIONS: hashes},
    }
    if held_out is not None:
        manifest |= {"held_out_rungs": list(select.HELD_OUT)}
        manifest |= {"macro_rmse_concepts": list(select.PUBLISHED)}
    manifest |= _provenance()

    def write(folder: Path) -> None:
        for name, table in tables.items():
            table.to_csv(folder / name, index=False)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    _write_into(out, write)
    print(f"wrote {len(tables['parameters.csv'])} curves to {out}")


def _manifest(fit_folder: Path) -> dict:
    manifest = json.loads((fit_folder / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"{fit_folder / 'manifest.json'}: expected a JSON object")
    return manifest


def plot(fit_folder: Path, recipes_file: Path, out: Path) -> None:
    """Draw the recipes drawn from the fit's model and checkpoints; other recipes are skipped."""
    out = _new_folder(out)
    fit_folder, recipes_file = fit_folder.expanduser(), recipes_file.expanduser()
    manifest = _manifest(fit_folder)
    model, checkpoints = manifest.get("model"), manifest.get("checkpoints")
    if model not in MODELS:
        raise ValueError(f"{fit_folder / 'manifest.json'}: model must be one of {list(MODELS)}")
    recipes = load_recipes(recipes_file)
    recipes = {
        name: r for name, r in recipes.items() if (r.model, r.checkpoints) == (model, checkpoints)
    }
    if not recipes:
        raise ValueError(
            f"no figure in {recipes_file} is drawn from a {model} fit of {checkpoints} "
            f"checkpoints ({fit_folder})"
        )
    figure = plotting.FIGURES[model]
    tables = [read_csv(fit_folder / name) for name in figure.TABLES]
    inputs = {name: sha256(fit_folder / name) for name in (*figure.TABLES, "manifest.json")}
    figures = {name: figure.draw(figure.panels(*tables, r), r) for name, r in recipes.items()}

    def write(folder: Path) -> None:
        for name, fig in figures.items():
            r = recipes[name]
            common.save(fig, r, folder)
            record = {"figure": name, "recipe": dataclasses.asdict(r), "inputs": {"fit": inputs}}
            record |= {"font": common.resolved_font(r)} | _provenance("matplotlib")
            (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")

    _write_into(out, write)
    print(f"wrote {', '.join(figures)} to {out}")


def plot_metrics(fits: dict[str, Path], recipes_file: Path, out: Path) -> None:
    """Draw the metrics figures in the recipes file, each panel from its own fit on the training
    rungs; the fits must come from the same observations and hold out the same rungs."""
    out = _new_folder(out)
    fits = {key: folder.expanduser() for key, folder in fits.items()}
    recipes_file = recipes_file.expanduser()
    made_from = set()
    for key, folder in fits.items():
        manifest = _manifest(folder)
        got = manifest.get("model"), manifest.get("checkpoints")
        if got != (metrics.FITS[key], metrics.CHECKPOINTS):
            raise ValueError(
                f"{folder}: the {key} panel is drawn from a {metrics.FITS[key]} fit of "
                f"{metrics.CHECKPOINTS} checkpoints, not a {got[0]} fit of {got[1]} checkpoints"
            )
        made_from.add(json.dumps([manifest.get("inputs"), manifest.get("held_out_rungs")]))
    if len(made_from) != 1:
        raise ValueError("the fits were made from different observations or held-out rungs")
    recipes = load_metrics_recipes(recipes_file)
    tables = {k: [read_csv(f / name) for name in metrics.TABLES] for k, f in fits.items()}
    inputs = {
        k: {name: sha256(f / name) for name in (*metrics.TABLES, "manifest.json")}
        for k, f in fits.items()
    }
    figures = {name: metrics.draw(metrics.panels(tables, r), r) for name, r in recipes.items()}

    def write(folder: Path) -> None:
        for name, fig in figures.items():
            r = recipes[name]
            common.save(fig, r, folder)
            record = {"figure": name, "recipe": dataclasses.asdict(r), "inputs": {"fits": inputs}}
            record |= {"font": common.resolved_font(r)} | _provenance("matplotlib")
            (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")

    _write_into(out, write)
    print(f"wrote {', '.join(figures)} to {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chexscale")
    commands = ap.add_subparsers(dest="command", required=True)
    f = commands.add_parser(
        "fit",
        help="fit the scaling curves and write the results",
        description="Fit one scaling curve per format and concept (and encoder and image group, "
        "for kid_power_law, coverage_richards and vendi_sigmoid) to the `observations` artifact "
        "listed in the locations file; write parameters.csv, predictions.csv and manifest.json "
        "(and thresholds.csv for kid_power_law, coverage_richards and vendi_sigmoid), and with "
        "--checkpoints train also heldout.csv, cells.csv and macro_rmse.csv.",
    )
    f.add_argument(
        "--model",
        choices=MODELS,
        default="richards_pooled",
        help="richards_pooled (default): a Richards curve of exposure; richards_extension: its "
        "plateau, steepness and inflection also change with the concept's unique positive count "
        "U; kid_power_law: per image group (pos, neg), the KID of BioViL-T embeddings as a power "
        "law of exposure whose floor, amplitude and exponent change with U, and as a benchmark "
        "that does not depend on U; coverage_richards: per image group, the coverage of "
        "BioViL-T embeddings as a Richards curve of exposure with floor 0 whose plateau, "
        "steepness and inflection change with U, and as a comparator that does not depend on U; "
        "vendi_sigmoid: per image group, the Vendi ratio of BioViL-T and of CheXzero embeddings "
        "as a logistic curve of exposure whose amplitude, steepness and inflection change with "
        "U, and as a comparator linear in log10 exposure, log10 U and their product",
    )
    f.add_argument(
        "--locations",
        type=Path,
        default=Path("locations.yaml"),
        help="artifact locations file (default: locations.yaml in the current folder)",
    )
    f.add_argument(
        "--checkpoints",
        choices=select.CHECKPOINTS,
        default="all",
        help="all checkpoints (default); matched: those at a rung and step both formats reached; "
        f"train: all but rungs {', '.join(map(str, select.HELD_OUT))}, which are then predicted "
        "and scored",
    )
    f.add_argument("--out", type=Path, required=True, help="new or empty folder for the results")
    p = commands.add_parser(
        "plot",
        help="draw the paper figures from a saved fit",
        description="Draw the figures in the recipes file that are drawn from the fit's model "
        "and checkpoints, from the folder `chexscale fit` wrote; write <figure>.png, "
        "<figure>.pdf and <figure>.json (inputs, recipe, font, versions) for each.",
    )
    p.add_argument("--fit", type=Path, required=True, help="folder written by `chexscale fit`")
    p.add_argument(
        "--recipes",
        type=Path,
        default=REPO / RECIPES,
        help=f"figure recipes (default: {RECIPES} in the chexscale repository)",
    )
    p.add_argument("--out", type=Path, required=True, help="new or empty folder for the figures")
    m = commands.add_parser(
        "plot-metrics",
        help="draw the metrics figure from four saved fits",
        description="Draw the metrics figures in the recipes file: one concept's judge-panel "
        "AUROC, KID, coverage and Vendi ratio, each from the folder `chexscale fit "
        "--checkpoints train` wrote for its model; write <figure>.png, <figure>.pdf and "
        "<figure>.json (inputs, recipe, font, versions) for each.",
    )
    for key, model in metrics.FITS.items():
        m.add_argument(
            f"--{key}", type=Path, required=True, help=f"folder of the {model} fit (train)"
        )
    m.add_argument(
        "--recipes",
        type=Path,
        default=REPO / METRICS_RECIPES,
        help=f"figure recipes (default: {METRICS_RECIPES} in the chexscale repository)",
    )
    m.add_argument("--out", type=Path, required=True, help="new or empty folder for the figures")
    args = ap.parse_args(argv)
    try:
        if args.command == "fit":
            fit(args.locations, args.out, args.checkpoints, args.model)
        elif args.command == "plot":
            plot(args.fit, args.recipes, args.out)
        else:
            fits = {key: getattr(args, key) for key in metrics.FITS}
            plot_metrics(fits, args.recipes, args.out)
    except (LookupError, ValueError, OSError, yaml.YAMLError) as e:
        print(f"chexscale: {e}", file=sys.stderr)
        return 1
    return 0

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

import yaml

from chexscale.analysis import heldout, plotting, select
from chexscale.analysis.scaling import pooled
from chexscale.analysis.scaling.models import richards
from chexscale.core import locations
from chexscale.core.io import read_csv, sha256

OBSERVATIONS = "observations"  # artifact ID of the released observation tables
INPUTS = ("checkpoint_observations.csv", "exposure.csv", "reference.csv")
SELECTION = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}
FIT_FILES = ("parameters.csv", "predictions.csv", "manifest.json")
REPO = Path(__file__).resolve().parents[2]
RECIPES = Path("experiments/midl2027/figures.yaml")  # in REPO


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


def fit(locations_file: Path, out: Path, checkpoints: str = "all") -> None:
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
    settings = richards.Settings()
    parameters, predictions = pooled.fit(
        observations, exposure, reference, settings=settings, **SELECTION
    )
    tables = {"parameters.csv": parameters, "predictions.csv": predictions}
    manifest = {
        "model": "richards_pooled",
        "checkpoints": checkpoints,
        "selection": SELECTION,
        "settings": dataclasses.asdict(settings),
        "inputs": {OBSERVATIONS: hashes},
    }
    if held_out is not None:
        scored = pooled.predict(parameters, *held_out, **SELECTION)
        scored = heldout.support(predictions, scored)
        cells = heldout.cells(scored)
        tables |= {"heldout.csv": scored, "cells.csv": cells}
        tables["macro_rmse.csv"] = heldout.macro_rmse(cells, select.PUBLISHED)
        manifest |= {"held_out_rungs": list(select.HELD_OUT)}
        manifest |= {"macro_rmse_concepts": list(select.PUBLISHED)}
    manifest |= _provenance()

    def write(folder: Path) -> None:
        for name, table in tables.items():
            table.to_csv(folder / name, index=False)
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    _write_into(out, write)
    print(f"wrote {len(parameters)} curves to {out}")


def plot(fit_folder: Path, recipes_file: Path, out: Path) -> None:
    """Draw the recipes drawn from the fit's model and checkpoints; other recipes are skipped."""
    out = _new_folder(out)
    fit_folder, recipes_file = fit_folder.expanduser(), recipes_file.expanduser()
    manifest = json.loads((fit_folder / "manifest.json").read_text())
    if not isinstance(manifest, dict):
        raise ValueError(f"{fit_folder / 'manifest.json'}: expected a JSON object")
    model, checkpoints = manifest.get("model"), manifest.get("checkpoints")
    recipes = plotting.load_recipes(recipes_file)
    recipes = {
        name: r for name, r in recipes.items() if (r.model, r.checkpoints) == (model, checkpoints)
    }
    if not recipes:
        raise ValueError(
            f"no figure in {recipes_file} is drawn from a {model} fit of {checkpoints} "
            f"checkpoints ({fit_folder})"
        )
    parameters, predictions = (read_csv(fit_folder / n) for n in FIT_FILES[:2])
    inputs = {name: sha256(fit_folder / name) for name in FIT_FILES}
    figures = {
        name: plotting.draw(plotting.panels(parameters, predictions, r), r)
        for name, r in recipes.items()
    }

    def write(folder: Path) -> None:
        for name, fig in figures.items():
            r = recipes[name]
            plotting.save(fig, r, folder)
            record = {"figure": name, "recipe": dataclasses.asdict(r), "inputs": {"fit": inputs}}
            record |= {"font": plotting.resolved_font(r)} | _provenance("matplotlib")
            (folder / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n")

    _write_into(out, write)
    print(f"wrote {', '.join(figures)} to {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chexscale")
    commands = ap.add_subparsers(dest="command", required=True)
    f = commands.add_parser(
        "fit",
        help="fit the pooled Richards curves and write the results",
        description="Fit the pooled Richards curves to the `observations` artifact listed in the "
        "locations file; write parameters.csv, predictions.csv and manifest.json, and with "
        "--checkpoints train also heldout.csv, cells.csv and macro_rmse.csv.",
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
    args = ap.parse_args(argv)
    try:
        if args.command == "fit":
            fit(args.locations, args.out, args.checkpoints)
        else:
            plot(args.fit, args.recipes, args.out)
    except (LookupError, ValueError, OSError, yaml.YAMLError) as e:
        print(f"chexscale: {e}", file=sys.stderr)
        return 1
    return 0

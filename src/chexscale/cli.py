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
from importlib.metadata import version
from pathlib import Path

import yaml

from chexscale.analysis.scaling import pooled
from chexscale.analysis.scaling.models import richards
from chexscale.core import locations
from chexscale.core.io import read_csv, sha256

OBSERVATIONS = "observations"  # artifact ID of the released observation tables
INPUTS = ("checkpoint_observations.csv", "exposure.csv", "reference.csv")
SELECTION = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}
REPO = Path(__file__).resolve().parents[2]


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


def fit(locations_file: Path, out: Path) -> None:
    out = out.expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out} exists and is not an empty folder")
    folder = locations.load(locations_file.expanduser())[OBSERVATIONS]
    hashes = _input_hashes(folder)
    checkpoints, exposure, reference = (read_csv(folder / name) for name in INPUTS)
    settings = richards.Settings()
    parameters, predictions = pooled.fit(
        checkpoints, exposure, reference, settings=settings, **SELECTION
    )
    manifest = {
        "model": "richards_pooled",
        "selection": SELECTION,
        "settings": dataclasses.asdict(settings),
        "inputs": {OBSERVATIONS: hashes},
        "code": {"chexscale": version("chexscale"), "git_commit": _git_commit()},
        "software": {"python": platform.python_version()}
        | {pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas")}
        | {"platform": f"{platform.system()} {platform.machine()}"},
    }
    # Write next to `out` and move into place, so `out` never holds partial results.
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(f".{out.name}.{os.getpid()}.partial")
    partial.mkdir()
    try:
        parameters.to_csv(partial / "parameters.csv", index=False)
        predictions.to_csv(partial / "predictions.csv", index=False)
        (partial / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if out.exists():
            out.rmdir()
        partial.rename(out)
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise
    print(f"wrote {len(parameters)} curves to {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chexscale")
    commands = ap.add_subparsers(dest="command", required=True)
    f = commands.add_parser(
        "fit",
        help="fit the pooled Richards curves and write the results",
        description="Fit the pooled Richards curves to the `observations` artifact listed in the "
        "locations file; write parameters.csv, predictions.csv and manifest.json.",
    )
    f.add_argument(
        "--locations",
        type=Path,
        default=Path("locations.yaml"),
        help="artifact locations file (default: locations.yaml in the current folder)",
    )
    f.add_argument("--out", type=Path, required=True, help="new or empty folder for the results")
    args = ap.parse_args(argv)
    try:
        fit(args.locations, args.out)
    except (LookupError, ValueError, OSError) as e:
        print(f"chexscale: {e}", file=sys.stderr)
        return 1
    return 0

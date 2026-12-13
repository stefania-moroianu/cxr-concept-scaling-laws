"""The `chexscale fit` command, end to end on the synthetic study."""

from __future__ import annotations

import dataclasses
import json
import re
import subprocess
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import pytest
import yaml

from chexscale import cli
from chexscale.analysis.scaling import pooled
from chexscale.analysis.scaling.models import richards
from chexscale.core.artifacts import PREDICTIONS, RICHARDS_PARAMETERS
from chexscale.core.io import read_csv, sha256
from tests.analysis.test_pooled import reference, study


@pytest.fixture
def observations(tmp_path: Path) -> Path:
    folder = tmp_path / "data" / "observations"
    folder.mkdir(parents=True)
    obs, exposure = study()
    obs.to_csv(folder / "checkpoint_observations.csv", index=False)
    exposure.to_csv(folder / "exposure.csv", index=False)
    reference().to_csv(folder / "reference.csv", index=False)
    (tmp_path / "locations.yaml").write_text("observations: data/observations\n")
    return folder


def run(tmp_path: Path, out: Path) -> int:
    return cli.main(["fit", "--locations", str(tmp_path / "locations.yaml"), "--out", str(out)])


def test_fit_writes_the_tables_and_a_manifest(observations: Path, tmp_path: Path, capsys) -> None:
    out = tmp_path / "fits"
    assert run(tmp_path, out) == 0
    assert capsys.readouterr().out == f"wrote 4 curves to {out}\n"
    assert sorted(p.name for p in out.iterdir()) == [
        "manifest.json",
        "parameters.csv",
        "predictions.csv",
    ]
    assert not list(tmp_path.glob(".fits.*"))  # nothing partial left behind

    parameters, predictions = pooled.fit(*study(), reference())
    got = RICHARDS_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    pd.testing.assert_frame_equal(got, parameters, check_exact=True)
    got = PREDICTIONS.validate(read_csv(out / "predictions.csv"))
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["model"] == "richards_pooled"
    assert manifest["selection"] == cli.SELECTION
    settings = json.loads(json.dumps(dataclasses.asdict(richards.Settings())))
    assert manifest["settings"] == settings
    assert manifest["inputs"]["observations"] == {
        name: sha256(observations / name) for name in cli.INPUTS
    }
    assert manifest["code"] == {"chexscale": version("chexscale"), "git_commit": cli._git_commit()}
    assert set(manifest["software"]) == {"python", "numpy", "scipy", "pandas", "platform"}


def test_an_empty_output_folder_is_used(observations: Path, tmp_path: Path) -> None:
    (tmp_path / "fits").mkdir()
    assert run(tmp_path, tmp_path / "fits") == 0
    assert (tmp_path / "fits" / "manifest.json").is_file()


def test_errors_are_one_line_and_leave_no_output(
    observations: Path, tmp_path: Path, capsys
) -> None:
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "old.csv").write_text("x\n")
    assert run(tmp_path, taken) == 1
    assert capsys.readouterr().err == f"chexscale: {taken} exists and is not an empty folder\n"
    assert [p.name for p in taken.iterdir()] == ["old.csv"]

    (observations / "reference.csv").unlink()
    assert run(tmp_path, tmp_path / "fits") == 1
    err = capsys.readouterr().err
    assert err.startswith("chexscale: ")
    assert "reference.csv" in err
    assert err.count("\n") == 1
    assert not (tmp_path / "fits").exists()
    assert not list(tmp_path.glob(".fits.*"))


def test_missing_location_entry_is_named(tmp_path: Path, capsys) -> None:
    (tmp_path / "locations.yaml").write_text("other: .\n")
    assert run(tmp_path, tmp_path / "fits") == 1
    assert "no entry for artifact 'observations'" in capsys.readouterr().err


def test_inputs_must_match_the_downloaded_manifest(
    observations: Path, tmp_path: Path, capsys
) -> None:
    files = [{"path": f"observations/{n}", "sha256": sha256(observations / n)} for n in cli.INPUTS]
    files[1]["sha256"] = "0" * 64
    (observations / "MANIFEST.yaml").write_text(yaml.safe_dump({"files": files}))
    assert run(tmp_path, tmp_path / "fits") == 1
    assert "['exposure.csv'] differ from MANIFEST.yaml" in capsys.readouterr().err


def git(repo: Path, *args: str) -> None:
    ident = ["-c", "user.name=test", "-c", "user.email=test" + "@" + "example.com"]
    subprocess.run(["git", *ident, "-C", str(repo), *args], check=True, capture_output=True)


def test_git_commit_marks_changes_and_ignores_other_repos(tmp_path: Path) -> None:
    assert cli._git_commit(tmp_path) is None  # not a clone
    git(tmp_path, "init", "-q")
    (tmp_path / "a.py").write_text("x = 1\n")
    git(tmp_path, "add", "a.py")
    git(tmp_path, "commit", "-q", "-m", "a")
    commit = cli._git_commit(tmp_path)
    assert commit is not None
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    (tmp_path / "b.py").write_text("y = 2\n")  # untracked code counts as a change
    assert cli._git_commit(tmp_path) == commit + "+dirty"
    (tmp_path / "b.py").unlink()
    (tmp_path / "a.py").write_text("x = 2\n")
    assert cli._git_commit(tmp_path) == commit + "+dirty"
    (tmp_path / "sub").mkdir()
    assert cli._git_commit(tmp_path / "sub") is None  # inside another repo, not its root

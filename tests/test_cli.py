"""The `chexscale fit` and `chexscale plot` commands, end to end on the synthetic study."""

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
from chexscale.analysis import heldout, plotting, select
from chexscale.analysis.scaling import pooled
from chexscale.analysis.scaling.models import richards
from chexscale.core.artifacts import CELLS, HELDOUT, MACRO_RMSE, PREDICTIONS, RICHARDS_PARAMETERS
from chexscale.core.io import read_csv, sha256
from tests.analysis.test_plotting import OVERLAY, RECIPE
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


def run(tmp_path: Path, out: Path, *more: str) -> int:
    locations = str(tmp_path / "locations.yaml")
    return cli.main(["fit", "--locations", locations, "--out", str(out), *more])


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
    assert (manifest["model"], manifest["checkpoints"]) == ("richards_pooled", "all")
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


def test_a_matched_fit_uses_only_the_checkpoints_both_formats_reached(
    observations: Path, tmp_path: Path
) -> None:
    obs, exposure = study()
    reached = (exposure["format"] == "impression") | (exposure["step"] <= 1600)
    kept = exposure.loc[reached, "checkpoint_id"]  # keyword stopped at step 1600
    obs = obs[obs["checkpoint_id"].isin(kept)]
    obs.to_csv(observations / "checkpoint_observations.csv", index=False)
    exposure[reached].to_csv(observations / "exposure.csv", index=False)
    out = tmp_path / "fits"
    assert run(tmp_path, out, "--checkpoints", "matched") == 0

    shared = exposure["step"] <= 1600
    obs = obs[obs["checkpoint_id"].isin(exposure.loc[shared, "checkpoint_id"])]
    parameters, predictions = pooled.fit(obs, exposure[shared], reference())
    assert (parameters["n_obs"] == 4 * 5).all()  # 4 rungs x 5 steps, both formats
    got = RICHARDS_PARAMETERS.validate(read_csv(out / "parameters.csv"))
    pd.testing.assert_frame_equal(got, parameters, check_exact=True)
    got = PREDICTIONS.validate(read_csv(out / "predictions.csv"))
    pd.testing.assert_frame_equal(got, predictions, check_exact=True)
    assert json.loads((out / "manifest.json").read_text())["checkpoints"] == "matched"


def test_a_train_fit_scores_the_held_out_rungs(
    observations: Path, tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(select, "PUBLISHED", ("cardiomegaly", "edema"))  # the study's concepts
    out = tmp_path / "fits"
    assert run(tmp_path, out, "--checkpoints", "train") == 0
    assert sorted(p.name for p in out.iterdir()) == [
        "cells.csv",
        "heldout.csv",
        "macro_rmse.csv",
        "manifest.json",
        "parameters.csv",
        "predictions.csv",
    ]

    train, test = select.split(*study())  # the study has rungs 0-3: rung 1 is held out
    parameters, predictions = pooled.fit(*train, reference())
    scored = heldout.support(predictions, pooled.predict(parameters, *test))
    cells = heldout.cells(scored)
    assert (set(predictions["rung"]), set(scored["rung"])) == ({0, 2, 3}, {1})
    for name, contract, want in (
        ("parameters.csv", RICHARDS_PARAMETERS, parameters),
        ("predictions.csv", PREDICTIONS, predictions),
        ("heldout.csv", HELDOUT, scored),
        ("cells.csv", CELLS, cells),
        ("macro_rmse.csv", MACRO_RMSE, heldout.macro_rmse(cells, ["cardiomegaly", "edema"])),
    ):
        got = contract.validate(read_csv(out / name))
        pd.testing.assert_frame_equal(got, want, check_exact=True, obj=name)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["checkpoints"] == "train"
    assert manifest["held_out_rungs"] == [1, 4, 7]
    assert manifest["macro_rmse_concepts"] == ["cardiomegaly", "edema"]


def test_unknown_checkpoints_are_refused(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        run(tmp_path, tmp_path / "fits", "--checkpoints", "some")
    assert "invalid choice: 'some'" in capsys.readouterr().err
    with pytest.raises(
        ValueError, match=r"checkpoints must be one of \['all', 'matched', 'train'\]"
    ):
        cli.fit(tmp_path / "locations.yaml", tmp_path / "fits", "some")
    assert not (tmp_path / "fits").exists()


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


@pytest.fixture
def fitted(observations: Path, tmp_path: Path) -> Path:
    assert run(tmp_path, tmp_path / "fits") == 0
    return tmp_path / "fits"


def write_recipes(path: Path, *recipes: plotting.Recipe) -> Path:
    entries = {}
    for r in recipes:
        entry = dataclasses.asdict(r)
        name = entry.pop("name")
        entries[name] = {k: list(v) if isinstance(v, tuple) else v for k, v in entry.items()}
    path.write_text(yaml.safe_dump(entries, sort_keys=False))
    return path


@pytest.fixture
def recipes(tmp_path: Path) -> Path:
    return write_recipes(tmp_path / "figures.yaml", RECIPE)


def plot(fit: Path, out: Path, recipes: Path | None = None) -> int:
    more = [] if recipes is None else ["--recipes", str(recipes)]
    return cli.main(["plot", "--fit", str(fit), "--out", str(out), *more])


def test_plot_writes_each_figure_with_its_record(
    fitted: Path, recipes: Path, tmp_path: Path, capsys
) -> None:
    capsys.readouterr()
    out = tmp_path / "figures"
    assert plot(fitted, out, recipes) == 0
    assert capsys.readouterr().out == f"wrote figure_a to {out}\n"
    names = sorted(p.name for p in out.iterdir())
    assert names == ["figure_a.json", "figure_a.pdf", "figure_a.png"]
    assert not list(tmp_path.glob(".figures.*"))

    record = json.loads((out / "figure_a.json").read_text())
    assert record["figure"] == "figure_a"
    assert record["recipe"] == json.loads(json.dumps(dataclasses.asdict(RECIPE)))
    assert record["inputs"] == {"fit": {name: sha256(fitted / name) for name in cli.FIT_FILES}}
    assert record["font"] == plotting.resolved_font(RECIPE)
    assert record["code"] == {"chexscale": version("chexscale"), "git_commit": cli._git_commit()}
    assert set(record["software"]) == {
        "python",
        "numpy",
        "scipy",
        "pandas",
        "matplotlib",
        "platform",
    }


def test_plot_errors_are_one_line_and_leave_no_output(
    fitted: Path, recipes: Path, tmp_path: Path, capsys
) -> None:
    capsys.readouterr()
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "old.png").write_bytes(b"")
    assert plot(fitted, taken, recipes) == 1
    assert capsys.readouterr().err == f"chexscale: {taken} exists and is not an empty folder\n"
    assert [p.name for p in taken.iterdir()] == ["old.png"]

    out = tmp_path / "figures"
    bad = write_recipes(tmp_path / "bad.yaml", dataclasses.replace(RECIPE, columns=0))
    assert plot(fitted, out, bad) == 1
    assert capsys.readouterr().err == (
        f"chexscale: {bad}: figure_a: columns must be a positive integer\n"
    )

    manifest = json.loads((fitted / "manifest.json").read_text())
    (fitted / "manifest.json").write_text(json.dumps(manifest | {"model": "other"}))
    assert plot(fitted, out, recipes) == 1
    assert capsys.readouterr().err == (
        f"chexscale: no figure in {recipes} is drawn from a other fit of all checkpoints "
        f"({fitted})\n"
    )

    (fitted / "manifest.json").write_text("[]\n")
    assert plot(fitted, out, recipes) == 1
    assert capsys.readouterr().err == (
        f"chexscale: {fitted / 'manifest.json'}: expected a JSON object\n"
    )
    assert not out.exists()
    assert not list(tmp_path.glob(".figures.*"))


def test_plot_draws_only_the_figures_of_the_fits_model_and_checkpoints(
    fitted: Path, tmp_path: Path, capsys
) -> None:
    other = dataclasses.replace(RECIPE, name="figure_b", model="richards_extension")
    recipes = write_recipes(tmp_path / "figures.yaml", other, RECIPE, OVERLAY)
    assert run(tmp_path, tmp_path / "matched", "--checkpoints", "matched") == 0
    for fit, drawn in ((fitted, "figure_a"), (tmp_path / "matched", "figure_c")):
        capsys.readouterr()
        out = tmp_path / f"figures_{drawn}"
        assert plot(fit, out, recipes) == 0
        assert capsys.readouterr().out == f"wrote {drawn} to {out}\n"
        assert sorted(p.name for p in out.iterdir()) == [
            f"{drawn}.{e}" for e in ("json", "pdf", "png")
        ]


def test_plot_uses_the_paper_recipes_from_any_folder(
    fitted: Path, tmp_path: Path, capsys, monkeypatch
) -> None:
    capsys.readouterr()
    monkeypatch.chdir(tmp_path)  # not the repository: the default must not depend on it
    assert plot(fitted, tmp_path / "figures") == 1  # the synthetic study has two concepts only
    assert capsys.readouterr().err == "chexscale: impression/no_finding: not in the fit\n"
    assert not (tmp_path / "figures").exists()

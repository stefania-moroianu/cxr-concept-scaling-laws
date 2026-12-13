from __future__ import annotations

from pathlib import Path

import pytest

from chexscale.core import locations
from chexscale.core.locations import LocationError


def write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_relative_paths_resolve_against_the_file(tmp_path: Path) -> None:
    (tmp_path / "data" / "a").mkdir(parents=True)
    other = tmp_path / "b"
    other.mkdir()
    locs = locations.load(write(tmp_path / "loc.yaml", f"a: data/a\nb: {other}\n"))
    assert locs["a"] == tmp_path / "data" / "a"
    assert locs["b"] == other
    assert "a" in locs
    assert "c" not in locs


def test_home_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "x").mkdir()
    assert locations.load(write(tmp_path / "loc.yaml", "x: ~/x\n"))["x"] == tmp_path / "x"


def test_file_must_exist(tmp_path: Path) -> None:
    with pytest.raises(LocationError, match="does not exist"):
        locations.load(tmp_path / "missing.yaml")


def test_unknown_id_names_the_id_and_the_file(tmp_path: Path) -> None:
    locs = locations.load(write(tmp_path / "loc.yaml", "a: a\n"))
    with pytest.raises(LocationError, match=r"loc\.yaml: no entry for artifact 'b'"):
        locs["b"]


def test_missing_target_names_the_id(tmp_path: Path) -> None:
    locs = locations.load(write(tmp_path / "loc.yaml", "a: nowhere\n"))
    with pytest.raises(LocationError, match="'a' points to missing"):
        locs["a"]


@pytest.mark.parametrize("text", ["- a\n- b\n", "a: 3\n", "a:\n", "a: ''\n"])
def test_malformed_file_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(LocationError, match="expected a mapping"):
        locations.load(write(tmp_path / "loc.yaml", text))


def test_repeated_id_is_refused(tmp_path: Path) -> None:
    with pytest.raises(LocationError, match=r"loc\.yaml: repeated artifact ID\(s\) \['a'\]"):
        locations.load(write(tmp_path / "loc.yaml", "a: x\nb: y\na: z\n"))


def test_relative_paths_resolve_against_a_linked_file(tmp_path: Path) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "work" / "data").mkdir(parents=True)
    target = write(tmp_path / "real" / "loc.yaml", "a: data\n")
    (tmp_path / "work" / "loc.yaml").symlink_to(target)
    assert locations.load(tmp_path / "work" / "loc.yaml")["a"] == tmp_path / "work" / "data"

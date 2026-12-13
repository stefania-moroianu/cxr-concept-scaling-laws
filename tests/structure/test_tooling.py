"""Tool versions that are pinned in two places stay in step."""

from __future__ import annotations

import re
import tomllib

from tests.structure.guard import REPO


def test_precommit_ruff_matches_lock() -> None:
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    locked = {p["name"]: p["version"] for p in lock["package"]}["ruff"]
    hooks = (REPO / ".pre-commit-config.yaml").read_text()
    pinned = set(re.findall(r"ruff==([\w.]+)", hooks))
    assert pinned == {locked}, f".pre-commit-config.yaml pins ruff {pinned}, uv.lock has {locked}"

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from chexscale.core import locations

LOCATIONS = Path(__file__).resolve().parents[1] / "locations.yaml"


@pytest.fixture(scope="session")
def artifact() -> Callable[[str], Path]:
    """Folder of a released artifact, from locations.yaml.

    Only release tests use it, and they run only when selected (`-m release`), so a missing entry
    fails them rather than skipping: a run that tested nothing must not pass.
    """
    if not LOCATIONS.is_file():
        pytest.fail(f"no {LOCATIONS.name}: copy locations.example.yaml and edit it")
    locs = locations.load(LOCATIONS)

    def folder(artifact_id: str) -> Path:
        if artifact_id not in locs:
            pytest.fail(f"{LOCATIONS.name} has no entry for {artifact_id!r}")
        return locs[artifact_id]

    return folder

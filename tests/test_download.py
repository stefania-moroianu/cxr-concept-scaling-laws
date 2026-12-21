"""The downloaded dataset against its MANIFESTs: every listed file, by size and sha256.

Needs the `observations` and `richards_pooled_dec06` artifacts in locations.yaml.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from chexscale.core.io import read_yaml, sha256

pytestmark = pytest.mark.release


def _manifest(artifact: Callable[[str], Path], bundle: str) -> Path:
    if bundle == "observations":
        return artifact("observations") / "MANIFEST.yaml"
    return artifact("richards_pooled_dec06").parent / "MANIFEST.yaml"


@pytest.mark.parametrize("bundle", ["observations", "historical"])
def test_downloaded_files_match_their_manifests(
    artifact: Callable[[str], Path], bundle: str
) -> None:
    manifest = _manifest(artifact, bundle)
    root = manifest.parent.parent  # MANIFEST paths start at the download's top folder
    files = read_yaml(manifest)["files"]
    bad = []
    for entry in files:
        path = root / entry["path"]
        if not path.is_file():
            bad.append(f"missing: {entry['path']}")
        elif path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            bad.append(f"differs: {entry['path']}")
    assert files, f"{manifest} lists no files"
    assert not bad, (
        f"{len(bad)} of {len(files)} files in {manifest} do not match; download again:\n"
        + "\n".join(bad)
    )

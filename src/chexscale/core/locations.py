"""Where artifacts are on this machine.

Code refers to artifacts by ID. A per-machine, untracked `locations.yaml` maps each ID to a local
path; `locations.example.yaml` is the template. Relative paths are relative to the file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml


class LocationError(LookupError):
    """An artifact ID has no usable location."""


class _UniqueKeys(yaml.SafeLoader):
    """A YAML loader that refuses repeated keys instead of keeping the last."""


def _mapping(loader: _UniqueKeys, node: yaml.MappingNode, deep: bool = False) -> dict:
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value]
    repeated = sorted({str(k) for k in keys if keys.count(k) > 1})
    if repeated:
        raise LocationError(f"repeated artifact ID(s) {repeated}")
    return loader.construct_mapping(node, deep)


_UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


@dataclass(frozen=True)
class Locations:
    source: Path
    paths: Mapping[str, Path]

    def __contains__(self, artifact_id: object) -> bool:
        return artifact_id in self.paths

    def __getitem__(self, artifact_id: str) -> Path:
        if artifact_id not in self.paths:
            raise LocationError(f"{self.source}: no entry for artifact {artifact_id!r}")
        path = self.paths[artifact_id]
        if not path.exists():
            raise LocationError(f"{self.source}: {artifact_id!r} points to missing {path}")
        return path


def load(path: str | Path) -> Locations:
    source = Path(path)
    if not source.is_file():
        raise LocationError(f"location file {source} does not exist")
    try:
        entries = yaml.load(source.read_text(), Loader=_UniqueKeys) or {}
    except LocationError as e:
        raise LocationError(f"{source}: {e}") from None
    if not isinstance(entries, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in entries.items()
    ):
        raise LocationError(f"{source}: expected a mapping of artifact ID to path")
    base = source.absolute().parent  # the file's own folder, also when it is a symlink
    return Locations(source, {k: base / Path(v).expanduser() for k, v in entries.items()})

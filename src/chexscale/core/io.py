"""Reading tables without changing their values; YAML without repeated keys; file checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import yaml

# pandas 3 parses floats exactly by default and deprecates the option; older versions need it.
_EXACT = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV so that every float equals the value that was written."""
    return pd.read_csv(path, **_EXACT)


class _UniqueKeys(yaml.SafeLoader):
    """A YAML loader that refuses repeated keys instead of keeping the last. A merge (`<<: *x`)
    still fills in the keys the mapping does not give itself."""


MERGE = "tag:yaml.org,2002:merge"


def _mapping(loader: _UniqueKeys, node: yaml.MappingNode, deep: bool = False) -> dict:
    keys = [loader.construct_object(k, deep=deep) for k, _ in node.value if k.tag != MERGE]
    repeated = sorted({str(k) for k in keys if keys.count(k) > 1})
    if repeated:
        raise ValueError(f"repeated key(s) {repeated}")
    return loader.construct_mapping(node, deep)


_UniqueKeys.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping)


def read_yaml(path: str | Path) -> object:
    """Parse a YAML file; a repeated key raises ValueError rather than silently keeping the last."""
    try:
        return yaml.load(Path(path).read_text(), Loader=_UniqueKeys)
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from None


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

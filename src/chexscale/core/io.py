"""Reading tables without changing their values; file checksums."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

# pandas 3 parses floats exactly by default and deprecates the option; older versions need it.
_EXACT = {} if int(pd.__version__.split(".")[0]) >= 3 else {"float_precision": "round_trip"}


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV so that every float equals the value that was written."""
    return pd.read_csv(path, **_EXACT)


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

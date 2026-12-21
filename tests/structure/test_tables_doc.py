"""docs/tables.md lists the columns of every contract in chexscale.core.artifacts, in order, and
describes each column, either among the shared columns or in its table's section."""

from __future__ import annotations

import re

import pytest

from chexscale.core import artifacts
from tests.structure.guard import REPO

DOC = REPO / "docs" / "tables.md"
SHARED = "Columns several tables share"
CONTRACTS = {c.name: c for c in vars(artifacts).values() if isinstance(c, artifacts.Contract)}


def sections(text: str, level: str) -> dict[str, str]:
    """Each heading of the level (`##` or `###`) and its text, up to the next heading of any
    level."""
    parts = re.split(r"^(#+) (.+)\n", text, flags=re.M)
    return {
        title: body
        for hashes, title, body in zip(parts[1::3], parts[2::3], parts[3::3], strict=True)
        if hashes == level
    }


def listed(section: str) -> list[str]:
    """The columns of a section's `Columns:` paragraph, in order."""
    (paragraph,) = re.findall(r"^Columns: (.*?)\.\n(?:\n|$)", section, flags=re.M | re.S)
    return re.findall(r"`([^`]+)`", paragraph)


def described(section: str) -> list[str]:
    """The columns a section's bullets describe (`- `a`, `b`: ...`), and those of the table it is
    like (`as `cells` with ...`)."""
    heads = re.findall(r"^- (`[^`]+`(?:, `[^`]+`)*):", section, flags=re.M)
    own = [name for head in heads for name in re.findall(r"`([^`]+)`", head)]
    like = re.search(r"\bas `(\w+)` with\b", section)
    return own + (described(TABLES[like.group(1)]) if like else [])


TEXT = DOC.read_text()
TABLES = sections(TEXT, "###")
SHARED_COLUMNS = described(sections(TEXT, "##")[SHARED])


def test_every_contract_has_a_section() -> None:
    assert sorted(TABLES) == sorted(CONTRACTS)


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_the_section_lists_the_contracts_columns(name: str) -> None:
    assert listed(TABLES[name]) == CONTRACTS[name].names


@pytest.mark.parametrize("name", sorted(CONTRACTS))
def test_each_column_is_described(name: str) -> None:
    """A table's section may describe a shared column again, more precisely."""
    own = described(TABLES[name])
    assert set(own) <= set(CONTRACTS[name].names), "describes columns the table does not have"
    missing = set(CONTRACTS[name].names) - set(own) - set(SHARED_COLUMNS)
    assert not missing, f"{sorted(missing)} are described neither here nor among the shared"


def test_shared_columns_are_columns_of_several_tables() -> None:
    assert len(SHARED_COLUMNS) == len(set(SHARED_COLUMNS))
    for column in SHARED_COLUMNS:
        tables = [c.name for c in CONTRACTS.values() if column in c.names]
        assert len(tables) > 1, f"{column} is in {tables}; describe it in its table's section"


def test_a_changed_contract_is_caught() -> None:
    contract = CONTRACTS["cells"]
    renamed = artifacts.Contract(
        "cells",
        (*contract.columns[:-1], artifacts.Column("rmse_heldout", "float")),
        contract.key,
    )
    assert listed(TABLES["cells"]) != renamed.names
    assert set(renamed.names) - set(described(TABLES["cells"])) - set(SHARED_COLUMNS)

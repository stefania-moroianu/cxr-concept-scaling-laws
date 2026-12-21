"""The paths, make targets and variables, and chexscale subcommands and models that the
instruction files, README.md and docs/ name exist, so that none of them goes stale unnoticed."""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
from pathlib import Path

import pytest

from chexscale import cli
from chexscale.analysis import select
from tests.structure.guard import REPO

FENCE = re.compile(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```", re.M | re.S)  # also in list items
PLACEHOLDER = re.compile(r"<[^<>]*>")
SOURCE = (".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".lock", ".cfg", ".sh")  # repo files
ROOTS = ("src", "tests", "experiments", "docs", ".github")  # always checked, even if renamed
NOT_IN_REPO = {
    "locations.yaml": "each user writes their own from locations.example.yaml",
    "MANIFEST.yaml": "a file of the downloaded dataset",
}
CHOICES = {"MODEL": cli.MODELS, "CHECKPOINTS": select.CHECKPOINTS}  # make variables
OPTIONS = {"--model": cli.MODELS, "--checkpoints": select.CHECKPOINTS}  # chexscale options


def repo_files() -> list[str]:
    """Every file and folder of the repo, relative and in POSIX form, skipping hidden folders and
    caches (the venv among them)."""
    found = []
    for root, dirs, files in os.walk(REPO):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "__pycache__")
        here = Path(root).relative_to(REPO)
        found += [(here / name).as_posix() for name in (*dirs, *files)]
    return found


FILES = repo_files()
FOLDERS = {Path(f).name for f in FILES if (REPO / f).is_dir()}
INSTRUCTIONS = sorted(
    REPO / f
    for f in FILES
    if f.endswith("/AGENTS.md") or f in ("AGENTS.md", "README.md") or f.startswith("docs/")
)


def snippets(text: str) -> list[str]:
    """The inline code spans of a markdown text and the lines of its fenced blocks, without
    comments."""
    lines = [line for block in FENCE.findall(text) for line in block.splitlines()]
    spans = re.findall(r"`([^`]+)`", FENCE.sub("", text))
    return [" ".join(s.split()) for s in (*spans, *(line.split(" #")[0] for line in lines))]


def words(snippet: str) -> list[str]:
    """A snippet's shell words, with each `<placeholder>` emptied to `<>`."""
    snippet = PLACEHOLDER.sub("<>", snippet)
    try:
        return shlex.split(snippet)
    except ValueError:
        return snippet.split()


def makefile() -> tuple[set[str], set[str]]:
    """The Makefile's targets and variables."""
    text = (REPO / "Makefile").read_text()
    targets = set(re.findall(r"^([a-z][\w-]*):", text, re.M))
    variables = set(re.findall(r"\$\((\w+)\)", text))
    variables |= set(re.findall(r"^(\w+)\s*[?:]?=", text, re.M))
    return targets, variables


def is_subcommand(name: str) -> bool:
    """`chexscale <name> --help` succeeds."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            cli.main([name, "--help"])
        except SystemExit as e:
            return e.code == 0
    return False


def is_repo_path(word: str) -> bool:
    """A word names a repo file or folder: a source file name, or a path whose first folder is a
    repo folder (a dataset ID such as `owner/name` is not)."""
    if re.search(r"[<>~@:*{}$]", word) or word.startswith(("-", "http")) or word in NOT_IN_REPO:
        return False
    if "/" in word:
        return word.split("/")[0] in (*ROOTS, *FOLDERS)
    return word.endswith(SOURCE)


def path_problem(token: str, folder: Path) -> str | None:
    """Why a path names nothing in the repo, or None. It is tried from the instruction file's
    folder, then the repo root, then as the end of any repo path."""
    name = token.rstrip("/")
    if (folder / name).exists() or (REPO / name).exists():
        return None
    if any(f == name or f.endswith("/" + name) for f in FILES):
        return None
    return f"{token} does not exist"


def problems(path: Path, text: str) -> list[str]:
    """Every name in `text` (the instruction file at `path`) that does not exist."""
    targets, variables = makefile()
    found = []
    for snippet in snippets(text):
        ws = words(snippet)
        for i, w in enumerate(ws):
            after = ws[i + 1] if i + 1 < len(ws) else ""
            if w == "make" and after and "=" not in after and after not in targets:
                found.append(f"make target {after!r} is not in the Makefile")
            if w == "chexscale" and after and after[0] != "-" and not is_subcommand(after):
                found.append(f"{after!r} is not a chexscale subcommand")
            if i and ws[i - 1] in OPTIONS and w not in OPTIONS[ws[i - 1]]:
                found.append(f"{ws[i - 1]} {w!r} is not one of {list(OPTIONS[ws[i - 1]])}")
            key, eq, value = w.partition("=")
            if eq and re.fullmatch(r"[A-Z]+", key):
                if "make" in ws[:i] and key not in variables:
                    found.append(f"make variable {key} is not in the Makefile")
                if key in CHOICES and value not in CHOICES[key]:
                    found.append(f"{key}={value!r} is not one of {list(CHOICES[key])}")
                w = value
            if is_repo_path(w) and (problem := path_problem(w, path.parent)):
                found.append(problem)
    return [f"{path.relative_to(REPO)}: {p}" for p in found]


@pytest.mark.parametrize("path", INSTRUCTIONS, ids=lambda p: p.relative_to(REPO).as_posix())
def test_every_name_in_the_instructions_exists(path: Path) -> None:
    assert problems(path, path.read_text()) == []


def test_the_instructions_are_found() -> None:
    names = {p.relative_to(REPO).as_posix() for p in INSTRUCTIONS}
    assert {"AGENTS.md", "README.md", "src/chexscale/analysis/AGENTS.md", "docs/tables.md"} <= names


def test_the_root_instructions_point_to_each_nested_one() -> None:
    root = (REPO / "AGENTS.md").read_text()
    nested = [p for p in INSTRUCTIONS if p.name == "AGENTS.md" and p.parent != REPO]
    assert nested
    for p in nested:
        assert f"`{p.relative_to(REPO).as_posix()}`" in root


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("`src/chexscale/gone.py`", "src/chexscale/gone.py does not exist"),
        ("see (`gone.py`)", "gone.py does not exist"),
        ("`make deploy`", "make target 'deploy' is not in the Makefile"),
        ("```bash\nmake fit WHERE=x\n```", "make variable WHERE is not in the Makefile"),
        ("1. Run\n\n   ```bash\n   make deploy\n   ```\n", "make target 'deploy' is not in"),
        ("`make fit MODEL=logistic`", "MODEL='logistic' is not one of"),
        ("`make fit CHECKPOINTS=late OUT=<folder>`", "CHECKPOINTS='late' is not one of"),
        ("`chexscale refit`", "'refit' is not a chexscale subcommand"),
        ("`chexscale fit --model logistic`", "--model 'logistic' is not one of"),
        ("`make test T=tests/structure/test_gone.py`", "tests/structure/test_gone.py does not"),
    ],
)
def test_stale_names_are_found(text: str, problem: str) -> None:
    (found,) = problems(REPO / "AGENTS.md", text)
    assert found.startswith(f"AGENTS.md: {problem}")


@pytest.mark.parametrize(
    "text",
    [
        "`make fit MODEL=kid_power_law CHECKPOINTS=train OUT=<folder>`",
        '```bash\ntime make test T="-m release -v"   # about 4 minutes\n```',
        "`chexscale plot-metrics`, `chexscale fit --checkpoints matched`",
        "`scaling/models/`, `models/vendi.py`, `docs/tables.md`, `locations.yaml`, `.venv`",
        "`parameters.csv`, `<figure>.png`, `~/data/x`, `stanfordmimi/x` (a dataset), `n_seeds`",
    ],
)
def test_names_that_exist_pass(text: str) -> None:
    assert problems(REPO / "src" / "chexscale" / "analysis" / "AGENTS.md", text) == []

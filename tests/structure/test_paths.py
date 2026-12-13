"""Machine-path, Slurm-account and private-token rules of the repo guard.

Paths, hostnames and accounts belong in an untracked per-machine config or in launcher variables,
never in code, configs or tests. The real cluster names live only in the private tokens file
(see guard.py); these tests use made-up values and a temporary tokens file.
"""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path

import pytest

from tests.structure import guard

DEMO_PATH = "/" + "gpfs/demo/user1"
HOST = "login01" + ".example.org"
TOKENS = "# made-up private tokens\n" + "\n".join(["demoacct", "demo", HOST, DEMO_PATH]) + "\n"
SBATCH = "#SBATCH"


def rules(line: str, tokens: guard.Tokens = guard.NO_TOKENS, rel: str = "script.sh") -> set[str]:
    return {f.rule for f in guard.check_content(rel, (line + "\n").encode(), tokens=tokens)}


@pytest.fixture
def tokens(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> guard.Tokens:
    path = tmp_path / "guard_tokens.txt"
    path.write_text(TOKENS)
    monkeypatch.setenv(guard.TOKENS_ENV, str(path))
    loaded = guard.load_tokens()
    assert loaded is not None
    return loaded


@pytest.mark.parametrize(
    "line",
    [
        f"ROOT={DEMO_PATH}/data.csv",
        f'out = Path("{DEMO_PATH}/out")',
        f"cp x /{'scratch'}/x",
        f"source /{'home'}/someone/envs/py312/bin/activate",
        f"open file://{DEMO_PATH}/x",
        json.dumps({"out": f"{DEMO_PATH}/x"}).replace("/", "\\/"),  # JSON-escaped slashes
        "see " + urllib.parse.quote(f"{DEMO_PATH}/x", safe=""),  # URL-encoded
        f"rsync -a host:{DEMO_PATH}/ .",
    ],
)
def test_absolute_path_is_caught(line: str) -> None:
    assert "machine-path" in rules(line)


@pytest.mark.parametrize(
    "line",
    [
        'out = f"{root}/data/fit_tables"',
        "out = Path(cfg.output_dir) / 'scratch' / 'run1'",
        "see https://example.org/data/demo/notes for background",
        "source: ${WORK_HERE}/backup/fit_tables/raw/x.csv",
        "DATA ?= $(HOME)/data/cxr",
        "cd ~/data/cxr-concept-scaling-research-artifacts",
        "#!/usr/bin/env bash",
        "write to /tmp/out/x and /dev/null",
        "src/chexscale/core/artifacts.py and tests/structure/guard.py",
        "--out <staging dir>/<bundle>/MANIFEST.yaml",
        "mu = 0.5 + (H - 0.5) / [1 + nu exp(-k x)]^(1/nu)",
    ],
)
def test_relative_and_system_paths_pass(line: str) -> None:
    assert rules(line) == set()


@pytest.mark.parametrize(
    "line",
    [
        SBATCH + " --account=myproject",
        SBATCH + " -A myproject",
        SBATCH + " -Amyproject",
        SBATCH + ' --account="myproject"',
        "sr" + "un --account myproject python x.py",
    ],
)
def test_literal_slurm_account_is_caught(line: str) -> None:
    assert "slurm-account" in rules(line)


@pytest.mark.parametrize(
    "line",
    [
        SBATCH + " -A ${SLURM_ACCOUNT}",
        SBATCH + " --account=$SLURM_ACCOUNT",
        SBATCH + ' --account="${SLURM_ACCOUNT}"',
        SBATCH + " --array=0-3",
    ],
)
def test_slurm_account_variable_passes(line: str) -> None:
    assert rules(line) == set()


@pytest.mark.parametrize(
    "line",
    [
        "echo DEMOACCT_dir",  # case-insensitive
        "user=xdemoacctx",  # long tokens match inside words
        json.dumps({"log": "user:\ndemoacct ran"}),  # JSON escape glued to the token
        "see vscode://file%2Fdemoacct%2Fx",  # URL encoding glued to the token
        SBATCH + " -Ademo",  # short token glued to an option letter
        "partition demo2",  # short token next to a digit
        f"ssh {HOST.upper()}",
        f"rsync {HOST}:x .",
    ],
)
def test_private_token_is_caught(tokens: guard.Tokens, line: str) -> None:
    assert "private-token" in rules(line, tokens)


@pytest.mark.parametrize("line", ["a demonstration", "the democratic process", "plain text"])
def test_short_token_needs_a_boundary(tokens: guard.Tokens, line: str) -> None:
    assert "private-token" not in rules(line, tokens)


def test_private_token_in_file_name(tokens: guard.Tokens) -> None:
    assert "private-token" in rules("x", tokens, rel="notes/demoacct_runs.md")


def test_tokens_file_comments_and_case(tmp_path: Path) -> None:
    parsed = guard.parse_tokens("# comment\n\n  DemoAcct  \nab\n")
    assert parsed.long == ("demoacct",)
    assert parsed.hit("x DEMOACCT y")
    assert parsed.hit("ab-1")
    assert not parsed.hit("# comment")


def test_token_rule_is_skipped_without_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv(guard.TOKENS_ENV, str(tmp_path / "absent.txt"))
    assert guard.load_tokens() is None
    clean = tmp_path / "clean.md"
    clean.write_text("demoacct\n")
    assert guard.main([str(clean)]) == 0
    assert "token rule skipped" in capsys.readouterr().err


def test_env_var_tokens_reach_the_cli(tokens: guard.Tokens, tmp_path: Path) -> None:
    dirty = tmp_path / "run.sh"
    dirty.write_text("echo demoacct\n")
    assert guard.main([str(dirty)]) == 1

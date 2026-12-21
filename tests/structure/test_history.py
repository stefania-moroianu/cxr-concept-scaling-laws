"""Guard over git history: commit identities, every blob a commit adds, and what a push covers.

Each test builds a small repository in a temporary folder. Emails and IDs are assembled at run
time, so this file contains none literally. Every value is made up.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.structure import guard

DICOM_ID = "-".join(["1a2b3c4d"] * 5)
NOREPLY = "1234+someone" + "@users.noreply.github.com"
PERSONAL = "someone" + "@" + "example.com"
WEB_FLOW = guard.WEB_FLOW_COMMITTER
ZERO = "0" * 40
# The temporary repositories ignore the machine's git config (hooks, signing, default branch) and
# its identity; `commit` sets each commit's author and committer.
GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "a",
    "GIT_AUTHOR_EMAIL": NOREPLY,
    "GIT_COMMITTER_NAME": "c",
    "GIT_COMMITTER_EMAIL": NOREPLY,
}


class Repo:
    def __init__(self, root: Path) -> None:
        root.mkdir()
        self.root = root
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str, **env: str) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=self.root,
            env={**os.environ, **GIT_ENV, **env},
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    def commit(
        self,
        files: dict[str, str] | None = None,
        *,
        delete: tuple[str, ...] = (),
        author: str = NOREPLY,
        committer: str | None = None,
        stage: bool = True,
    ) -> str:
        for rel, content in (files or {}).items():
            (self.root / rel).write_text(content)
        for rel in delete:
            (self.root / rel).unlink()
        if stage:
            self.git("add", "-A")
        self.git(
            "commit", "-q", "--allow-empty", "-m", "c",
            GIT_AUTHOR_EMAIL=author, GIT_COMMITTER_EMAIL=committer or author,
        )  # fmt: skip
        return self.git("rev-parse", "HEAD")


@pytest.fixture(autouse=True)
def made_up_tokens(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch):
    path = tmp_path_factory.mktemp("tokens") / "guard_tokens.txt"
    path.write_text("demoacct\n")
    monkeypatch.setenv(guard.TOKENS_ENV, str(path))
    for var in ("PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF", "PRE_COMMIT_LOCAL_BRANCH"):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path / "repo")


def history(repo: Repo, commits: list[str] | None = None) -> list[guard.Finding]:
    commits = guard.all_commits(repo.root) if commits is None else commits
    return guard.scan_history(commits, repo.root, guard.load_tokens())


def rules(found: list[guard.Finding]) -> set[str]:
    return {f.rule for f in found}


# --- blobs ----------------------------------------------------------------------------------------


def test_a_file_committed_then_deleted_is_caught(repo: Repo) -> None:
    first = repo.commit({"ids.txt": DICOM_ID + "\n"})
    repo.commit(delete=("ids.txt",))
    assert guard.scan(guard.repo_files(repo.root), repo.root, tokens=guard.load_tokens()) == []
    found = history(repo)
    blob = repo.git("rev-parse", f"{first}:ids.txt")
    assert [(f.path, f.rule) for f in found] == [(f"{blob[:12]}:ids.txt", "credentialed-id")]


def test_a_file_changed_in_the_pushed_range_is_caught(repo: Repo) -> None:
    base = repo.commit({"notes.md": "x\n"})
    head = repo.commit({"notes.md": DICOM_ID + "\n"})
    commits, _ = guard.commits_for_range(f"{base}..{head}", repo.root)
    assert rules(history(repo, commits)) == {"credentialed-id"}


def test_a_private_token_in_an_old_version_is_caught(repo: Repo) -> None:
    repo.commit({"run.sh": "echo demoacct\n"})
    repo.commit({"run.sh": "echo $ACCOUNT\n"})
    assert rules(history(repo)) == {"private-token"}


def test_a_file_added_in_a_merge_is_caught(repo: Repo) -> None:
    repo.commit({"a.md": "x\n"})
    repo.git("checkout", "-q", "-b", "side")
    repo.commit({"b.md": "y\n"})
    repo.git("checkout", "-q", "main")
    repo.commit({"c.md": "z\n"})
    repo.git("merge", "-q", "--no-commit", "--no-ff", "side")
    merge = repo.commit({"ids.txt": DICOM_ID + "\n"})
    assert len(repo.git("log", "-1", "--format=%P", merge).split()) == 2
    assert rules(history(repo, [merge])) == {"credentialed-id"}


def test_symlinks_and_submodules_in_history_are_blocked(repo: Repo) -> None:
    (repo.root / "link").symlink_to("a.md")
    (repo.root / "far").symlink_to("/" + "gpfs/demo/user1/table.txt")
    commit = repo.commit({"a.md": "x\n"})
    repo.git("update-index", "--add", "--cacheinfo", f"160000,{commit},vendored")
    repo.commit(stage=False)
    found = {(f.path.split(":", 1)[1], f.rule) for f in history(repo)}
    assert found == {
        ("link", "symlink"),
        ("far", "symlink"),
        ("far", "machine-path"),  # the target is scanned too
        ("vendored", "file-type"),
    }


# --- commit identities ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("author", "committer", "flagged"),
    [
        (NOREPLY, NOREPLY, []),
        (NOREPLY.upper(), NOREPLY, []),
        (NOREPLY, WEB_FLOW, []),  # GitHub's own identity for web edits and merges
        (PERSONAL, NOREPLY, ["author"]),
        (NOREPLY, PERSONAL, ["committer"]),
        (PERSONAL, PERSONAL, ["author", "committer"]),
        (WEB_FLOW, WEB_FLOW, ["author"]),  # allowed only as the committer
    ],
)
def test_commit_identity(repo: Repo, author: str, committer: str, flagged: list[str]) -> None:
    commit = repo.commit({"a.md": "x\n"}, author=author, committer=committer)
    found = history(repo)
    assert [f.detail.split()[0] for f in found] == flagged
    assert all(f.rule == "commit-identity" and f.path == f"commit {commit[:12]}" for f in found)


def test_identity_findings_print_only_the_domain(repo: Repo, capsys) -> None:
    repo.commit({"a.md": "x\n"}, author=PERSONAL)
    assert guard.main(["--all-history"], root=repo.root) == 1
    err = capsys.readouterr().err
    assert "...@" + "example.com" in err
    assert PERSONAL not in err  # CI logs must not repeat the address


# --- ranges ---------------------------------------------------------------------------------------


def test_a_range_covers_only_the_new_commits(repo: Repo) -> None:
    base = repo.commit({"a.md": "x\n"}, author=PERSONAL)  # already on the remote
    head = repo.commit({"b.md": "y\n"})
    commits, note = guard.commits_for_range(f"{base}..{head}", repo.root)
    assert (commits, note) == ([head], None)
    assert history(repo, commits) == []


@pytest.mark.parametrize("start", ["", ZERO, "f" * 40], ids=["none", "zeros", "unknown"])
def test_an_unknown_start_scans_all_history(repo: Repo, start: str) -> None:
    first = repo.commit({"a.md": "x\n"})
    head = repo.commit({"b.md": "y\n"})
    commits, note = guard.commits_for_range(f"{start}..{head}", repo.root)
    assert commits == [head, first]
    assert "scanning all history" in note


def test_a_force_push_scans_all_history_of_the_new_tip(repo: Repo) -> None:
    old = repo.commit({"a.md": "x\n"}, author=PERSONAL)  # the remote's tip before the push
    repo.git("checkout", "-q", "--orphan", "clean")
    new = repo.commit({"a.md": "x\n"})
    commits, note = guard.commits_for_range(f"{old}..{new}", repo.root)
    assert commits == [new]
    assert "not an ancestor" in note


def test_a_branch_deletion_scans_nothing(repo: Repo) -> None:
    head = repo.commit({"a.md": "x\n"}, author=PERSONAL)
    commits, note = guard.commits_for_range(f"{head}..{ZERO}", repo.root)
    assert commits == []
    assert "branch deletion" in note


def test_the_range_end_must_be_a_commit(repo: Repo) -> None:
    repo.commit({"a.md": "x\n"})
    with pytest.raises(SystemExit, match="is not a commit"):
        guard.commits_for_range("HEAD..nope", repo.root)


# --- command line ---------------------------------------------------------------------------------


def test_pre_push_scans_from_and_to_ref(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> None:
    base = repo.commit({"a.md": "x\n"}, author=PERSONAL)  # already pushed: not scanned again
    head = repo.commit({"b.md": "y\n"})
    monkeypatch.setenv("PRE_COMMIT_FROM_REF", base)
    monkeypatch.setenv("PRE_COMMIT_TO_REF", head)
    assert guard.main(["--pre-push"], root=repo.root) == 0
    monkeypatch.setenv("PRE_COMMIT_TO_REF", repo.commit({"ids.txt": DICOM_ID + "\n"}))
    assert guard.main(["--pre-push"], root=repo.root) == 1


def test_pre_push_without_to_ref_uses_the_local_branch_then_head(
    repo: Repo, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo.commit({"a.md": "x\n"})
    repo.git("checkout", "-q", "-b", "dirty")
    repo.commit({"ids.txt": DICOM_ID + "\n"})
    repo.git("checkout", "-q", "main")
    assert guard.main(["--pre-push"], root=repo.root) == 0  # HEAD is the clean main
    monkeypatch.setenv("PRE_COMMIT_LOCAL_BRANCH", "dirty")
    assert guard.main(["--pre-push"], root=repo.root) == 1


def test_all_history_includes_other_branches(repo: Repo) -> None:
    repo.commit({"a.md": "x\n"})
    repo.git("checkout", "-q", "-b", "side")
    repo.commit({"ids.txt": DICOM_ID + "\n"})
    repo.git("checkout", "-q", "main")
    assert guard.main(["--range", "HEAD"], root=repo.root) == 0
    assert guard.main(["--all-history"], root=repo.root) == 1

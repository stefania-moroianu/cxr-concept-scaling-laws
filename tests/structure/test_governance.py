"""Data-governance guard: the repository is clean, and each rule catches a planted violation.

Forbidden strings are assembled at run time, so this file never contains one literally and the guard
needs no exemption for its own tests. Every value is made up.
"""

from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from tests.structure import guard

HEX = "1a2b3c4d"
DICOM_ID = "-".join([HEX] * 5)
DICOM_40 = HEX * 5
CHEXPERT_PATH = "patient" + "12345/study1/view1_frontal.jpg"
MIMIC_SUBJECT = "p1" + "0000032"
MIMIC_STUDY = "s5" + "0414267"
EFFUSION = "pleural eff" + "usion"
REPORT_LINE = (
    f"Mild cardio{'megaly'}. Small left {EFFUSION} with adjacent atel{'ectasis'} at the base."
)
HEADER = "IMPRES" + "SION"
PROSE = "four words of text"
B64 = base64.b64encode(bytes(range(256)) * 2).decode()
PNG = b"\x89PNG\r\n\x1a\n\0\0"
NO_TOKENS = guard.NO_TOKENS


def rules(
    tmp_path: Path, rel: str, content: str | bytes, mode: str = "repo", allowed=None
) -> set[str]:
    raw = content.encode() if isinstance(content, str) else content
    found = guard.check_content(rel, raw, mode=mode, tokens=NO_TOKENS, allowed=allowed or {})
    return {f.rule for f in found}


def test_repository_passes_guard() -> None:
    findings = guard.scan(guard.repo_files())
    assert not findings, "\n".join(map(str, findings))


def test_no_private_names_in_the_repository() -> None:
    assert not (guard.REPO / "tests/structure/blocked_tokens.txt").exists()
    assert guard.REPO not in guard.tokens_path().parents  # the private list lives outside git


@pytest.mark.parametrize(
    ("rel", "content", "rule"),
    [
        # credentialed IDs, including the forms \b missed
        ("data/ids.txt", DICOM_ID + "\n", "credentialed-id"),
        ("data/ids.txt", DICOM_ID.upper() + "\n", "credentialed-id"),
        ("data/names.txt", f"{DICOM_ID}_synthetic.png\n", "credentialed-id"),
        ("data/names.txt", f"img_{DICOM_ID}.png\n", "credentialed-id"),
        ("data/names.txt", DICOM_ID.replace("-", "_") + "\n", "credentialed-id"),
        ("notes.md", f"dicom key {DICOM_40}\n", "credentialed-id"),
        (f"out/{DICOM_40}.txt", "x\n", "credentialed-id"),
        (f"out/{DICOM_ID}_0.txt", "x\n", "credentialed-id"),
        ("data/ids.txt", CHEXPERT_PATH + "\n", "credentialed-id"),
        ("data/ids.txt", CHEXPERT_PATH.replace("/", "_") + "\n", "credentialed-id"),
        ("data/ids.txt", CHEXPERT_PATH.capitalize() + "\n", "credentialed-id"),
        ("notes.md", f"see folder {MIMIC_SUBJECT}\n", "credentialed-id"),
        ("notes.md", f"{MIMIC_SUBJECT}_{MIMIC_STUDY}\n", "credentialed-id"),
        ("conf.json", json.dumps({"subject" + "_id": int(MIMIC_SUBJECT[1:])}), "credentialed-id"),
        # per-image tables and records
        ("tables/agg.csv", "concept,dicom" + "_id,auroc\na,b,0.5\n", "credentialed-table"),
        ("tables/agg.csv", "﻿dicom" + "_id,prob\nx,1\n", "credentialed-table"),
        ("tables/agg.csv", "dicom" + "_id;prob\nx;1\n", "credentialed-table"),
        ("tables/agg.csv", "# exported\ndicom" + "_id,prob\nx,1\n", "credentialed-table"),
        ("tables/agg.csv", "idx,report" + "_text\n0,y\n", "credentialed-table"),
        ("tables/agg.csv", "idx,imagePath\n0,y\n", "credentialed-table"),
        ("tables/agg.csv", "idx,tar_path\n0,y\n", "credentialed-table"),
        ("tables/agg.tsv", "concept\timpression\nx\ty\n", "credentialed-table"),
        ("tables/agg.tsv", "PatientID\tprob\nx\t1\n", "credentialed-table"),
        ("tables/big.csv", "concept,value\n" + "a,1\n" * 5_001, "credentialed-table"),
        ("rec.json", json.dumps([{"dicom" + "_id": "x"}]), "credentialed-table"),
        ("rec.jsonl", json.dumps({"prompt": PROSE}) + "\n", "credentialed-table"),
        ("rec.json", json.dumps({"rows": [{"caption": [PROSE]}]}), "credentialed-table"),
        # report text, in every text file
        ("README.md", HEADER + ": no acute process\n", "report-text"),
        ("README.md", HEADER.capitalize() + ": no acute process\n", "report-text"),
        ("notes.txt", f"Case 3. {HEADER}: see above\n", "report-text"),
        ("notes.md", "Indic" + "ation: cough\n", "report-text"),
        ("conf.py", "x = 1  # Find" + "ings: lungs clear here\n", "report-text"),
        ("tables/prompts.txt", REPORT_LINE + "\n", "report-text"),
        ("prompts.py", f'PROMPT = "{REPORT_LINE}"\n', "report-text"),
        ("prompts.json", json.dumps({"p": REPORT_LINE}) + "\n", "report-text"),
        ("prompts.md", f"1. Mild cardio{'megaly'}.\n", "report-text"),
        (
            "notes.txt",
            "The lungs are" + " clear without focal air" + "space disease. Heart size is normal.\n",
            "report-text",
        ),
        ("min.json", json.dumps({"a": "x" * 2000, "p": REPORT_LINE}) + "\n", "report-text"),
        # deny by default: no docs/assets exemption, content not trusted
        ("figures/fig1.png", PNG, "file-type"),
        ("docs/assets/fig1.png", (DICOM_ID + "\n").encode(), "file-type"),
        ("docs/assets/supp.pdf", b"%PDF-1.7\n", "file-type"),
        ("docs/assets/plot.svg", "<svg></svg>\n", "file-type"),
        ("tables/agg.csv", "concept,auroc\na,0.5\n", "file-type"),
        ("weights/model.safetensors", b"\0\0\0", "file-type"),
        ("cache/embeddings.npy", b"\x93NUMPY\0", "file-type"),
        ("misc/blob.dat", b"\0\x01\x02", "file-type"),
        ("misc/blob.deflate", b"x\xda\xcb\xc9\xff\xfe", "file-type"),  # not UTF-8, no NUL
        ("big.md", "x" * 1_000_001, "size"),
        # notebooks and embedded payloads
        ("nb.ipynb", json.dumps({"cells": [{"outputs": [{"text": "1"}]}]}), "notebook"),
        (
            "nb.ipynb",
            json.dumps(
                {"cells": [{"source": [], "attachments": {"x.png": {"image/png": "QQ=="}}}]}
            ),
            "embedded-data",
        ),
        ("README.md", "![x](data:" + "image/png;base64,QUJD)\n", "embedded-data"),
        ("notes.txt", B64 + "\n", "embedded-data"),
        # secrets
        (".env", "X=1\n", "secret"),
        (".env.local", "X=1\n", "secret"),
        ("deploy/server.pem", "x\n", "secret"),
        ("conf.py", 'token = "' + "hf_" + "a" * 34 + '"\n', "secret"),
        ("key.txt", "-----BEGIN " + "RSA PRIVATE KEY-----\n", "secret"),
        ("ci.sh", "export GL=" + "glpat-" + "Ab1" * 8 + "\n", "secret"),
        ("ci.sh", "wandb " + "login " + "0f" * 20 + "\n", "secret"),
        ("conf.yaml", "auth_token: " + "Zx9" * 6 + "\n", "secret"),
        ("conf.py", 'DB_PASSWORD = "' + "s3cr" * 5 + '"\n', "secret"),
        ("CITATION.md", "contact " + "someone" + "@" + "example.org\n", "personal-data"),
    ],
)
def test_rule_catches_planted_violation(
    tmp_path: Path, rel: str, content: str | bytes, rule: str
) -> None:
    assert rule in rules(tmp_path, rel, content)


@pytest.mark.parametrize(
    ("rel", "content"),
    [
        ("data/fixture.txt", "dicom_key\n00000000-00000000-00000000-00000000-00000000\n"),
        ("data/fixture.txt", "patient00000/study1/view1_frontal.jpg\n"),
        ("data/fixture.txt", "p10000000/s50000000\n"),
        ("concepts.txt", "Cardiomegaly, Pleural Effusion, Pneumothorax, Atelectasis, No Finding\n"),
        ("hash.txt", "sha256:" + "0123456789abcdef" * 4 + "\n"),
        ("Makefile", "REVISION ?= " + "4d07f0ca" * 5 + "\n"),  # a git SHA, not near "dicom"
        ("README.md", "clone with git@github.com:owner/repo.git\n"),
        ("README.md", "by 1234+someone" + "@users.noreply.github.com\n"),
        ("big.md", "x" * 1_000_000),
        ("guard.py", "findings: list[Finding] = []\n"),
        ("guard.py", "def f(findings: list[str], comparison: str) -> None: ...\n"),
        ("doc.md", 'the "impression" format, the impression-format prompts\n'),
        ("tok.py", "tok = AutoTokenizer.from_pretrained(name)\n"),
        ("tok.py", 'TOKENS_ENV = "SOME_GUARD_TOKENS"\n'),
        ("conf.json", json.dumps({"impression": "tables/raw", "format_display": "Report impr"})),
        ("conf.json", json.dumps({"inputs": {"path": "${ROOT}/frozen/obs.csv"}})),
        ("conf.json", json.dumps({"tokens_sha256": "ab12" * 16})),
    ],
)
def test_allowed_content_passes(tmp_path: Path, rel: str, content: str | bytes) -> None:
    assert rules(tmp_path, rel, content) == set()


AGGREGATE_HEADER = (
    "format,prompt_format,label_idx,label_name,rung,step,x0_impression,H_impression,"
    "impression_fit_set,objective_historical_reported,prompt_idx,n_pos_eval,q_real\n"
)


def test_aggregate_headers_pass_in_dataset_mode(tmp_path: Path) -> None:
    content = AGGREGATE_HEADER + "impression,impression,0,No_Finding,0,94,1,0.9,a,b,3,43,0.8\n"
    assert rules(tmp_path, "historical/fit.csv", content, mode="dataset") == set()


def test_dataset_mode_drops_git_rules_keeps_content_rules(tmp_path: Path) -> None:
    big = "concept,value\n" + "a,1\n" * 5_001
    assert rules(tmp_path, "obs/big.csv", big, mode="dataset") == set()
    assert rules(tmp_path, "obs/big.md", "x" * 1_000_001, mode="dataset") == set()
    assert rules(tmp_path, "obs/fig.png", PNG, mode="dataset") == set()
    for rel, content, rule in [
        ("obs/ids.csv", "dicom" + "_id,prob\nx,1\n", "credentialed-table"),
        ("obs/ids.txt", DICOM_ID + "\n", "credentialed-id"),
        ("obs/p.json", json.dumps({"p": REPORT_LINE}), "report-text"),
        ("obs/x.json", json.dumps({"out": "/" + "gpfs/demo/user1/x"}), "machine-path"),
        ("obs/k.txt", "hf_" + "a" * 34 + "\n", "secret"),
    ]:
        assert rule in rules(tmp_path, rel, content, mode="dataset"), rel


def test_check_file_rejects_unknown_mode(tmp_path: Path) -> None:
    path = tmp_path / "a.md"
    path.write_text("x\n")
    with pytest.raises(ValueError, match="mode"):
        guard.check_file(path, "a.md", mode="bogus")


def test_allow_list_needs_the_current_sha256(tmp_path: Path) -> None:
    listed = {"docs/assets/fig1.png": hashlib.sha256(PNG).hexdigest()}
    assert rules(tmp_path, "docs/assets/fig1.png", PNG, allowed=listed) == set()
    changed = rules(tmp_path, "docs/assets/fig1.png", PNG + b"\1", allowed=listed)
    assert changed == {"allow-list", "file-type"}


def test_allow_list_file_parses(tmp_path: Path) -> None:
    path = tmp_path / "allowed_files.txt"
    path.write_text("# comment\n" + "ab" * 32 + "  docs/assets/fig1.png\n")
    assert guard.load_allowed(path) == {"docs/assets/fig1.png": "ab" * 32}
    assert guard.load_allowed(guard.ALLOWED_FILES) is not None


def test_symlinks_are_blocked_and_their_target_scanned(tmp_path: Path) -> None:
    link = tmp_path / "data_link.csv"
    link.symlink_to("/" + "gpfs/demo/user1/missing_ids.txt")  # dangling
    found = {f.rule for f in guard.check_file(link, "data_link.csv", tokens=NO_TOKENS)}
    assert found == {"symlink", "machine-path"}
    dataset = guard.check_file(link, "data_link.csv", mode="dataset", tokens=NO_TOKENS)
    assert {f.rule for f in dataset} == {"machine-path"}


def test_repo_files_lists_symlinks(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "a.md").write_text("x\n")
    (tmp_path / "dangling").symlink_to(tmp_path / "missing")
    names = {p.name for p in guard.repo_files(tmp_path)}
    assert names == {"a.md", "dangling"}


def test_scan_names_dataset_files_relative_to_the_folder(tmp_path: Path) -> None:
    (tmp_path / "bundle" / "obs").mkdir(parents=True)
    (tmp_path / "bundle" / "obs" / "ids.txt").write_text(DICOM_ID + "\n")
    found = guard.scan([tmp_path / "bundle"], mode="dataset", tokens=NO_TOKENS)
    assert [f.path for f in found] == ["obs/ids.txt"]


def test_cli_exit_code(tmp_path: Path) -> None:
    clean, dirty = tmp_path / "clean.md", tmp_path / "dirty.txt"
    clean.write_text("nothing to see\n")
    dirty.write_text(DICOM_ID + "\n")
    assert guard.main([str(clean)]) == 0
    assert guard.main([str(clean), str(dirty)]) == 1
    assert guard.main(["--mode", "dataset", str(tmp_path)]) == 1


def test_hooks_cover_symlinks_and_pushes() -> None:
    config = (guard.REPO / ".pre-commit-config.yaml").read_text()
    assert "types_or: [file, symlink]" in config
    assert "--pre-push" in config
    assert "stages: [pre-push]" in config
    assert "default_install_hook_types: [pre-commit, pre-push]" in config


def test_ci_scans_pushed_history() -> None:
    workflow = (guard.REPO / ".github/workflows/checks.yml").read_text()
    assert "fetch-depth: 0" in workflow
    assert "guard.py --range" in workflow
    assert "secrets.GUARD_TOKENS" in workflow

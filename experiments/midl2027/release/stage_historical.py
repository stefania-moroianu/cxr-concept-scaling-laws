"""Stage historical artifacts for release: copy, strip internal references, verify, manifest.

Historical artifacts are the record of what the paper ran, so their values ship as they were. What
goes is every reference to a file that is not released:

- the scrub turns absolute paths and hostnames into placeholders such as `${ROOT}/...`, and the
  private rules rename further internal paths and replace listed strings;
- the strip then removes every CSV column and JSON entry whose value refers to a file that is not
  released: a path (it contains a placeholder or starts with a listed internal prefix), a text
  naming a file that is not in the bundle, or a sha256 that is not the hash of a released file as
  released; plus listed columns and keys. A record in a JSON list that refers to one goes whole,
  and containers the strip empties go too.

Nothing else changes, and this script proves it:

- CSV: the same rows and the original header without the stripped columns; every other cell equal
  to the original with the scrub and replacements applied.
- JSON: the parsed original, transformed, equals the parsed copy, and no two keys collide.
- Other text: the transformed original equals the copy. Files the transform leaves alone are
  byte-for-byte copies.
- No staged file contains a placeholder, a sha256 other than those of released files (and those
  the rules keep), or a string the rules forbid, and the repo guard (dataset mode) finds no
  credentialed IDs, report text, paths, identity tokens or secrets.

The staged bundle is replaced only if every check passes. The spec is a YAML file:

    bundle: <name>
    spec_version: 1
    artifacts:
      - id: <id>
        description: <text>
        root: <NAME>            # a directory given as --root NAME=<dir>
        source_dir: <dir under the root>
        dest_dir: <bundle>/<dir>
        include: [<glob>, ...]  # relative to source_dir; each must match a file

The rules file is private too (it names what is being hidden):

    replace: [[<old>, <new>], ...]  # literal, in order, after the scrub, to every string
    internal_prefixes: [<text>, ...] # a string starting with one is a path to an internal file
    keep_hashes_under: [<text>, ...] # JSON entries whose key starts with one keep their sha256
    drop_keys: [<key>, ...]         # JSON keys removed at any depth
    drop_columns: [<name>, ...]     # CSV columns removed
    forbid: [<text>, ...]           # must not appear in any staged file (case-insensitive)

Scrub rules are arguments, so no machine path is written to a file:

    python experiments/midl2027/release/stage_historical.py --spec <spec.yaml> \\
        --root <NAME>=<dir> [--root ...] \\
        --scrub-prefix '<abs prefix>=${NAME}' [--scrub-prefix ...] \\
        [--scrub-regex '<regex>=${HOST}'] [--rules <rules.yaml>] \\
        --out <staging dir>

It writes `<out>/<bundle>/...` with `<out>/<bundle>/MANIFEST.yaml`, and exits non-zero if any
check fails.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import shutil
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from tests.structure import guard  # noqa: E402

# Columns whose values derive from the credentialed test-mini cohort (aggregates only).
TEST_MINI_COLUMN = re.compile(
    r"^(n_eval|n_pos_eval|n_neg_eval|n_pos|n_neg|real_reference\w*|q_real\w*)$"
)
CODE = ["experiments/midl2027/release/stage_historical.py", "tests/structure/guard.py"]
SHA256 = re.compile(r"[0-9a-f]{64}")
FILE_NAME = re.compile(
    r"[\w.*{}-]+\.(?:csv|json|jsonl|txt|py|npy|npz|yaml|yml|sh|md|pt|pth|safetensors|parquet|pkl)\b"
)
SHA256_IN_TEXT = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_text(path: Path) -> str:
    with path.open(newline="") as fh:  # keep line endings as they are
        return fh.read()


def write_text(path: Path, text: str) -> None:
    with path.open("w", newline="") as fh:
        fh.write(text)


def _split_rule(rule: str) -> tuple[str, str]:
    """PATTERN=REPLACEMENT; the pattern may contain '=', the placeholder may not."""
    key, sep, value = rule.rpartition("=")
    if not sep or not key:
        raise SystemExit(f"rule must look like PATTERN=REPLACEMENT: {rule!r}")
    return key, value


def _split_root(root: str) -> tuple[str, str]:
    """NAME=DIR; the directory may contain '='."""
    name, sep, path = root.partition("=")
    if not sep or not name:
        raise SystemExit(f"--root must look like NAME=DIR: {root!r}")
    return name, path


class Transform:
    def __init__(self, prefixes: list[str], regexes: list[str], rules: dict) -> None:
        self.scrub: list[tuple[re.Pattern[str], str]] = []
        pairs = [_split_rule(p) for p in prefixes]
        for prefix, repl in sorted(pairs, key=lambda kv: -len(kv[0])):  # longest prefix first
            prefix = prefix.rstrip("/")
            self.scrub.append((re.compile(r"(?<![\w.-])" + re.escape(prefix) + r"(?![\w-])"), repl))
        for rule in regexes:
            pattern, repl = _split_rule(rule)
            self.scrub.append((re.compile(pattern), repl))
        self.placeholders = sorted({_split_rule(r)[1] for r in prefixes + regexes})
        self.replace = [(str(a), str(b)) for a, b in rules.get("replace", [])]
        self.internal = tuple(str(p) for p in rules.get("internal_prefixes", []))
        self.keep_under = tuple(str(p) for p in rules.get("keep_hashes_under", []))
        self.drop = frozenset(rules.get("drop_keys", []))
        self.drop_columns = frozenset(rules.get("drop_columns", []))
        self.forbid = [str(t).lower() for t in rules.get("forbid", [])]
        self.released: set[str] = set()  # sha256 of the files staged as byte-for-byte copies
        self.names: set[str] = set()  # base names of the files in the bundle
        self.kept: set[str] = set()  # sha256 values kept under keep_hashes_under

    def text(self, text: str) -> str:
        for pattern, repl in self.scrub:
            text = pattern.sub(lambda _m, r=repl: r, text)
        for old, new in self.replace:
            text = text.replace(old, new)
        return text

    def internal_ref(self, s: str) -> bool:
        """A transformed string that names an internal file: a path, or the hash of one."""
        return (
            any(p in s for p in self.placeholders)
            or s.startswith(self.internal)
            or (SHA256.fullmatch(s) is not None and s not in self.released)
            or any(name not in self.names for name in FILE_NAME.findall(s))
        )

    def _kept_hash(self, key: str, value: object) -> bool:
        return (
            isinstance(value, str)
            and SHA256.fullmatch(value) is not None
            and key.startswith(self.keep_under)
            and bool(self.keep_under)
        )

    def json(self, obj: object, problems: list[str], where: str, dropped: list[int]) -> object:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            out_list = []
            for v in obj:
                before = dropped[0]
                w = self.json(v, problems, where, dropped)
                record_refers = isinstance(v, dict) and dropped[0] > before
                if (isinstance(w, str) and self.internal_ref(w)) or record_refers or _emptied(v, w):
                    dropped[0] = before + 1
                    continue
                out_list.append(w)
            return out_list
        if isinstance(obj, dict):
            out: dict[str, object] = {}
            for k, v in obj.items():
                if k in self.drop:
                    dropped[0] += 1
                    continue
                key = self.text(k)
                w = self.json(v, problems, where, dropped)
                if self._kept_hash(key, w):
                    self.kept.add(str(w))
                elif (
                    self.internal_ref(key)
                    or (isinstance(w, str) and self.internal_ref(w))
                    or _emptied(v, w)
                ):
                    dropped[0] += 1
                    continue
                if key in out:
                    problems.append(f"{where}: JSON keys collide after the transform: {key!r}")
                out[key] = w
            return out
        return obj


def _emptied(before: object, after: object) -> bool:
    return isinstance(after, dict | list) and not after and bool(before)


def render(src: Path, rel: str, t: Transform) -> tuple[str, dict, list[str]]:
    """The transformed text of a file, the changes it counts, and any problems."""
    problems: list[str] = []
    changed: dict[str, int] = {}
    original = read_text(src)
    staged = t.text(original)
    if src.suffix == ".json":
        parsed = json.loads(original)
        dropped = [0]
        want = t.json(parsed, problems, rel, dropped)
        if dropped[0]:
            staged = json.dumps(want, indent=2) + "\n"
            changed["<dropped_keys>"] = dropped[0]
        if json.loads(staged) != want:
            problems.append(f"{rel}: parsed JSON differs beyond the transform")
        n = sum(1 for a, b in zip(_strings(parsed), _strings(want), strict=False) if a != b)
        if n and not dropped[0]:
            changed["<strings>"] = n
    elif src.suffix == ".csv":
        ra = list(csv.reader(io.StringIO(original)))
        rb = list(csv.reader(io.StringIO(staged)))
        if len(ra) != len(rb) or any(len(a) != len(b) for a, b in zip(ra, rb, strict=True)):
            return staged, changed, [f"{rel}: the scrub changed the CSV's shape"]
        header = rb[0] if rb else []
        drop = {c for c in header if c in t.drop_columns}
        for j, col in enumerate(header):
            if col not in drop and any(t.internal_ref(row[j]) for row in rb[1:]):
                drop.add(col)
        keep = [j for j, col in enumerate(header) if col not in drop]
        for i, (row_a, row_b) in enumerate(zip(ra, rb, strict=True)):
            for j in keep:
                if row_a[j] != row_b[j]:
                    if t.text(row_a[j]) != row_b[j]:
                        problems.append(f"{rel}: row {i} column {header[j]} changed beyond it")
                    elif i:
                        changed[header[j]] = changed.get(header[j], 0) + 1
        if drop:
            buf = io.StringIO()
            eol = "\r\n" if original.split("\n", 1)[0].endswith("\r") else "\n"
            writer = csv.writer(buf, lineterminator=eol)
            writer.writerows([row[j] for j in keep] for row in rb)
            staged = buf.getvalue()
            changed["<dropped_columns>"] = len(drop)
            back = list(csv.reader(io.StringIO(staged)))
            if back != [[row[j] for j in keep] for row in rb]:
                problems.append(f"{rel}: CSV differs beyond the transform")
    return staged, changed, problems


def stage_file(src: Path, dst: Path, rel: str, t: Transform) -> tuple[str, dict, list[str]]:
    """Write the transformed copy; return its transform, changed counts and problems."""
    staged, changed, problems = render(src, rel, t)
    if staged == read_text(src):
        shutil.copyfile(src, dst)
        if sha256(dst) != sha256(src):
            problems.append(f"{rel}: copy differs from the source")
        return "copy", changed, problems
    write_text(dst, staged)
    dropped = "<dropped_keys>" in changed or "<dropped_columns>" in changed
    return ("redact" if dropped else "scrub"), changed, problems


def _strings(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in [k, *_strings(v)]]
    return []


def check_staged(path: Path, rel: str, t: Transform, hashes: set[str] | None) -> list[str]:
    """Forbidden strings, placeholders, unreleased hashes (unless `hashes` is None), guard."""
    raw = path.read_bytes().decode("utf-8", errors="replace")
    text = raw.lower()
    problems = [f"{rel}: contains a forbidden string" for f in t.forbid if f in text][:1]
    problems += [f"{rel}: contains the placeholder {p}" for p in t.placeholders if p in raw][:1]
    if hashes is not None:
        unknown = set(SHA256_IN_TEXT.findall(raw)) - hashes
        if unknown:
            problems.append(f"{rel}: {len(unknown)} sha256 value(s) of files not released")
    return problems + [str(f) for f in guard.check_file(path, rel, mode="dataset")]


def test_mini_columns(path: Path) -> list[str]:
    if path.suffix != ".csv":
        return []
    with path.open(newline="") as fh:
        header = next(csv.reader(fh), [])
    return [c for c in header if TEST_MINI_COLUMN.match(c)]


def expand(source_dir: Path, patterns: list[str]) -> list[Path]:
    files = {p.relative_to(source_dir).as_posix(): p for p in source_dir.rglob("*") if p.is_file()}
    picked = [
        p for rel, p in sorted(files.items()) if any(fnmatch.fnmatch(rel, pat) for pat in patterns)
    ]
    missing = [pat for pat in patterns if not fnmatch.filter(files, pat)]
    if missing:
        raise SystemExit(f"{source_dir}: no file matches {missing}")
    return picked


def released_copies(sources: list[tuple[Path, str]], t: Transform) -> set[str]:
    """The sha256 of the files that stage as byte-for-byte copies.

    A file that names the hash of another changes when that other file changes, so start from
    every source and drop the files that change until none does.
    """
    t.released = {sha256(src) for src, _ in sources}
    while True:
        same = {sha256(src) for src, rel in sources if render(src, rel, t)[0] == read_text(src)}
        if same == t.released:
            return same
        t.released = same


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--root", action="append", default=[], help="NAME=DIR, one per spec root")
    ap.add_argument("--scrub-prefix", action="append", default=[], help="ABS_PREFIX=PLACEHOLDER")
    ap.add_argument("--scrub-regex", action="append", default=[], help="REGEX=PLACEHOLDER")
    ap.add_argument("--rules", type=Path, help="private redaction rules (YAML)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)

    spec = yaml.safe_load(args.spec.read_text())
    bundle = spec["bundle"]
    roots = dict(_split_root(r) for r in args.root)
    rules = yaml.safe_load(args.rules.read_text()) if args.rules else {}
    t = Transform(args.scrub_prefix, args.scrub_regex, rules or {})
    partial = args.out / f".{bundle}.{os.getpid()}.partial"
    problems: list[str] = []
    entries = []

    planned = []
    for art in spec["artifacts"]:
        if art["root"] not in roots:
            raise SystemExit(f"--root {art['root']}=<dir> is required")
        if not art["dest_dir"].startswith(f"{bundle}/"):
            raise SystemExit(f"{art['id']}: dest_dir must lie under {bundle}/")
        source_dir = Path(roots[art["root"]]) / art["source_dir"]
        for src in expand(source_dir, art["include"]):
            planned.append((art["id"], src, f"{art['dest_dir']}/{src.relative_to(source_dir)}"))
    t.names = {Path(rel).name for _, _, rel in planned}
    released_copies([(src, rel) for _, src, rel in planned], t)
    staged = []
    for artifact_id, src, rel in planned:
        dst = partial / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        transform, changed, file_problems = stage_file(src, dst, rel, t)
        problems += file_problems
        staged.append((dst, rel))
        entries.append(
            {
                "path": rel,
                "artifact": artifact_id,
                "bytes": dst.stat().st_size,
                "sha256": sha256(dst),
                "transform": transform,
                "changed": changed or None,
                "test_mini_columns": test_mini_columns(dst) or None,
            }
        )
    for dst, rel in staged:
        problems += check_staged(dst, rel, t, t.released | t.kept)

    manifest = {
        "bundle": bundle,
        "spec_version": spec["spec_version"],
        "artifacts": [
            {k: a[k] for k in ("id", "description", "dest_dir")} for a in spec["artifacts"]
        ],
        "code_sha256": {rel: sha256(REPO / rel) for rel in CODE},
        "files": entries,
    }
    out_manifest = partial / bundle / "MANIFEST.yaml"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(yaml.safe_dump(manifest, sort_keys=False, width=100))
    problems += check_staged(out_manifest, f"{bundle}/MANIFEST.yaml", t, None)

    if problems:
        shutil.rmtree(partial)
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        print("nothing staged", file=sys.stderr)
        return 1
    final, old = args.out / bundle, args.out / f".{bundle}.{os.getpid()}.old"
    if final.exists():
        final.rename(old)
    (partial / bundle).rename(final)
    shutil.rmtree(partial)
    shutil.rmtree(old, ignore_errors=True)
    n = {k: sum(e["transform"] == k for e in entries) for k in ("scrub", "redact")}
    print(
        f"staged {len(entries)} files ({n['scrub']} scrubbed, {n['redact']} redacted) into {final}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

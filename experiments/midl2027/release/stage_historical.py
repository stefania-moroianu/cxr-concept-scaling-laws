"""Stage historical artifacts for release: copy, scrub paths, redact, verify, manifest.

Historical artifacts are the record of what the paper ran, so they ship as they were except for
provenance strings:

- the scrub turns absolute paths and hostnames into placeholders such as `${ROOT}/...`;
- the redaction, from a private rules file, renames internal paths, replaces listed strings and
  removes listed JSON keys.

Nothing else changes, and this script proves it:

- CSV: same header and shape; every cell equal to the original with the scrub and replacements
  applied.
- JSON: the parsed original, transformed, equals the parsed copy, and no two keys collide.
- Other text: the transformed original equals the copy. Files the transform leaves alone are
  byte-for-byte copies.
- No staged file contains a string the rules forbid, and the repo guard (dataset mode) finds no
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
    drop_keys: [<key>, ...]         # JSON keys removed at any depth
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
        self.replace = [(str(a), str(b)) for a, b in rules.get("replace", [])]
        self.drop = frozenset(rules.get("drop_keys", []))
        self.forbid = [str(t).lower() for t in rules.get("forbid", [])]

    def text(self, text: str) -> str:
        for pattern, repl in self.scrub:
            text = pattern.sub(lambda _m, r=repl: r, text)
        for old, new in self.replace:
            text = text.replace(old, new)
        return text

    def json(self, obj: object, problems: list[str], where: str) -> object:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.json(v, problems, where) for v in obj]
        if isinstance(obj, dict):
            out: dict[str, object] = {}
            for k, v in obj.items():
                if k in self.drop:
                    continue
                key = self.text(k)
                if key in out:
                    problems.append(f"{where}: JSON keys collide after the transform: {key!r}")
                out[key] = self.json(v, problems, where)
            return out
        return obj

    def dropped(self, obj: object) -> int:
        if isinstance(obj, list):
            return sum(self.dropped(v) for v in obj)
        if isinstance(obj, dict):
            return sum(1 if k in self.drop else self.dropped(v) for k, v in obj.items())
        return 0


def stage_file(src: Path, dst: Path, rel: str, t: Transform) -> tuple[str, dict, list[str]]:
    """Write the transformed copy; return its transform, changed counts and problems."""
    problems: list[str] = []
    changed: dict[str, int] = {}
    original = read_text(src)
    staged = t.text(original)
    if src.suffix == ".json":
        parsed = json.loads(original)
        want = t.json(parsed, problems, rel)
        n_dropped = t.dropped(parsed)
        if n_dropped:
            staged = json.dumps(want, indent=2) + "\n"
            changed["<dropped_keys>"] = n_dropped
        if json.loads(staged) != want:
            problems.append(f"{rel}: parsed JSON differs beyond the transform")
        n = sum(1 for a, b in zip(_strings(parsed), _strings(want), strict=False) if a != b)
        if n:
            changed["<strings>"] = n
    elif src.suffix == ".csv":
        ra = list(csv.reader(io.StringIO(original)))
        rb = list(csv.reader(io.StringIO(staged)))
        if len(ra) != len(rb) or (ra and ra[0] != rb[0]):
            problems.append(f"{rel}: header or row count differs")
        else:
            header = ra[0] if ra else []
            for i, (row_a, row_b) in enumerate(zip(ra, rb, strict=True)):
                if len(row_a) != len(row_b):
                    problems.append(f"{rel}: row {i} width differs")
                    continue
                for col, a, b in zip(header, row_a, row_b, strict=False):
                    if a == b:
                        continue
                    if t.text(a) == b:
                        changed[col] = changed.get(col, 0) + 1
                    else:
                        problems.append(f"{rel}: row {i} column {col} changed beyond the transform")
    if staged == original:
        shutil.copyfile(src, dst)
        if sha256(dst) != sha256(src):
            problems.append(f"{rel}: copy differs from the source")
        return "copy", changed, problems
    write_text(dst, staged)
    return ("redact" if "<dropped_keys>" in changed else "scrub"), changed, problems


def _strings(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, list):
        return [s for v in obj for s in _strings(v)]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in [k, *_strings(v)]]
    return []


def check_staged(path: Path, rel: str, t: Transform) -> list[str]:
    text = path.read_bytes().decode("utf-8", errors="replace").lower()
    problems = [f"{rel}: contains a forbidden string" for f in t.forbid if f in text][:1]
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

    for art in spec["artifacts"]:
        if art["root"] not in roots:
            raise SystemExit(f"--root {art['root']}=<dir> is required")
        if not art["dest_dir"].startswith(f"{bundle}/"):
            raise SystemExit(f"{art['id']}: dest_dir must lie under {bundle}/")
        source_dir = Path(roots[art["root"]]) / art["source_dir"]
        for src in expand(source_dir, art["include"]):
            rel = f"{art['dest_dir']}/{src.relative_to(source_dir).as_posix()}"
            dst = partial / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            transform, changed, file_problems = stage_file(src, dst, rel, t)
            problems += file_problems + check_staged(dst, rel, t)
            entries.append(
                {
                    "path": rel,
                    "artifact": art["id"],
                    "bytes": dst.stat().st_size,
                    "sha256": sha256(dst),
                    "source_sha256": sha256(src),
                    "transform": transform,
                    "changed": changed or None,
                    "test_mini_columns": test_mini_columns(dst) or None,
                }
            )

    manifest = {
        "bundle": bundle,
        "spec_version": spec["spec_version"],
        "placeholders": sorted({_split_rule(r)[1] for r in args.scrub_prefix + args.scrub_regex}),
        "artifacts": [
            {k: a[k] for k in ("id", "description", "dest_dir")} for a in spec["artifacts"]
        ],
        "code_sha256": {rel: sha256(REPO / rel) for rel in CODE},
        "files": entries,
    }
    out_manifest = partial / bundle / "MANIFEST.yaml"
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.write_text(yaml.safe_dump(manifest, sort_keys=False, width=100))
    problems += check_staged(out_manifest, f"{bundle}/MANIFEST.yaml", t)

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

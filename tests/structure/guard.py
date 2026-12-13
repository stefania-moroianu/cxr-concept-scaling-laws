"""Repository guard: blocks credentialed data, machine paths, private identity tokens and secrets.

Where it runs:
- pre-commit, on the staged files and symlinks: `python tests/structure/guard.py FILE...`.
- pre-push, on every blob and every commit identity being pushed: `guard.py --pre-push`.
- `make check` (tests/structure/test_governance.py): every tracked file and every untracked file
  that git does not ignore. CI runs that, and `guard.py --range` over the pushed or PR commits.
- by hand: `guard.py` (the working tree), `guard.py --range A..B`, `guard.py --all-history`, and
  `guard.py --mode dataset DIR...` for a staged dataset upload.

Two modes. "repo" applies every rule. "dataset" (release staging) drops the rules that only make
sense for git (deny-by-default file types, size, row count, symlinks) and keeps every content
rule: IDs, report text, paths, private tokens, secrets, embedded payloads, per-image table headers
and record keys.

Private tokens (cluster usernames, accounts, site and host names, path prefixes) are never
written into the repository. They are read from the file named by $CHEXSCALE_GUARD_TOKENS,
default ~/.config/chexscale/guard_tokens.txt: plain text, one token per line, lines starting
with `#` are comments. CI writes the GUARD_TOKENS secret to such a file. Without the file the
token rule is skipped, with a note.

Standard library only, so pre-commit can run it without the project environment.

Do not weaken a rule or add an allowed_files.txt entry to get a commit through; ask the
maintainer. Cohort ID lists (rungs, test-mini, validation) are never allow-listed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import urllib.parse
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[2]
MODES = ("repo", "dataset")

# --- files: deny by default in git ---------------------------------------------------------------

# Paths listed here with their sha256 (`sha256sum` format: "<sha256>  <path>") may be committed
# although their type is blocked. A changed file must be listed again.
ALLOWED_FILES = Path(__file__).with_name("allowed_files.txt")
SIZE_LIMIT = 1_000_000  # bytes; a per-rung ID list can fall just under 1 MiB
MAX_TABLE_ROWS = 5_000  # aggregate tables stay far below this; per-image tables do not

BLOCKED_TYPES = {
    "tabular": {
        ".csv", ".tsv", ".psv", ".tab", ".parquet", ".feather", ".arrow", ".xlsx", ".xls",
        ".ods", ".jsonl", ".ndjson", ".sqlite", ".db", ".duckdb",
    },
    "array": {".npy", ".npz", ".h5", ".hdf5", ".mat", ".zarr", ".nii", ".nrrd", ".mha", ".mhd"},
    "model": {
        ".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".onnx", ".pkl", ".pickle", ".joblib",
        ".gguf", ".msgpack", ".pb", ".tflite",
    },
    "archive": {
        ".tar", ".zip", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".zst", ".lz4", ".rar", ".whl",
        ".jar",
    },
    "image": {
        ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".tif", ".tiff", ".bmp", ".ico",
        ".dcm", ".dicom",
    },
    "pdf": {".pdf"},
}  # fmt: skip
EXT_CATEGORY = {ext: cat for cat, exts in BLOCKED_TYPES.items() for ext in exts}
TABLE_EXT = frozenset({".csv", ".tsv", ".psv", ".tab"})
RECORD_EXT = frozenset({".json", ".jsonl", ".ndjson"})

SECRET_NAMES = frozenset(
    {".env", ".netrc", ".pypirc", ".git-credentials", ".deepspeed_env"}
    | {"id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"}
)
SECRET_SUFFIXES = frozenset({".pem", ".key", ".p12", ".pfx", ".keystore", ".jks"})
ENV_TEMPLATES = frozenset({".env.example", ".env.sample", ".env.template"})

# --- credentialed IDs -----------------------------------------------------------------------------

# Hex lookarounds, not \b: an ID next to "_" (`<id>_synthetic.png`) must still match.
DICOM_ID = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?:[-_][0-9a-f]{8}){4}(?![0-9a-f])", re.I)
# The dash-less form is also a git SHA, so it counts only in file names and next to "dicom".
HEX40 = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])", re.I)
CHEXPERT_PATIENT = re.compile(r"(?<![a-z])patient\d{5}(?!\d)", re.I)
MIMIC_FOLDER = re.compile(r"(?<![a-z0-9])(?:p1\d{7}|s5\d{7})(?!\d)", re.I)  # pNNNNNNNN, sNNNNNNNN
MIMIC_NUMBER = re.compile(r"(?<![\d.])[15]\d{7}(?![\d.])")  # a bare subject or study number
MIMIC_KEY = re.compile(r"(?:subject|study)[\s_-]?id", re.I)
PLACEHOLDER_IDS = frozenset(
    {"00000000-00000000-00000000-00000000-00000000", "patient00000", "p10000000", "s50000000"}
)

# --- per-image tables and records --------------------------------------------------------------

# Column and key names, split into words ("x0_impression" -> x0, impression; "imagePath" -> image,
# path). Distinctive names count anywhere; generic words only as the last word or before a text
# suffix, so "prompt_format", "prompt_idx" and "objective_historical_reported" pass.
KEY_DISTINCTIVE = ("dicom", "patient", "subjectid", "studyid", "imageid", "imagepath")
KEY_TEXT_WORDS = frozenset(
    {"report", "reports", "findings", "prompt", "prompts", "caption", "captions", "text", "texts"}
    | {"sentence", "sentences", "path", "paths", "filepath", "filepaths", "filename", "filenames"}
)
KEY_PATH_WORDS = frozenset({"path", "paths", "filepath", "filepaths", "filename", "filenames"})
# Our aggregate tables name the conditioning format "impression" (x0_impression, H_impression), so
# this word counts only first, alone or before a text suffix (impression, impression_section).
KEY_FORMAT_WORDS = frozenset({"impression", "impressions"})
KEY_TEXT_SUFFIX = frozenset({"text", "txt", "str", "raw", "clean", "section", "full", "body"})
MIN_PROSE_WORDS = 4  # a JSON value under a text key counts as free text from this many words

# --- report text ---------------------------------------------------------------------------------

REPORT_HEADER = re.compile(r"(?<![\w.])(impression|findings|indication|comparison)\s*:(?!:)", re.I)
# In Python, "findings: list[Finding]" is an annotation, not a report header.
PY_ANNOTATION = re.compile(r"\s*[A-Za-z_][\w.]*\s*(?:[\[=,)|]|$)")
FINDING_TERMS = re.compile(
    r"\b(pleural effusions?|effusions?|pneumothorax|cardiomegaly|atelectasis|consolidations?"
    r"|opacit(?:y|ies)|silhouette|costophrenic|endotracheal|enteric tube|cardiopulmonary|edema"
    r"|pneumonia|airspace|lungs? (?:are|is) clear|heart size|nodul(?:e|es|ar)|infiltrat\w*"
    r"|mediastin\w*|hil(?:ar|um))\b",
    re.I,
)
# Concept lists ("Cardiomegaly, Pleural Effusion, ...") lack the modifiers of report prose.
REPORT_MODIFIERS = re.compile(
    r"\b(mild(?:ly)?|moderate(?:ly)?|severe|small|large|trace|minimal|left|right"
    r"|bilateral(?:ly)?|no|without|stable|unchanged|new|increased|decreased|improved"
    r"|worsen(?:ed|ing)|likely|possible|probable|suggest(?:s|ive)?|consistent with|compared"
    r"|again|persistent|resolved|there (?:is|are)|(?:is|are) seen|noted)\b",
    re.I,
)
NO_FINDING_LABEL = re.compile(r"\bno[\s_-]finding\b", re.I)
NUMBERED_ITEM = re.compile(r"^\W*\d+[.)]\s")
REPORT_MIN_CHARS = 40
REPORT_MAX_LINE = 1_000

# --- machine paths and identity ------------------------------------------------------------------

# Absolute paths outside the system directories (a cluster, a home, a mounted volume). URLs are
# removed first (except file:// ones); a slash after a word, ".", "}", ")", ">", "]", "~", "*",
# "$" or "%" starts a relative join or a placeholder, not an absolute path.
SYSTEM_ROOTS = frozenset(
    {"usr", "bin", "sbin", "etc", "opt", "dev", "proc", "sys", "tmp", "var", "lib", "lib32"}
    | {"lib64", "libx32", "run", "boot", "srv", "nix", "snap", "System", "Library"}
    | {"Applications", "private"}
)
URL = re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s\"'<>)\]]*", re.I)
FILE_URL = re.compile(r"\bfile://", re.I)
ABS_PATH = re.compile(r"(?<![\w.})>\]~*$%\\/])/([A-Za-z0-9_][\w.-]*)/(?=[\w.$-])")
SLURM_ACCOUNT = re.compile(
    r"(?:#SBATCH|\b(?:sbatch|srun|salloc))\b[^\n#]*?(?:\s-A|\s--account)(?:=|\s*)[\"']?"
    r"(?=[^\s$\"'{=-])"
)
GLUED_OPTION = re.compile(r"((?<![\w-])-[A-Za-z])(?=[A-Za-z0-9])")  # "-Aacct" -> "-A acct"

TOKENS_ENV = "CHEXSCALE_GUARD_TOKENS"
DEFAULT_TOKENS = "~/.config/chexscale/guard_tokens.txt"
LONG_TOKEN = 6  # tokens this long match as substrings; shorter ones need non-letter neighbours

# --- secrets and embedded payloads ---------------------------------------------------------------

SECRETS = (
    ("Hugging Face token", re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(r"(?<![A-Z0-9])(?:AKIA|ASIA)[0-9A-Z]{16}(?![A-Z0-9])")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "GitHub token",
        re.compile(r"(?<![A-Za-z0-9])(?:ghp|gho|ghu|ghs|ghr|github_pat)_[A-Za-z0-9_]{20,}"),
    ),
    ("GitLab token", re.compile(r"(?<![A-Za-z0-9])glpat-[A-Za-z0-9_-]{20,}")),
    ("Slack token", re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}")),
    ("API key", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")),
    ("Google API key", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{35}")),
    ("wandb login", re.compile(r"\bwandb\s+login\b(?:\s+-\S+)*\s+[A-Za-z0-9]{32,}", re.I)),
)
# name = value, where the name holds token|secret|password|api_key and the value has 16+
# characters mixing letters and digits (identifiers such as AutoTokenizer have no digits).
CREDENTIAL = re.compile(
    r"(?i)(?<![A-Za-z0-9])([\w-]*(?:token|secret|passw(?:or)?d|api[_-]?key)[\w-]*)[\"']?\s*[:=]\s*"
    r"[\"']?([A-Za-z0-9_+/=-]{16,})"
)
DIGEST_NAME = re.compile(r"sha\d*|md5|hash|digest|checksum", re.I)
# The lookbehind lets a match start only where a local part can begin; without it a long line with
# no "@" backtracks quadratically (the 1 MB size-limit tests would hang).
EMAIL = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)
ALLOWED_EMAILS = frozenset({"git@github.com", "noreply@github.com"})
NOREPLY_DOMAIN = "@users.noreply.github.com"
DATA_URI = re.compile(r"data:[\w.+-]+/[\w.+-]+(?:;[\w.+=-]+)*;base64,", re.I)
BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}|[A-Za-z0-9_-]{200,}")

# --- commit identity -----------------------------------------------------------------------------

# Authors and committers must use their GitHub noreply address. GitHub itself commits web edits
# and merges as noreply@github.com, which identifies no one, so it may be the committer.
WEB_FLOW_COMMITTER = "noreply@github.com"
ZERO_SHA = re.compile(r"^0+$")


@dataclass(frozen=True)
class Finding:
    path: str
    line: int  # 0 when the finding is about the whole file
    rule: str
    detail: str

    def __str__(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        return f"{where}: [{self.rule}] {self.detail}"


# --- private tokens ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Tokens:
    source: str
    long: tuple[str, ...] = ()
    short: re.Pattern[str] | None = None

    def __bool__(self) -> bool:
        return bool(self.long or self.short)

    def hit(self, text: str) -> bool:
        low = text.lower()
        return any(t in low for t in self.long) or bool(self.short and self.short.search(low))


NO_TOKENS = Tokens("none")


def tokens_path() -> Path:
    return Path(os.environ.get(TOKENS_ENV) or DEFAULT_TOKENS).expanduser()


def parse_tokens(text: str, source: str = "<text>") -> Tokens:
    words = {
        line.strip().lower()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    long = tuple(sorted(w for w in words if len(w) >= LONG_TOKEN))
    short = sorted(w for w in words if len(w) < LONG_TOKEN)
    # A short token matches where no letter touches it: "acct" in "-A acct" or "acct2", not in
    # "account".
    pattern = (
        re.compile(r"(?<![^\W\d_])(?:" + "|".join(map(re.escape, short)) + r")(?![^\W\d_])")
        if short
        else None
    )
    return Tokens(source, long, pattern)


_TOKEN_CACHE: dict[tuple[str, int], Tokens] = {}


def load_tokens(path: Path | None = None) -> Tokens | None:
    """The private tokens, or None when the file does not exist (the rule is then skipped)."""
    path = (path or tokens_path()).expanduser()
    try:
        key = (str(path.resolve()), path.stat().st_mtime_ns)
    except OSError:
        return None
    if key not in _TOKEN_CACHE:
        _TOKEN_CACHE[key] = parse_tokens(path.read_text(encoding="utf-8"), str(path))
    return _TOKEN_CACHE[key]


def _tokens(tokens: Tokens | None) -> Tokens:
    if tokens is not None:
        return tokens
    return load_tokens() or NO_TOKENS


# --- allow-list ----------------------------------------------------------------------------------


def load_allowed(path: Path = ALLOWED_FILES) -> dict[str, str]:
    """Repo-relative path -> sha256 of the approved content."""
    if not path.exists():
        return {}
    allowed = {}
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            digest, rel = line.split(None, 1)
            allowed[rel.strip().lstrip("*")] = digest.lower()
    return allowed


# --- rules -------------------------------------------------------------------------------------


def _variants(line: str) -> list[str]:
    """The line, and a copy with URL encoding, JSON escapes and glued short options undone."""
    n = line
    if "%" in n:
        n = urllib.parse.unquote(n)
    if "\\" in n:
        n = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), n)
        n = n.replace("\\/", "/")
        n = re.sub(r"\\[nrtbf\"'\\]", " ", n)
    n = GLUED_OPTION.sub(r"\1 ", n)
    return [line] if n == line else [line, n]


def _id_findings(text: str, *, in_name: bool) -> list[str]:
    where = " in file name" if in_name else ""
    out = []
    if any(
        m.group(0).lower().replace("_", "-") not in PLACEHOLDER_IDS for m in DICOM_ID.finditer(text)
    ):
        out.append(f"MIMIC-CXR dicom_id{where}")
    if (in_name or "dicom" in text.lower()) and HEX40.search(text):
        out.append(f"dash-less dicom_id{where}")
    if any(m.group(0).lower() not in PLACEHOLDER_IDS for m in CHEXPERT_PATIENT.finditer(text)):
        out.append(f"CheXpert patient ID or image path{where}")
    if any(m.group(0).lower() not in PLACEHOLDER_IDS for m in MIMIC_FOLDER.finditer(text)):
        out.append(f"MIMIC-CXR subject or study folder ID{where}")
    if not in_name and MIMIC_KEY.search(text) and MIMIC_NUMBER.search(text):
        out.append("MIMIC-CXR subject_id or study_id value")
    return out


def looks_like_report(line: str) -> bool:
    # A long line (minified JSON) is judged one quoted string at a time, so that terms and
    # modifiers far apart in unrelated strings do not add up.
    if len(line) > REPORT_MAX_LINE:
        for piece in re.split(r"\"|\\n", line):
            step = REPORT_MAX_LINE // 2  # unquoted long text: overlapping windows
            windows = [piece] if len(piece) <= REPORT_MAX_LINE else (
                piece[i : i + REPORT_MAX_LINE] for i in range(0, len(piece), step)
            )  # fmt: skip
            if any(_report_window(w) for w in windows):
                return True
        return False
    return _report_window(line)


def _report_window(line: str) -> bool:
    text = NO_FINDING_LABEL.sub(" ", line)
    terms = {t.lower() for t in FINDING_TERMS.findall(text)}
    if not terms or not REPORT_MODIFIERS.search(text):
        return False
    return (len(line) >= REPORT_MIN_CHARS and len(terms) >= 2) or bool(NUMBERED_ITEM.match(line))


def _line_rules(line: str, suffix: str, tokens: Tokens) -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    for variant in _variants(line):
        found += [("credentialed-id", d) for d in _id_findings(variant, in_name=False)]
        bare = URL.sub(" ", FILE_URL.sub("", variant))
        if any(m.group(1) not in SYSTEM_ROOTS for m in ABS_PATH.finditer(bare)):
            found.append(("machine-path", "absolute path; take it from a config or argument"))
        if SLURM_ACCOUNT.search(variant):
            found.append(
                ("slurm-account", "literal Slurm account; use a variable such as ${SLURM_ACCOUNT}")
            )
        if tokens and tokens.hit(variant):
            found.append(("private-token", f"private token listed in the {TOKENS_ENV} file"))
        for name, pattern in SECRETS:
            if pattern.search(variant):
                found.append(("secret", name))
        for m in CREDENTIAL.finditer(variant):
            value = m.group(2)
            if (
                any(c.isdigit() for c in value)
                and any(c.isalpha() for c in value)
                and not DIGEST_NAME.search(m.group(1))
            ):
                found.append(("secret", "credential assignment"))
                break
    if "@" in line:
        for m in EMAIL.finditer(line):
            email = m.group(0).lower()
            if email not in ALLOWED_EMAILS and not email.endswith(NOREPLY_DOMAIN):
                found.append(("personal-data", "email address"))
    if DATA_URI.search(line):
        found.append(("embedded-data", "data: URI"))
    for m in BASE64_RUN.finditer(line):
        run = m.group(0)
        if any(c.isupper() for c in run) and any(c.islower() for c in run):
            found.append(("embedded-data", f"base64-like run of {len(run)} characters"))
            break
    for m in REPORT_HEADER.finditer(line):
        if suffix in (".py", ".pyi") and PY_ANNOTATION.match(line, m.end()):
            continue
        found.append(("report-text", "report section header"))
        break
    if looks_like_report(line):
        found.append(("report-text", "looks like radiology report text"))
    return list(dict.fromkeys(found))


def forbidden_key(name: str, *, paths: bool = True) -> bool:
    """Whether a column or record key names per-image IDs, file paths or report/prompt text."""
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name.strip().strip("\"'"))
    words = [w for w in re.split(r"[^a-z0-9]+", split.lower()) if w]
    if any(d in "".join(words) for d in KEY_DISTINCTIVE):
        return True
    banned = KEY_TEXT_WORDS if paths else KEY_TEXT_WORDS - KEY_PATH_WORDS
    for i, word in enumerate(words):
        rest_is_suffix = all(w in KEY_TEXT_SUFFIX for w in words[i + 1 :])
        if word in banned and rest_is_suffix:
            return True
        if word in KEY_FORMAT_WORDS and i == 0 and rest_is_suffix:
            return True
    return False


def _table_findings(rel: str, text: str, suffix: str, mode: str) -> list[Finding]:
    lines = [
        (i, s) for i, s in enumerate(text.lstrip("\ufeff").splitlines(), start=1)
        if s.strip() and not s.lstrip().startswith("#")
    ]  # fmt: skip
    if not lines:
        return []
    lineno, header = lines[0]
    counts = {d: header.count(d) for d in ",\t;|"}
    delimiter = max(counts, key=lambda d: counts[d])
    if not counts[delimiter]:
        delimiter = "\t" if suffix == ".tsv" else ","
    cells = next(csv.reader([header], delimiter=delimiter), [])
    found = []
    bad = [c.strip() for c in cells if forbidden_key(c)]
    if bad:
        found.append(Finding(rel, lineno, "credentialed-table", f"per-image column(s) {bad}"))
    n_rows = len(lines) - 1
    if mode == "repo" and n_rows > MAX_TABLE_ROWS:
        detail = f"{n_rows} rows: looks per-image, not aggregate"
        found.append(Finding(rel, 0, "credentialed-table", detail))
    return found


def _walk_keys(obj: object) -> Iterator[tuple[str, object]]:
    stack = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            for k, v in cur.items():
                yield str(k), v
                stack.append(v)
        elif isinstance(cur, list):
            stack.extend(cur)


def _is_prose(value: object) -> bool:
    if isinstance(value, list):
        return any(_is_prose(v) for v in value)
    return isinstance(value, str) and len(value.split()) >= MIN_PROSE_WORDS


def _record_findings(rel: str, text: str, suffix: str) -> list[Finding]:
    """Keys of JSON / JSONL records: ID keys always; text keys when they hold free text.

    File-path keys are left to the path rules: manifests legitimately name files."""
    docs = []
    chunks = [text] if suffix == ".json" else text.splitlines()
    for chunk in chunks:
        try:
            docs.append(json.loads(chunk))
        except ValueError:
            continue
    bad = set()
    for doc in docs:
        for key, value in _walk_keys(doc):
            compact = re.sub(r"[^a-z0-9]", "", key.lower())
            if any(d in compact for d in KEY_DISTINCTIVE) or (
                forbidden_key(key, paths=False) and _is_prose(value)
            ):
                bad.add(key)
    if not bad:
        return []
    return [Finding(rel, 0, "credentialed-table", f"per-image record key(s) {sorted(bad)}")]


def _notebook_findings(rel: str, text: str) -> list[Finding]:
    try:
        cells = json.loads(text).get("cells", [])
    except (ValueError, AttributeError):
        return [Finding(rel, 0, "notebook", "unreadable notebook")]
    found = []
    if any(c.get("outputs") or c.get("execution_count") for c in cells):
        found.append(Finding(rel, 0, "notebook", "notebook has outputs; clear them first"))
    if any(c.get("attachments") for c in cells):
        found.append(Finding(rel, 0, "embedded-data", "notebook cell attachments"))
    return found


def _is_binary(raw: bytes) -> bool:
    if b"\0" in raw[:8192]:
        return True
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return True
    return False


def check_content(
    rel: str,
    raw: bytes,
    *,
    mode: str = "repo",
    tokens: Tokens | None = None,
    symlink: bool = False,
    allowed: dict[str, str] | None = None,
) -> list[Finding]:
    """All findings for one file's bytes (for a symlink, the bytes are its target path)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    tokens = _tokens(tokens)
    name = PurePosixPath(rel).name
    suffix = PurePosixPath(rel).suffix.lower()
    found: list[Finding] = []

    def add(line: int, rule: str, detail: str) -> None:
        found.append(Finding(rel, line, rule, detail))

    lname = name.lower()
    if (
        lname in SECRET_NAMES
        or suffix in SECRET_SUFFIXES
        or (lname.startswith(".env.") and lname not in ENV_TEMPLATES)
    ):
        add(0, "secret", f"{name}: secret-bearing file name")
    for detail in _id_findings(rel, in_name=True):
        add(0, "credentialed-id", detail)
    for rule, detail in _line_rules(rel, "", tokens):
        if rule in ("machine-path", "private-token"):
            add(0, rule, f"{detail} (file name)")

    if symlink:
        if mode == "repo":
            add(0, "symlink", "symlinks are never committed; copy the file or pass a path")
        target = raw.decode("utf-8", errors="replace")
        for rule, detail in _line_rules(target, "", tokens):
            add(0, rule, f"{detail} (symlink target)")
        return found

    binary = _is_binary(raw)
    if mode == "repo":
        allowed = load_allowed() if allowed is None else allowed
        listed = rel in allowed
        approved = listed and allowed[rel] == hashlib.sha256(raw).hexdigest()
        if listed and not approved:
            add(0, "allow-list", "content changed since it was listed in allowed_files.txt")
        category = EXT_CATEGORY.get(suffix) or ("binary" if binary else None)
        if category and not approved:
            add(0, "file-type", f"{category} file: blocked unless allowed_files.txt lists it")
        if len(raw) > SIZE_LIMIT and not approved:
            add(0, "size", f"{len(raw):,} bytes > {SIZE_LIMIT:,}")
    if binary:
        return found

    text = raw.decode("utf-8")
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule, detail in _line_rules(line, suffix, tokens):
            add(lineno, rule, detail)
    if suffix in TABLE_EXT:
        found += _table_findings(rel, text, suffix, mode)
    if suffix in RECORD_EXT:
        found += _record_findings(rel, text, suffix)
    if suffix == ".ipynb":
        found += _notebook_findings(rel, text)
    return found


def check_file(
    path: Path,
    rel: str | None = None,
    mode: str = "repo",
    tokens: Tokens | None = None,
) -> list[Finding]:
    """All findings for one file. `rel` is its repo-relative path (used by the path rules)."""
    rel = rel if rel is not None else _rel(path, REPO)
    if path.is_symlink():
        target = os.readlink(path).encode()
        return check_content(rel, target, mode=mode, tokens=tokens, symlink=True)
    return check_content(rel, path.read_bytes(), mode=mode, tokens=tokens)


def _exists(path: Path) -> bool:
    return path.is_symlink() or path.is_file()


def repo_files(root: Path = REPO) -> list[Path]:
    """Tracked files plus untracked files git does not ignore, symlinks included."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout.decode()
    paths = (root / rel for rel in sorted(set(out.split("\0"))) if rel)
    return [p for p in paths if _exists(p)]  # skips files deleted from the working tree


def _relative(path: Path, base: Path) -> str | None:
    """`path` relative to `base`, without resolving the last component (it may be a symlink)."""
    for p in (path.absolute(), path.parent.resolve() / path.name):
        for b in (base.absolute(), base.resolve()):
            try:
                return p.relative_to(b).as_posix()
            except ValueError:
                continue
    return None


def _rel(path: Path, root: Path) -> str:
    return _relative(path, root) or path.as_posix()


def _targets(paths: Iterable[Path], root: Path) -> Iterator[tuple[Path, str]]:
    """Files to scan with the name the rules see: relative to the repo, or else to the folder
    given on the command line (a staged dataset), or else the bare file name."""
    for p in paths:
        if p.is_dir() and not p.is_symlink():
            for q in sorted(q for q in p.rglob("*") if _exists(q)):
                yield q, _relative(q, root) or _relative(q, p) or q.name
        elif _exists(p):
            yield p, _relative(p, root) or p.name


def scan(
    paths: Iterable[Path], root: Path = REPO, mode: str = "repo", tokens: Tokens | None = None
) -> list[Finding]:
    found: list[Finding] = []
    for path, rel in _targets(paths, root):
        found.extend(check_file(path, rel, mode=mode, tokens=tokens))
    return found


# --- history -----------------------------------------------------------------------------------


def _git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, input=stdin, check=False)
    if res.returncode:
        raise SystemExit(f"git {' '.join(args)} failed: {res.stderr.decode().strip()}")
    return res.stdout


def _ok(root: Path, *args: str) -> bool:
    return subprocess.run(["git", *args], cwd=root, capture_output=True).returncode == 0


def commits_for_range(spec: str, root: Path = REPO) -> tuple[list[str], str | None]:
    """Commits of `A..B`; all history reachable from B when A is empty, all zeros, unknown or not
    an ancestor of B (a new branch, a force-push, an orphan history)."""
    start, sep, end = spec.partition("..")
    if not sep:
        start, end = "", spec
    end = end or "HEAD"
    if ZERO_SHA.match(end):
        return [], "nothing to scan (branch deletion)"
    if not _ok(root, "cat-file", "-e", f"{end}^{{commit}}"):
        raise SystemExit(f"--range: {end!r} is not a commit")
    note = None
    if not start or ZERO_SHA.match(start) or not _ok(root, "cat-file", "-e", f"{start}^{{commit}}"):
        note = f"start {start or '(none)'!r} unknown: scanning all history reachable from {end}"
        start = ""
    elif not _ok(root, "merge-base", "--is-ancestor", start, end):
        note = f"{start} is not an ancestor of {end}: scanning all history reachable from {end}"
        start = ""
    rev = f"{start}..{end}" if start else end
    return _git(root, "rev-list", rev).decode().split(), note


def all_commits(root: Path = REPO) -> list[str]:
    return _git(root, "rev-list", "--all").decode().split()


def _identity_findings(commits: list[str], root: Path) -> list[Finding]:
    found = []
    for commit in commits:
        out = _git(root, "log", "-1", "--format=%ae%x00%ce", commit).decode().rstrip("\n")
        author, committer = out.split("\0")
        for role, email in (("author", author), ("committer", committer)):
            low = email.lower()
            if low.endswith(NOREPLY_DOMAIN) or (role == "committer" and low == WEB_FLOW_COMMITTER):
                continue
            domain = "@" + low.rsplit("@", 1)[-1] if "@" in low else "(no domain)"
            detail = f"{role} email ...{domain} is not a *{NOREPLY_DOMAIN} address"
            found.append(Finding(f"commit {commit[:12]}", 0, "commit-identity", detail))
    return found


def _blobs(commits: list[str], root: Path) -> list[tuple[str, str, str]]:
    """(mode, sha, path) of every blob the commits add or change; merges against each parent."""
    entries: dict[tuple[str, str, str], None] = {}
    for commit in commits:
        out = _git(root, "diff-tree", "-r", "-m", "--root", "--no-commit-id", "--no-renames",
                   "-z", commit)  # fmt: skip
        parts = out.split(b"\0")
        for meta, path in zip(parts[0::2], parts[1::2], strict=False):
            if not meta.startswith(b":"):
                continue
            _, new_mode, _, new_sha, status = meta[1:].decode().split(" ")
            if status != "D" and not ZERO_SHA.match(new_sha):
                entries[(new_mode, new_sha, path.decode("utf-8", errors="replace"))] = None
    return list(entries)


def _read_blobs(shas: list[str], root: Path) -> dict[str, bytes]:
    if not shas:
        return {}
    out = _git(root, "cat-file", "--batch", stdin=("\n".join(shas) + "\n").encode())
    blobs, pos = {}, 0
    for sha in shas:
        end = out.index(b"\n", pos)
        size = int(out[pos:end].split()[2])
        blobs[sha] = out[end + 1 : end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


def scan_history(
    commits: list[str], root: Path = REPO, tokens: Tokens | None = None
) -> list[Finding]:
    """Commit identities, and every blob the commits add, under the repo-mode rules."""
    tokens = _tokens(tokens)
    found = _identity_findings(commits, root)
    entries = _blobs(commits, root)
    blobs = _read_blobs(sorted({sha for mode, sha, _ in entries if mode != "160000"}), root)
    allowed = load_allowed()
    for mode, sha, path in entries:
        where = f"{sha[:12]}:{path}"
        if mode == "160000":
            found.append(Finding(where, 0, "file-type", "submodules are never committed"))
            continue
        for f in check_content(
            path, blobs[sha], tokens=tokens, symlink=mode == "120000", allowed=allowed
        ):
            found.append(Finding(where, f.line, f.rule, f.detail))
    return found


# --- command line --------------------------------------------------------------------------------


def main(argv: list[str] | None = None, root: Path = REPO) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="*", type=Path, help="files or folders; default: the repo")
    ap.add_argument("--mode", choices=MODES, default="repo")
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--range", metavar="A..B", help="scan the commits and blobs of A..B")
    which.add_argument("--all-history", action="store_true", help="scan every commit and blob")
    which.add_argument(
        "--pre-push", action="store_true", help="scan what is being pushed (pre-commit's env)"
    )
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    tokens = load_tokens()
    if tokens is None:
        print(f"repo guard: note: no private tokens file at {tokens_path()}; token rule skipped",
              file=sys.stderr)  # fmt: skip
    tokens = tokens or NO_TOKENS

    if args.range or args.pre_push or args.all_history:
        if args.all_history:
            commits, note = all_commits(root), None
        else:
            spec = args.range
            if args.pre_push:
                start = os.environ.get("PRE_COMMIT_FROM_REF", "")
                end = (
                    os.environ.get("PRE_COMMIT_TO_REF")
                    or os.environ.get("PRE_COMMIT_LOCAL_BRANCH")
                    or "HEAD"
                )
                spec = f"{start}..{end}"
            commits, note = commits_for_range(spec, root)
        if note:
            print(f"repo guard: {note}", file=sys.stderr)
        found = scan_history(commits, root, tokens)
        scanned = f"{len(commits)} commit(s)"
    else:
        found = scan(args.paths or repo_files(root), root, mode=args.mode, tokens=tokens)
        scanned = "the files"

    for finding in found:
        print(finding, file=sys.stderr)
    if found:
        print(
            f"\nrepo guard: {len(found)} finding(s) in {scanned}. Do not bypass the guard or"
            " allow-list the file; ask the maintainer. See tests/structure/guard.py.",
            file=sys.stderr,
        )
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())

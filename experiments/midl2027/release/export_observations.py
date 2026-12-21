"""Export the observations of the historical fit tables as contract tables.

Maintainer-only: the historical fit tables are internal. Users get the exported tables from the
research-artifacts dataset, folder `observations/`.

Each format has a per-seed table (`raw/`) and the historical seed average (`by_checkpoint/`),
one CSV per concept. The per-seed tables give the run observations and the exposure: the panel
AUROC, and KID, coverage and the Vendi ratio of the positive and negative images in each embedding
encoder. The reference each curve is compared with is the panel AUROC on the real test images,
and for KID and coverage the real-vs-real band, which the per-seed tables repeat on every row.
The reference also holds the real images' Vendi score, which the ratio divides by. Nothing is
written unless:

- every table passes its contract;
- `chexscale.observations.aggregate` of the run observations equals the historical averages
  exactly (mean, sd, min, max, n_seeds);
- the exposure is the same in the per-seed and the per-checkpoint tables;
- each reference value is the same on every row of its concept, and each reference covers
  exactly the concepts of the observations;
- every table reads back exactly, and the repo guard (dataset mode) finds nothing in the outputs.

The tables are written to a temporary folder first; `<out>/observations` is replaced only if every
check passes.

    python experiments/midl2027/release/export_observations.py \\
        --tables impression=<dir> --tables keyword=<dir> \\
        --reference <panel_real_test.csv> --out <staging dir>

It writes `<out>/observations/{run_observations,checkpoint_observations,exposure,reference}.csv`
and `<out>/observations/MANIFEST.yaml`, and exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from stage_historical import REPO
from tests.structure import guard

from chexscale.core.artifacts import (
    CHECKPOINT_OBSERVATIONS,
    EXPOSURE,
    REFERENCE,
    RUN_OBSERVATIONS,
)
from chexscale.core.io import read_csv, sha256
from chexscale.observations import KEY, aggregate

# Training run of each rung.
RUNS = {"impression": "ladder_b128_k{:02d}", "keyword": "ladder_b128_lp_k{:02d}"}
PANEL = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}
ENCODERS = ("biovilt", "chexzero")  # the embedding encoders of the distributional metrics
GROUPS = ("pos", "neg")
# (metric, encoder, group) -> its column; the per-checkpoint tables add _sd, _min and _max.
SERIES = {("auroc_panel", "panel", "all"): "auroc_panel"} | {
    (m, e, g): f"{m}_{g}__dc_{e}"
    for m in ("kid", "coverage", "vendi_ratio")
    for e in ENCODERS
    for g in GROUPS
}
SPREAD = {"": "value", "_sd": "value_sd", "_min": "value_min", "_max": "value_max"}
# (metric, encoder, group) -> its value, ci_lo and ci_hi columns in the per-seed tables. KID and
# coverage: the median and the 2.5th and 97.5th percentiles of real-vs-real draws of m images.
# Vendi: the real images' Vendi score at m.
BANDS = {
    (m, e, g): tuple(f"{m}_{g}_null_m{s}__dc_{e}" for s in ("", "_lo", "_hi"))
    for m in ("kid", "coverage")
    for e in ENCODERS
    for g in GROUPS
} | {("vendi", e, g): (f"vendi_real_{g}_m__dc_{e}", None, None) for e in ENCODERS for g in GROUPS}
EXPOSURE_COLUMNS = {"U_i": "U", "P_i": "P"}
READ = ["rung", "step", "seed", "label_name", "U_i", "epoch", "P_i", "n_seeds"]
REFERENCE_COLUMNS = {
    "auroc_panel": "value",
    "auroc_panel_ci_lo": "ci_lo",
    "auroc_panel_ci_hi": "ci_hi",
}
CODE = [
    "experiments/midl2027/release/export_observations.py",
    "experiments/midl2027/release/stage_historical.py",
    "src/chexscale/observations.py",
    "src/chexscale/core/artifacts.py",
    "src/chexscale/core/io.py",
    "tests/structure/guard.py",
]


def read_level(fmt: str, root: Path, level: str) -> pd.DataFrame:
    files = sorted((root / level).glob("fit_rank_label_*.csv"))
    if not files:
        raise SystemExit(f"{root / level}: no fit_rank_label_*.csv")
    tables = [read_csv(f) for f in files]
    spreads = SPREAD if level == "by_checkpoint" else {"": "value"}
    need = [f"{c}{s}" for c in SERIES.values() for s in spreads]
    if level == "raw":
        need += [c for columns in BANDS.values() for c in columns if c]
    missing = sorted({c for t in tables for c in need if c not in t.columns})
    if missing:
        raise SystemExit(f"{root / level}: {len(missing)} columns missing, e.g. {missing[:3]}")
    read = [c for c in READ if c in tables[0].columns] + need
    table = pd.concat([t[read] for t in tables], ignore_index=True)
    table["checkpoint_id"] = [
        f"{RUNS[fmt].format(r)}/step_{s}" for r, s in zip(table["rung"], table["step"], strict=True)
    ]
    table["concept"] = table["label_name"].str.lower()  # the SRR-BERT name, lower-cased
    table["format"] = fmt
    return table


def long(table: pd.DataFrame, ids: list[str], spreads: dict[str, str]) -> pd.DataFrame:
    """One row per series of each row of the wide table."""
    parts = []
    for (metric, encoder, group), column in SERIES.items():
        names = {f"{column}{s}": name for s, name in spreads.items()}
        part = table[[*ids, *names]].rename(columns=names)
        parts.append(part.assign(metric=metric, encoder=encoder, group=group))
    return pd.concat(parts, ignore_index=True)


def read_bands(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The reference rows the per-seed tables repeat: one value per concept, or a problem."""
    rows, problems = [], []
    for (metric, encoder, group), (value, lo, hi) in BANDS.items():
        names = {value: "value"} | ({lo: "ci_lo", hi: "ci_hi"} if lo and hi else {})
        part = raw[["concept", *names]].rename(columns=names).drop_duplicates()
        if part["concept"].duplicated().any():
            problems.append(f"reference {metric}/{encoder}/{group}: differs within a concept")
        rows.append(part.assign(metric=metric, encoder=encoder, group=group))
    return pd.concat(rows, ignore_index=True).reindex(columns=REFERENCE.names), problems


def read_reference(path: Path) -> pd.DataFrame:
    """Panel AUROC per concept on the real test images, with its bootstrap interval."""
    real = read_csv(path)
    if set(real["split"]) != {"test"}:
        raise SystemExit(f"{path}: expected only the split 'test'")
    table = real.rename(columns=REFERENCE_COLUMNS).assign(
        concept=real["label_name"].str.lower(), **PANEL
    )
    return REFERENCE.validate(table[REFERENCE.names])


def guard_problems(path: Path, rel: str) -> list[str]:
    return [str(f) for f in guard.check_file(path, rel, mode="dataset")]


def exact_problems(name: str, got: pd.DataFrame, want: pd.DataFrame, key: list[str]) -> list[str]:
    got = got.sort_values(key, ignore_index=True)
    want = want.sort_values(key, ignore_index=True)
    try:
        pd.testing.assert_frame_equal(got, want, check_exact=True)
    except AssertionError as e:
        return [f"{name}: {e}"]
    return []


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tables", action="append", required=True, help="FORMAT=DIR, per format")
    ap.add_argument("--reference", required=True, type=Path, help="panel_real_test.csv")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    roots = dict(t.split("=", 1) for t in args.tables)
    if set(roots) != set(RUNS):
        raise SystemExit(f"--tables needs exactly the formats {sorted(RUNS)}")

    runs, exposures, historical, raws, problems = [], [], [], [], []
    for fmt in RUNS:
        raw = read_level(fmt, Path(roots[fmt]), "raw")
        avg = read_level(fmt, Path(roots[fmt]), "by_checkpoint")
        raws.append(raw)
        runs.append(long(raw, ["checkpoint_id", "seed", "concept"], {"": "value"}))
        seed_exposure = raw.rename(columns=EXPOSURE_COLUMNS)[EXPOSURE.names].drop_duplicates()
        exposures.append(EXPOSURE.validate(seed_exposure))
        avg_exposure = EXPOSURE.validate(avg.rename(columns=EXPOSURE_COLUMNS)[EXPOSURE.names])
        problems += exact_problems(
            f"{fmt} exposure", exposures[-1], avg_exposure, ["checkpoint_id", "concept"]
        )
        historical.append(long(avg, ["checkpoint_id", "concept", "n_seeds"], SPREAD))

    run = RUN_OBSERVATIONS.validate(pd.concat(runs, ignore_index=True)[RUN_OBSERVATIONS.names])
    exposure = EXPOSURE.validate(pd.concat(exposures, ignore_index=True))
    checkpoint = aggregate(run)
    want = pd.concat(historical, ignore_index=True)[CHECKPOINT_OBSERVATIONS.names]
    problems += exact_problems(
        "seed averages", checkpoint, CHECKPOINT_OBSERVATIONS.validate(want), KEY
    )
    panel = read_reference(args.reference)
    bands, band_problems = read_bands(pd.concat(raws, ignore_index=True))
    problems += band_problems
    reference = REFERENCE.validate(pd.concat([panel, bands], ignore_index=True))
    concepts = set(checkpoint["concept"])
    for (metric, encoder, group), rows in reference.groupby(["metric", "encoder", "group"]):
        if set(rows["concept"]) != concepts:
            problems.append(
                f"reference {metric}/{encoder}/{group}: concepts differ from the observations"
            )

    tables = {
        "run_observations": (RUN_OBSERVATIONS, run, [*KEY, "seed"]),
        "checkpoint_observations": (CHECKPOINT_OBSERVATIONS, checkpoint, KEY),
        "exposure": (EXPOSURE, exposure, ["checkpoint_id", "concept"]),
        "reference": (REFERENCE, reference, list(REFERENCE.key)),
    }
    if problems:
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        return 1

    partial = args.out / f".observations.{os.getpid()}.partial"
    out = partial / "observations"
    out.mkdir(parents=True)
    files = []
    for name, (contract, table, key) in tables.items():
        path = out / f"{name}.csv"
        table = table.sort_values(key, ignore_index=True)
        table.to_csv(path, index=False)
        reread = contract.validate(read_csv(path))
        problems += exact_problems(f"{name} round trip", reread, table, key)
        problems += guard_problems(path, f"observations/{path.name}")
        files.append(
            {"path": f"observations/{path.name}", "contract": contract.name, "rows": len(table)}
            | {"bytes": path.stat().st_size, "sha256": sha256(path)}
        )
    manifest = {
        "artifact": "observations",
        "description": "Per concept for every checkpoint of both formats, per seed and averaged "
        "over seeds: the panel AUROC, and KID, coverage and the Vendi ratio of the positive and "
        "negative images in BioViL-T and CheXzero embeddings; and the training exposure. The "
        "reference: the panel AUROC on the real test images, the real-vs-real KID and coverage "
        "bands, and the real images' Vendi score.",
        "files": files,
        "code_sha256": {rel: sha256(REPO / rel) for rel in CODE},
        "software": {"pandas": pd.__version__, "numpy": np.__version__},
    }
    (out / "MANIFEST.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, width=100))
    problems += guard_problems(out / "MANIFEST.yaml", "observations/MANIFEST.yaml")

    if problems:
        shutil.rmtree(partial)
        for p in problems:
            print("PROBLEM:", p, file=sys.stderr)
        print("nothing written", file=sys.stderr)
        return 1
    final, old = args.out / "observations", args.out / f".observations.{os.getpid()}.old"
    if final.exists():
        final.rename(old)
    out.rename(final)
    shutil.rmtree(partial)
    shutil.rmtree(old, ignore_errors=True)
    for f in files:
        print(f"{f['path']}: {f['rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Export the panel AUROC observations of the historical fit tables as contract tables.

Maintainer-only: the historical fit tables are internal. Users get the exported tables from the
research-artifacts dataset, folder `observations/`.

Each format has a per-seed table (`raw/`) and the historical seed average (`by_checkpoint/`),
one CSV per concept. The per-seed tables give the run observations and the exposure. The panel
metrics on the real test images give the reference each curve is compared with. Nothing is
written unless:

- every table passes its contract;
- `chexscale.observations.aggregate` of the run observations equals the historical averages
  exactly (mean, sd, min, max, n_seeds);
- the exposure is the same in the per-seed and the per-checkpoint tables;
- the reference has exactly the concepts of the observations;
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
from stage_historical import REPO, sha256
from tests.structure import guard

from chexscale.core.artifacts import (
    CHECKPOINT_OBSERVATIONS,
    EXPOSURE,
    REFERENCE,
    RUN_OBSERVATIONS,
)
from chexscale.core.io import read_csv
from chexscale.observations import KEY, aggregate

# Training run of each rung, as named in the checkpoint catalog.
RUNS = {"impression": "ladder_b128_k{:02d}", "keyword": "ladder_b128_lp_k{:02d}"}
PANEL = {"metric": "auroc_panel", "encoder": "panel", "group": "all"}
EXPOSURE_COLUMNS = {"U_i": "U", "P_i": "P"}
READ = ["rung", "step", "seed", "label_name", "U_i", "epoch", "P_i", "n_seeds"]
SPREAD_COLUMNS = {
    "auroc_panel": "value",
    "auroc_panel_sd": "value_sd",
    "auroc_panel_min": "value_min",
    "auroc_panel_max": "value_max",
}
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


def read_level(fmt: str, root: Path, level: str) -> tuple[pd.DataFrame, list[dict]]:
    files = sorted((root / level).glob("fit_rank_label_*.csv"))
    if not files:
        raise SystemExit(f"{root / level}: no fit_rank_label_*.csv")
    tables = [read_csv(f) for f in files]
    read = [c for c in [*READ, *SPREAD_COLUMNS] if c in tables[0].columns]
    table = pd.concat([t[read] for t in tables], ignore_index=True)
    table["checkpoint_id"] = [
        f"{RUNS[fmt].format(r)}/step_{s}" for r, s in zip(table["rung"], table["step"], strict=True)
    ]
    table["concept"] = table["label_name"].str.lower()  # the SRR-BERT name, lower-cased
    table["format"] = fmt
    sources = [{"path": f"{fmt}/{level}/{f.name}", "sha256": sha256(f)} for f in files]
    return table.assign(**PANEL), sources


def read_reference(path: Path) -> tuple[pd.DataFrame, dict]:
    """Panel AUROC per concept on the real test images, with its bootstrap interval."""
    real = read_csv(path)
    if set(real["split"]) != {"test"}:
        raise SystemExit(f"{path}: expected only the split 'test'")
    table = real.rename(columns=REFERENCE_COLUMNS).assign(
        concept=real["label_name"].str.lower(), **PANEL
    )
    source = {"path": f"reference/{path.name}", "sha256": sha256(path)}
    return REFERENCE.validate(table[REFERENCE.names]), source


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

    runs, exposures, historical, problems, sources = [], [], [], [], []
    for fmt in RUNS:
        raw, raw_sources = read_level(fmt, Path(roots[fmt]), "raw")
        avg, avg_sources = read_level(fmt, Path(roots[fmt]), "by_checkpoint")
        sources += raw_sources + avg_sources
        runs.append(raw.rename(columns={"auroc_panel": "value"})[RUN_OBSERVATIONS.names])
        seed_exposure = raw.rename(columns=EXPOSURE_COLUMNS)[EXPOSURE.names].drop_duplicates()
        exposures.append(EXPOSURE.validate(seed_exposure))
        avg_exposure = EXPOSURE.validate(avg.rename(columns=EXPOSURE_COLUMNS)[EXPOSURE.names])
        problems += exact_problems(
            f"{fmt} exposure", exposures[-1], avg_exposure, ["checkpoint_id", "concept"]
        )
        historical.append(avg.rename(columns=SPREAD_COLUMNS)[CHECKPOINT_OBSERVATIONS.names])

    run = RUN_OBSERVATIONS.validate(pd.concat(runs, ignore_index=True))
    exposure = EXPOSURE.validate(pd.concat(exposures, ignore_index=True))
    checkpoint = aggregate(run)
    want = CHECKPOINT_OBSERVATIONS.validate(pd.concat(historical, ignore_index=True))
    problems += exact_problems("seed averages", checkpoint, want, KEY)
    reference, reference_source = read_reference(args.reference)
    sources.append(reference_source)
    if set(reference["concept"]) != set(checkpoint["concept"]):
        problems.append("reference: concepts differ from the observations")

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
        "description": "Panel AUROC per concept for every checkpoint of both formats: per seed, "
        "averaged over seeds, and the training exposure; and the panel AUROC on the real test "
        "images, the reference for the crossings.",
        "files": files,
        "code_sha256": {rel: sha256(REPO / rel) for rel in CODE},
        "software": {"pandas": pd.__version__, "numpy": np.__version__},
        "sources": sources,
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

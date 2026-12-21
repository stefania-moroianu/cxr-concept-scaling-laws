"""Import boundary: chexscale runs without GPU stacks, so no module imports one, even indirectly."""

from __future__ import annotations

from pathlib import Path

import grimp
import pytest

GPU_PACKAGES = frozenset({"torch", "diffusers", "transformers"})


def boundary_violations(package: str) -> list[str]:
    graph = grimp.build_graph(package, include_external_packages=True, cache_dir=None)
    own = sorted(m for m in graph.modules if m.split(".")[0] == package)
    forbidden = sorted(m for m in graph.modules if m.split(".")[0] in GPU_PACKAGES)
    chains = []
    for importer in own:
        for imported in forbidden:
            chain = graph.find_shortest_chain(importer=importer, imported=imported)
            if chain:
                chains.append(" -> ".join(chain))
    return chains


def test_chexscale_imports_no_gpu_stack() -> None:
    violations = boundary_violations("chexscale")
    assert not violations, "chexscale reaches a GPU stack:\n" + "\n".join(violations)


@pytest.fixture
def planted_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    files = {
        "__init__.py": "",
        "core.py": "import torch\n",
        "metrics.py": "import numpy\n",
        "render.py": "import diffusers\n",
        "analysis/__init__.py": "",
        "analysis/fit.py": "from planted_pkg import render\n",
    }
    for rel, src in files.items():
        path = tmp_path / "planted_pkg" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(src)
    monkeypatch.syspath_prepend(str(tmp_path))
    return "planted_pkg"


def test_boundary_catches_planted_violations(planted_package: str) -> None:
    violations = boundary_violations(planted_package)
    assert "planted_pkg.core -> torch" in violations
    assert "planted_pkg.analysis.fit -> planted_pkg.render -> diffusers" in violations
    assert not any(v.startswith("planted_pkg.metrics") for v in violations)

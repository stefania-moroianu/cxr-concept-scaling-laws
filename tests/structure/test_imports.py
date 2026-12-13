"""Import boundary: CPU modules never import GPU stacks or the GPU-side chexscale modules.

The shallow tier installs only the CPU analysis environment, so `core`, `metrics`, `evaluation`,
`observations` and `analysis` must import without torch. The check follows indirect chains
(a CPU module importing a module that imports torch) and applies itself to each new CPU module
as it is added; there is no list of modules to keep up to date.
"""

from __future__ import annotations

from pathlib import Path

import grimp
import pytest

CPU_MODULES = frozenset({"core", "metrics", "evaluation", "observations", "analysis"})
GPU_MODULES = frozenset({"generators", "encoders", "judges"})
GPU_PACKAGES = frozenset(
    {
        "torch", "torchvision", "diffusers", "transformers", "accelerate", "deepspeed", "timm",
        "health_multimodal", "webdataset",
    }
)  # fmt: skip


def _component(module: str, package: str) -> str | None:
    parts = module.split(".")
    return parts[1] if parts[0] == package and len(parts) > 1 else None


def boundary_violations(package: str) -> list[str]:
    graph = grimp.build_graph(package, include_external_packages=True, cache_dir=None)
    cpu = sorted(m for m in graph.modules if _component(m, package) in CPU_MODULES)
    forbidden = sorted(
        m
        for m in graph.modules
        if m.split(".")[0] in GPU_PACKAGES or _component(m, package) in GPU_MODULES
    )
    chains = []
    for importer in cpu:
        for imported in forbidden:
            chain = graph.find_shortest_chain(importer=importer, imported=imported)
            if chain:
                chains.append(" -> ".join(chain))
    return chains


def test_chexscale_respects_boundary() -> None:
    violations = boundary_violations("chexscale")
    assert not violations, "CPU modules reach GPU code:\n" + "\n".join(violations)


@pytest.fixture
def planted_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    files = {
        "__init__.py": "",
        "core.py": "import torch\n",
        "metrics.py": "import numpy\n",
        "generators.py": "import diffusers\n",
        "analysis/__init__.py": "",
        "analysis/fit.py": "from planted_pkg import generators\n",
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
    assert "planted_pkg.analysis.fit -> planted_pkg.generators" in violations
    assert "planted_pkg.analysis.fit -> planted_pkg.generators -> diffusers" in violations
    assert not any(v.startswith("planted_pkg.metrics") for v in violations)

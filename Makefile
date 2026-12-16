# The single source of every maintained command. AGENTS.md and CI call these targets.
.DEFAULT_GOAL := help

UV   ?= uv
T    ?= tests
# An activated venv wins; otherwise uv manages .venv in the repo.
VENV ?= $(or $(VIRTUAL_ENV),$(CURDIR)/.venv)
export UV_PROJECT_ENVIRONMENT := $(VENV)
RUN  := $(UV) run --locked
# Where `make download` puts the research-artifacts dataset; locations.example.yaml expects it here.
DATA ?= $(HOME)/data/cxr-concept-scaling-research-artifacts
# The dataset revision the release tests were verified against.
REVISION ?= e0c602b3329e65f26cfea8165049e25223bf832e
# Which checkpoints `make fit` uses: all; matched (those both formats reached; Figure C); or
# train (all but rungs 1, 4 and 7, which are then predicted and scored).
CHECKPOINTS ?= all

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-16s %s\n",$$1,$$2}'

setup-analysis:  ## install the CPU analysis env exactly as uv.lock pins it (needs internet)
	$(UV) sync --locked

lock:            ## re-resolve uv.lock after editing dependencies in pyproject.toml
	$(UV) lock

test:            ## CPU tests; narrow with T=<path or "-k expr"> (gpu/release/credentialed skipped)
	$(RUN) pytest $(T)

lint:            ## ruff lint + format check, changes nothing
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format:          ## apply ruff fixes and formatting
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

check: lint test ## the full gate: lint, structure checks, all CPU tests. CI runs this

hooks:           ## install the git hooks: repo guard + ruff on commit, history guard on push
	$(RUN) pre-commit install --hook-type pre-commit --hook-type pre-push

hf-login:        ## log in to Hugging Face (once per machine)
	$(RUN) hf auth login

download:        ## download the research-artifacts dataset to DATA (needs approved access)
	$(RUN) hf download stanfordmimi/cxr-concept-scaling-research-artifacts --repo-type dataset \
		--revision $(REVISION) --local-dir "$(DATA)"

fit:             ## fit the pooled Richards curves to the downloaded data; results in OUT
	$(if $(OUT),,$(error set OUT=<folder>))
	$(RUN) chexscale fit --checkpoints $(CHECKPOINTS) --out "$(OUT)"

plot:            ## draw the paper figures from the fit in FIT (written by make fit); files in OUT
	$(if $(FIT),,$(error set FIT=<folder written by make fit>))
	$(if $(OUT),,$(error set OUT=<folder>))
	$(RUN) chexscale plot --fit "$(FIT)" --out "$(OUT)"

.PHONY: help setup-analysis lock test lint format check hooks hf-login download fit plot

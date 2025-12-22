.PHONY: setup check test clean

UV ?= uv
PYTHON ?= $(UV) run python
TRITON_INTERPRET ?= 1

setup:
	$(UV) sync --locked

check:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests

test:
	TRITON_INTERPRET=$(TRITON_INTERPRET) $(UV) run pytest tests/ -v

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', 'build', 'dist'] if pathlib.Path(p).exists()]"

.PHONY: setup check test demo hot-spot roofline clean

UV ?= uv
PYTHON ?= $(UV) run python
TRITON_INTERPRET ?= 1

setup:
	$(UV) sync --locked

check:
	$(UV) run ruff check src tests
	$(UV) run ruff format --check src tests
	$(UV) run pyrefly check

test:
	TRITON_INTERPRET=$(TRITON_INTERPRET) $(UV) run pytest tests/ -v

demo:
	TRITON_INTERPRET=$(TRITON_INTERPRET) $(PYTHON) -m fusebox.cli demo

hot-spot:
	$(PYTHON) -m fusebox.cli hot-spot

roofline:
	$(PYTHON) -m fusebox.cli roofline

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', 'build', 'dist'] if pathlib.Path(p).exists()]"

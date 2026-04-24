.PHONY: setup check test demo hot-spot eval profile roofline evidence clean

UV ?= uv
PYTHON ?= $(UV) run python
TRITON_INTERPRET ?= 1

setup:
	$(UV) sync --locked

check:
	$(UV) run ruff check src tests scripts
	$(UV) run ruff format --check src tests scripts
	$(UV) run pyrefly check
	$(UV) lock --check
	$(PYTHON) scripts/check_hygiene.py
	$(PYTHON) -m fusebox.cli evidence --verify

test:
	TRITON_INTERPRET=$(TRITON_INTERPRET) $(UV) run pytest tests/ -v

demo:
	TRITON_INTERPRET=$(TRITON_INTERPRET) $(PYTHON) -m fusebox.cli demo

hot-spot:
	$(PYTHON) -m fusebox.cli hot-spot

eval:
	$(PYTHON) -m fusebox.cli eval

profile:
	$(PYTHON) -m fusebox.cli profile

roofline:
	$(PYTHON) -m fusebox.cli roofline

evidence:
	$(PYTHON) -m fusebox.cli evidence

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['.pytest_cache', '.ruff_cache', 'build', 'dist'] if pathlib.Path(p).exists()]"

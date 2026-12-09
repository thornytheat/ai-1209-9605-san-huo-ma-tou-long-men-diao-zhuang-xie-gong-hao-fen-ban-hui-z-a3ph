PYTHONPATH := src
PYTHON := python3

.PHONY: test demo bench fault-replay serve

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -p "test_*.py" -v

demo:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gantry_shift_accum.cli demo

bench:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gantry_shift_accum.cli bench --items 1000

fault-replay:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gantry_shift_accum.cli fault-replay

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m gantry_shift_accum.cli serve --host 0.0.0.0 --port 8000

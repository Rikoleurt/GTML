PYTHON ?= .venv/bin/python
LOCAL_TARGETS := paper-figures benchmark-summary probe-figures oversquashing node-classification
ADVANCED_TARGETS := paper-reproduction benchmark-structure dataset-comparisons topology-probes check-togl

.DEFAULT_GOAL := help
.PHONY: help setup test $(LOCAL_TARGETS) $(ADVANCED_TARGETS) setup-togl

help:
	@echo "make setup                Install the local CPU environment (requires uv)"
	@echo "make test                 Run the unit test suite"
	@echo "make probe-figures        Rebuild graph-classification probe table and plot from archived runs"
	@echo "make oversquashing        Train the target-node bottleneck pilot (local H0 TOGL)"
	@echo "make node-classification  Train the PATTERN and CLUSTER node-classification pilot (local H0 TOGL)"
	@echo "make paper-figures        Rebuild paper reproduction tables and figures from archived scores"
	@echo "make benchmark-summary    Recompute paired TOGL gains and structural correlations"
	@echo "make setup-togl           (macOS) Install optional Python 3.8 TOGL env for full probe retraining"
	@echo "make topology-probes      (Optional) Retrain all 180 graph-classification probe runs (Python 3.8)"

setup:
	uv sync --locked --python 3.9

test:
	PYTHONPATH=src:. "$(PYTHON)" -m unittest discover -s tests -v

$(LOCAL_TARGETS) $(ADVANCED_TARGETS):
	"$(PYTHON)" scripts/run_experiment.py $@

setup-togl:
	bash scripts/setup_togl_macos.sh

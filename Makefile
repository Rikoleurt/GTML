PYTHON ?= .venv/bin/python
EXPERIMENTS := paper-figures paper-reproduction benchmark-structure dataset-comparisons topology-probes oversquashing node-classification

.PHONY: $(EXPERIMENTS)
$(EXPERIMENTS):
	"$(PYTHON)" scripts/run_experiment.py $@

PYTHON ?= python

PHASE_TESTS := test-phase0 test-phase1 test-phase2 test-phase3 test-phase4 \
	test-phase5 test-phase6 test-phase7 test-phase8 test-phase9 test-phase10
TARGETS := setup models data-small data eval-hygiene eval-nlp eval-analytics test api web demo lint $(PHASE_TESTS)

.DEFAULT_GOAL := test
.PHONY: $(TARGETS)

$(TARGETS):
	$(PYTHON) scripts/tasks.py $@

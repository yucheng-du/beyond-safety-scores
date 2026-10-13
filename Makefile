PYTHON ?= python3
FIGURE_PYTHON ?= $(PYTHON)
OUTPUT_DIR ?= outputs
EXAMPLE_INPUT ?= examples/synthetic_intervention.json
EXAMPLE_OUTPUT ?= $(OUTPUT_DIR)/examples/example_report.json

.PHONY: reproduce check figures example test clean

# Rebuild registry, tables, figure data and the protocol example; then check them.
reproduce:
	$(PYTHON) reproduce.py --output-dir $(OUTPUT_DIR)
	$(PYTHON) -m audit.check --output-dir $(OUTPUT_DIR)

# Compare outputs with tests/expected_outputs.txt and the paper's table rows.
check:
	$(PYTHON) -m audit.check --output-dir $(OUTPUT_DIR)

# Render the seven figures (requirements-figures.txt) and compare them with the paper.
figures:
	$(PYTHON) reproduce.py --output-dir $(OUTPUT_DIR)
	$(FIGURE_PYTHON) -m figures.render --figure-data $(OUTPUT_DIR)/figure_data --output-dir $(OUTPUT_DIR)/figures

# Run the protocol on a synthetic intervention: make example EXAMPLE_INPUT=my_input.json
example:
	$(PYTHON) -m audit.protocol --input $(EXAMPLE_INPUT) --output $(EXAMPLE_OUTPUT)

test:
	$(PYTHON) -m unittest discover -s tests -t .

clean:
	rm -rf $(OUTPUT_DIR)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

PYTHON ?= python3
FIGURE_PYTHON ?= $(PYTHON)
OUTPUT_DIR ?= outputs
EXAMPLE_INPUT ?= examples/synthetic_intervention.json
EXAMPLE_OUTPUT ?= $(OUTPUT_DIR)/examples/example_report.json

.PHONY: reproduce check figures figures-v1 example test clean

# Rebuild registry, tables, figure data and the protocol example; then check them.
reproduce:
	$(PYTHON) reproduce.py --output-dir $(OUTPUT_DIR)
	$(PYTHON) -m audit.check --output-dir $(OUTPUT_DIR)

# Compare outputs with tests/expected_outputs.txt and the paper's table rows.
check:
	$(PYTHON) -m audit.check --output-dir $(OUTPUT_DIR)

# Rebuild and check the seven figures from the original analysis.
figures:
	$(PYTHON) reproduce.py --output-dir $(OUTPUT_DIR)
	$(FIGURE_PYTHON) -m figures.render --figure-data $(OUTPUT_DIR)/figure_data --output-dir $(OUTPUT_DIR)/figures

# Draw the five preprint figures from the published summary values.
figures-v1:
	mkdir -p "$(OUTPUT_DIR)/figures-v1"
	$(FIGURE_PYTHON) figures/v1/plots.py --out "$(OUTPUT_DIR)/figures-v1"
	cd figures/v1 && pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
	    -output-directory="$(abspath $(OUTPUT_DIR))/figures-v1" protocol_overview.tex

# Run the protocol on a synthetic intervention: make example EXAMPLE_INPUT=my_input.json
example:
	$(PYTHON) -m audit.protocol --input $(EXAMPLE_INPUT) --output $(EXAMPLE_OUTPUT)

test:
	$(PYTHON) -m unittest discover -s tests -t .

clean:
	rm -rf $(OUTPUT_DIR)
	find . -name __pycache__ -type d -prune -exec rm -rf {} +

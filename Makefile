PYTHON ?= python3

.PHONY: data train test run clean all

data:
	cd src && $(PYTHON) generate_tickets.py

train:
	cd src && $(PYTHON) model_sla_risk.py

test:
	$(PYTHON) -m pytest tests/ -v

run:
	cd src && $(PYTHON) -m streamlit run dashboard.py

clean:
	rm -f data/synthetic_tickets.csv data/model_metrics.json
	rm -f models/sla_model.joblib models/model_features.txt models/feature_importance.png

all: data train test

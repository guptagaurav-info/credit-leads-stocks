ingest:
	PYTHONPATH=src python3 src/cls/ingest.py
run:
	PYTHONPATH=src python3 src/cls/pipeline.py
test:
	PYTHONPATH=src python3 -m pytest -q tests

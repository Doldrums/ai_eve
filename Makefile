.PHONY: check test
check:
	python scripts/check_repository.py
test:
	python -m pytest tests/unit -q

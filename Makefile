.PHONY: install test build
install:
	python -m pip install -e '.[test]'
test:
	python -m pytest -q
build:
	python -m build

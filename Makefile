.PHONY: run test build

build:
	docker build -t yubi-illiquid .

# One-command end-to-end run on generated sample data (< 3 minutes).
run: build
	docker run --rm yubi-illiquid

test: build
	docker run --rm yubi-illiquid python -m pytest -q
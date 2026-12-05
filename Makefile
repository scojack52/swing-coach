.PHONY: test lint demo serve

test:
	pytest

lint:
	ruff check .
	ruff format --check .

demo:
	swingcoach demo

serve:
	swingcoach serve

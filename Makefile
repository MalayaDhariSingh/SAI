.PHONY: setup data train optimize benchmark evaluate demo test all

setup:
	python -m pip install -r requirements.txt
	python -m pip install -e . --no-deps

data:
	python -m sai.dataset

train:
	python -m sai.train

optimize:
	python -m sai.optimize

benchmark:
	python -m sai.benchmark

evaluate: benchmark
	python -m sai.evaluate

demo:
	python -m streamlit run app/demo.py

test:
	python -m pytest -q

all: setup
	python -m sai.dataset --quick
	python -m sai.train --quick
	python -m sai.optimize --quick
	python -m sai.benchmark
	python -m sai.evaluate
	python -m pytest -q

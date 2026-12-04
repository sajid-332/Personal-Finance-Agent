.PHONY: install data demo run test eval

install:
	pip install -r requirements.txt

data:
	python data/synthetic_generator.py --months 18 --seed 42

demo:
	python data/demo_generator.py

run:
	streamlit run app.py

test:
	pytest -q tests/

eval:
	python -m ml.evaluation

requirements:
	pip install -r requirements.txt

data:
	python -m credit_default.dataset

train: data
	python -m credit_default.modeling.train

plots:
	python -m credit_default.plots

all: train plots

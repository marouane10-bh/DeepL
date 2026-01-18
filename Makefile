SHELL := /bin/bash

.PHONY: setup download-weights convert-weights train-demo mlflow-ui api streamlit docker-build test

setup:
	python -m venv .venv
	. .venv/bin/activate && pip install -r requirements.txt

download-weights:
	bash scripts/download_weights.sh

convert-weights:
	python scripts/convert_weights.py --weights weights/yolov3.weights --output weights/yolov3_coco.h5 --num-classes 80

train-demo:
	python scripts/generate_synth_dataset.py --output data/synth --num-images 40 --blur --low-light
	python src/yolo/train.py --config configs/train.yaml --data data/synth --demo

mlflow-ui:
	bash scripts/run_mlflow.sh

api:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000

streamlit:
	streamlit run src/demo/streamlit_app.py --server.port 8501

docker-build:
	docker build -t yolo-edge-project4:latest .

test:
	pytest -q

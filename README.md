# Project 4: YOLOv3 + MLOps + Edge API

Repo complet avec demo sans dataset prive. Objectif: detection YOLOv3, tracking SORT, scoring d'anomalies, tamper detection, MLOps MLflow, API FastAPI et demo Streamlit.

## Quickstart (demo sans dataset prive)

```bash
make setup
make download-weights
make convert-weights
make train-demo
make mlflow-ui
make api
make streamlit
```

## Commandes principales

- Setup: `make setup`
- Poids YOLOv3: `make download-weights`
- Conversion Darknet -> Keras: `make convert-weights`
- Dataset synth + train demo: `make train-demo`
- MLflow UI: `make mlflow-ui`
- API FastAPI: `make api`
- Streamlit demo: `make streamlit`
- Docker: `make docker-build`
- Tests: `make test`

## API

### POST /detect
```bash
curl -X POST "http://localhost:8000/detect" \
  -F "image=@data/synth/images/0001.jpg"
```

### POST /detect_video
```bash
curl -X POST "http://localhost:8000/detect_video" \
  -F "video=@data/synth/videos/sample.mp4"
```

### GET /detect_rtsp
```bash
curl "http://localhost:8000/detect_rtsp?url=rtsp://user:pass@host/stream"
```

## MLflow

Les runs sont logges dans `mlruns/`. Pour lancer 10+ runs:

```bash
python src/yolo/train.py --config configs/train.yaml --data data/synth --demo --sweep 12
```

## Demo streamlit

Interface simple de demo dans `src/demo/streamlit_app.py` avec upload d'image/stream et timeline d'alertes.

## Dataset

Le script `scripts/generate_synth_dataset.py` genere un mini dataset. Format YOLO:

```
data/synth/
  images/
  labels/
  classes.txt
```

Conversion annotations (Pascal VOC XML -> YOLO):

```bash
python scripts/convert_annotations.py --xml-dir path/to/xml --out-dir path/to/labels --classes data/synth/classes.txt
```

## Model

- YOLOv3 Keras/TensorFlow: `src/yolo/model.py`
- Conversion Darknet -> Keras: `src/yolo/weights.py`
- Pipeline inference: `src/yolo/infer.py`
- Utils decode/NMS: `src/yolo/utils.py`

## Tracking & Anomaly

- SORT: `src/tracking/sort.py`
- Anomaly rules: `src/anomaly/rules.py`
- Drift detection: `src/anomaly/drift.py`
- ELA tamper: `src/anomaly/ela.py`

## Docker

```bash
docker build -t yolo-edge-project4:latest .
docker run --rm -p 8000:8000 yolo-edge-project4:latest
```

## Troubleshooting

- Si pas de GPU: TensorFlow CPU auto.
- Si TensorRT indisponible: fallback TF/ONNX runtime (voir `src/yolo/infer.py`).
- RTSP: timeout configurable dans `configs/deploy.yaml`.

## No-train (COCO weights)

```bash
export YOLO_BASE_CONFIG=configs/coco.yaml
export YOLO_WEIGHTS=weights/yolov3_coco.h5
make api
```

Pour le mode securite custom (classes `weapon`, `mask`, etc.), utiliser `configs/base.yaml` et entrainer `make train-demo`.

## Rapport

Un rapport LaTeX complet est disponible dans `rapport.tex`. Pour compiler le rapport :

```bash
pdflatex rapport.tex
```

Le rapport PDF généré (`rapport.pdf`) contient une documentation complète du projet incluant :
- Architecture et méthodologie détaillée
- Implémentation technique
- Résultats et évaluations
- Guide de déploiement

## Auteurs

- Mr Nizar Benselloum
- Mr Marouane BAHHOU
- Mr Said KHAYARI
- Mr Zakarya EL WALI

**Supervisé par :** Pr E. IBN EL HAJ

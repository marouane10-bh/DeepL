from __future__ import annotations

import io
import os
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import requests
import uvicorn
import yaml
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

from src.anomaly.drift import DriftDetector
from src.anomaly.ela import ela_score
from src.anomaly.rules import anomaly_score, format_alerts
from src.api.schemas import Box, DetectResponse
from src.tracking.sort import Sort
from src.yolo.infer import load_model
from src.yolo.utils import correct_yolo_boxes, decode_netout, do_nms, get_boxes


app = FastAPI(title="Project4 YOLOv3 Edge API")

CONFIG = yaml.safe_load(open("configs/deploy.yaml", "r", encoding="utf-8"))
base_path = os.getenv("YOLO_BASE_CONFIG", CONFIG["base_config"])
BASE = yaml.safe_load(open(base_path, "r", encoding="utf-8"))
IMG_SIZE = BASE["img_size"]
LABELS = BASE["classes"]
ANCHORS = BASE["anchors"]
WEIGHTS = os.getenv("YOLO_WEIGHTS", "weights/yolov3_coco.h5")

MODEL = None
TRACKER = Sort()
DRIFT = DriftDetector(CONFIG["drift_window"], CONFIG["drift_threshold"])


def get_model():
    global MODEL
    if MODEL is None:
        if not Path(WEIGHTS).exists():
            raise FileNotFoundError(f"Missing weights file at {WEIGHTS}")
        MODEL = load_model(WEIGHTS, num_classes=len(LABELS))
    return MODEL


def _infer_image_array(image: np.ndarray):
    # Store original image dimensions
    original_h, original_w = image.shape[:2]
    
    # Resize for network input
    resized_image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    input_data = resized_image.astype("float32") / 255.0
    input_data = np.expand_dims(input_data, 0)
    model = get_model()
    if hasattr(model, "get_inputs"):
        input_name = model.get_inputs()[0].name
        yhat = model.run(None, {input_name: input_data.astype(np.float32)})
    else:
        yhat = model.predict(input_data, verbose=0)

    boxes = []
    for i in range(len(yhat)):
        boxes += decode_netout(
            yhat[i][0], ANCHORS[i], BASE["conf_threshold"], IMG_SIZE, IMG_SIZE
        )

    # Correct boxes from network size (IMG_SIZE x IMG_SIZE) to original image size
    correct_yolo_boxes(boxes, original_h, original_w, IMG_SIZE, IMG_SIZE)
    do_nms(boxes, BASE["nms_iou"])
    v_boxes, v_labels, v_scores = get_boxes(boxes, LABELS, BASE["conf_threshold"])
    return v_boxes, v_labels, v_scores


def _serialize_boxes(v_boxes, v_labels, v_scores, track_results):
    boxes = []
    track_map = {tuple(bbox.tolist()): tid for bbox, tid in track_results}
    for box, label, score in zip(v_boxes, v_labels, v_scores):
        bbox = np.array([box.xmin, box.ymin, box.xmax, box.ymax], dtype=np.float32)
        track_id = track_map.get(tuple(bbox.tolist()))
        boxes.append(
            Box(
                xmin=int(box.xmin),
                ymin=int(box.ymin),
                xmax=int(box.xmax),
                ymax=int(box.ymax),
                label=label,
                score=float(score),
                track_id=track_id,
            )
        )
    return boxes


def _post_webhook(alerts, payload):
    url = CONFIG.get("webhook_url") or ""
    if not url or not alerts:
        return
    try:
        requests.post(url, json=payload, timeout=2)
    except requests.RequestException:
        pass


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/detect", response_model=DetectResponse)
async def detect(image: UploadFile = File(...)):
    image_bytes = await image.read()
    np_arr = np.frombuffer(image_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    v_boxes, v_labels, v_scores = _infer_image_array(frame)

    dets = [
        np.array([b.xmin, b.ymin, b.xmax, b.ymax], dtype=np.float32)
        for b in v_boxes
    ]
    track_results = TRACKER.update(dets) if CONFIG["enable_tracking"] else []
    labels = list(v_labels)
    drift_flag = DRIFT.update(labels) if CONFIG["enable_anomaly"] else False
    anomaly = anomaly_score(labels) if CONFIG["enable_anomaly"] else 0.0
    alerts = format_alerts(labels) if CONFIG["enable_anomaly"] else []
    tamper = ela_score(image_bytes) if CONFIG["enable_tamper"] else 0.0

    response = DetectResponse(
        boxes=_serialize_boxes(v_boxes, v_labels, v_scores, track_results),
        anomaly_score=anomaly,
        tamper_score=tamper,
        drift_flag=drift_flag,
        alerts=alerts,
    )
    _post_webhook(alerts, response.model_dump())
    return response


@app.post("/detect_video")
async def detect_video(video: UploadFile = File(...)):
    contents = await video.read()
    temp_path = Path("outputs") / "temp_video.mp4"
    temp_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path.write_bytes(contents)

    cap = cv2.VideoCapture(str(temp_path))
    results = []
    frame_count = 0
    while cap.isOpened() and frame_count < CONFIG["max_frames"]:
        ret, frame = cap.read()
        if not ret:
            break
        v_boxes, v_labels, v_scores = _infer_image_array(frame)
        dets = [
            np.array([b.xmin, b.ymin, b.xmax, b.ymax], dtype=np.float32)
            for b in v_boxes
        ]
        track_results = TRACKER.update(dets) if CONFIG["enable_tracking"] else []
        labels = list(v_labels)
        anomaly = anomaly_score(labels) if CONFIG["enable_anomaly"] else 0.0
        tamper = 0.0
        results.append(
            {
                "frame": frame_count,
                "boxes": [b.model_dump() for b in _serialize_boxes(v_boxes, v_labels, v_scores, track_results)],
                "anomaly_score": anomaly,
                "tamper_score": tamper,
            }
        )
        frame_count += 1
    cap.release()
    return JSONResponse(content={"frames": results})


@app.get("/detect_rtsp")
def detect_rtsp(url: str):
    cap = cv2.VideoCapture(url)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    start = time.time()
    results = []
    frame_count = 0
    while cap.isOpened() and frame_count < CONFIG["max_frames"]:
        if time.time() - start > CONFIG["rtsp_timeout_sec"]:
            break
        ret, frame = cap.read()
        if not ret:
            break
        v_boxes, v_labels, v_scores = _infer_image_array(frame)
        dets = [
            np.array([b.xmin, b.ymin, b.xmax, b.ymax], dtype=np.float32)
            for b in v_boxes
        ]
        track_results = TRACKER.update(dets) if CONFIG["enable_tracking"] else []
        labels = list(v_labels)
        anomaly = anomaly_score(labels) if CONFIG["enable_anomaly"] else 0.0
        results.append(
            {
                "frame": frame_count,
                "boxes": [b.model_dump() for b in _serialize_boxes(v_boxes, v_labels, v_scores, track_results)],
                "anomaly_score": anomaly,
            }
        )
        frame_count += 1
    cap.release()
    return JSONResponse(content={"frames": results})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

from __future__ import annotations

import argparse
import random
from pathlib import Path

import mlflow
import numpy as np
import tensorflow as tf
import yaml

from src.mlops.mlflow_utils import log_run_artifacts, log_run_metrics
from src.yolo.dataset import load_classes, load_dataset, parse_label_file, yolo_generator
from src.yolo.metrics import mean_average_precision
from src.yolo.model import make_yolov3_model
from src.yolo.utils import correct_yolo_boxes, decode_netout, do_nms


def demo_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(y_pred))


def eval_map(model, samples, base):
    img_size = base["img_size"]
    anchors = base["anchors"]
    preds = []
    gts = []
    for sample in samples[:5]:
        image = tf.keras.utils.load_img(sample.image_path, target_size=(img_size, img_size))
        image = tf.keras.utils.img_to_array(image) / 255.0
        input_data = np.expand_dims(image, 0)
        yhat = model.predict(input_data, verbose=0)
        boxes = []
        for i in range(len(yhat)):
            boxes += decode_netout(yhat[i][0], anchors[i], base["conf_threshold"], img_size, img_size)
        correct_yolo_boxes(boxes, img_size, img_size, img_size, img_size)
        do_nms(boxes, base["nms_iou"])
        preds.append([[b.xmin, b.ymin, b.xmax, b.ymax, int(np.argmax(b.classes)), float(np.max(b.classes))] for b in boxes])

        gt_labels = parse_label_file(sample.label_path)
        gt_boxes = []
        for cls_id, cx, cy, w, h in gt_labels:
            xmin = int((cx - w / 2) * img_size)
            ymin = int((cy - h / 2) * img_size)
            xmax = int((cx + w / 2) * img_size)
            ymax = int((cy + h / 2) * img_size)
            gt_boxes.append([xmin, ymin, xmax, ymax, cls_id])
        gts.append(gt_boxes)
    return mean_average_precision(preds, gts, num_classes=len(base["classes"]))


def train_once(config, data_dir, demo):
    base = yaml.safe_load(open(config["base_config"], "r", encoding="utf-8"))
    if base.get("classes_path"):
        base["classes"] = load_classes(Path(base["classes_path"]))
    img_size = base["img_size"]
    classes = base["classes"]
    model = make_yolov3_model(num_classes=len(classes))

    model.compile(optimizer=tf.keras.optimizers.Adam(config["learning_rate"]), loss=demo_loss)

    samples = load_dataset(data_dir)
    gen = yolo_generator(
        samples,
        img_size,
        blur=config["augment"]["blur"],
        low_light=config["augment"]["low_light"],
    )
    images = []
    for image, _labels in gen:
        images.append(image)
    if not images:
        raise RuntimeError("No samples found in dataset.")
    x = np.stack(images, axis=0)
    y = [np.zeros((x.shape[0], img_size // 32, img_size // 32, 3 * (len(classes) + 5))),
         np.zeros((x.shape[0], img_size // 16, img_size // 16, 3 * (len(classes) + 5))),
         np.zeros((x.shape[0], img_size // 8, img_size // 8, 3 * (len(classes) + 5)))]

    start = tf.timestamp().numpy()
    history = model.fit(x, y, epochs=config["epochs"], batch_size=config["batch_size"], verbose=0)
    duration = float(tf.timestamp().numpy() - start)
    fps = float(x.shape[0] / max(duration, 1e-6))
    metrics = {
        "loss": float(history.history["loss"][-1]),
        "mAP": eval_map(model, samples, base),
        "fps": fps,
        "latency": float(duration / max(x.shape[0], 1)),
    }
    return model, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--sweep", type=int, default=1)
    args = parser.parse_args()

    config = yaml.safe_load(open(args.config, "r", encoding="utf-8"))
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment"])

    for run_idx in range(args.sweep):
        with mlflow.start_run(run_name=f"demo-{run_idx}"):
            base = yaml.safe_load(open(config["base_config"], "r", encoding="utf-8"))
            mlflow.log_param("anchors", base["anchors"])
            mlflow.log_param("conf_threshold", base["conf_threshold"])
            mlflow.log_param("nms_iou", base["nms_iou"])
            mlflow.log_param("img_size", base["img_size"])
            mlflow.log_param("lr", config["learning_rate"])
            mlflow.log_param("batch", config["batch_size"])
            model, metrics = train_once(config, args.data, args.demo)
            log_run_metrics(metrics)
            log_run_artifacts(model)


if __name__ == "__main__":
    main()

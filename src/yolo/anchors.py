from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def iou_wh(box, clusters):
    x = np.minimum(clusters[:, 0], box[0])
    y = np.minimum(clusters[:, 1], box[1])
    intersection = x * y
    box_area = box[0] * box[1]
    cluster_area = clusters[:, 0] * clusters[:, 1]
    return intersection / (box_area + cluster_area - intersection + 1e-9)


def kmeans_anchors(boxes, n_anchors=9, img_size=416):
    data = np.array(boxes)
    data = data[data[:, 0] > 0]
    data = data[data[:, 1] > 0]
    km = KMeans(n_clusters=n_anchors, n_init=10, random_state=42)
    km.fit(data)
    anchors = km.cluster_centers_
    anchors = anchors[np.argsort(anchors[:, 0] * anchors[:, 1])]
    anchors = anchors / img_size
    return anchors.reshape(3, 3, 2)

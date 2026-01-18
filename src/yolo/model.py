from __future__ import annotations

from typing import List, Tuple

import tensorflow as tf
from tensorflow.keras.layers import (
    Add,
    BatchNormalization,
    Concatenate,
    Conv2D,
    Input,
    LeakyReLU,
    UpSampling2D,
    ZeroPadding2D,
)
from tensorflow.keras.models import Model


def make_yolov3_model(num_classes: int = 80) -> Model:
    conv_index = {"i": 0}

    def conv_block(x, filters, kernel, strides=1, bn=True, leaky=True):
        if strides > 1:
            x = ZeroPadding2D(((1, 0), (1, 0)))(x)
            padding = "valid"
        else:
            padding = "same"

        idx = conv_index["i"]
        conv_name = f"conv_{idx}"
        conv_index["i"] += 1

        x = Conv2D(
            filters,
            kernel,
            strides=strides,
            padding=padding,
            use_bias=not bn,
            name=conv_name,
        )(x)
        if bn:
            x = BatchNormalization(name=f"bn_{idx}")(x)
        if leaky:
            x = LeakyReLU(alpha=0.1, name=f"leaky_{idx}")(x)
        return x

    def residual_block(x, filters, blocks):
        for _ in range(blocks):
            shortcut = x
            x = conv_block(x, filters // 2, 1)
            x = conv_block(x, filters, 3)
            x = Add()([shortcut, x])
        return x

    inputs = Input(shape=(None, None, 3))
    x = conv_block(inputs, 32, 3)
    x = conv_block(x, 64, 3, strides=2)
    x = residual_block(x, 64, 1)
    x = conv_block(x, 128, 3, strides=2)
    x = residual_block(x, 128, 2)
    x = conv_block(x, 256, 3, strides=2)
    x = residual_block(x, 256, 8)
    route_1 = x
    x = conv_block(x, 512, 3, strides=2)
    x = residual_block(x, 512, 8)
    route_2 = x
    x = conv_block(x, 1024, 3, strides=2)
    x = residual_block(x, 1024, 4)

    x = conv_block(x, 512, 1)
    x = conv_block(x, 1024, 3)
    x = conv_block(x, 512, 1)
    x = conv_block(x, 1024, 3)
    x = conv_block(x, 512, 1)

    y1 = conv_block(x, 1024, 3)
    y1 = conv_block(y1, 3 * (num_classes + 5), 1, bn=False, leaky=False)

    x = conv_block(x, 256, 1)
    x = UpSampling2D(2)(x)
    x = Concatenate()([x, route_2])

    x = conv_block(x, 256, 1)
    x = conv_block(x, 512, 3)
    x = conv_block(x, 256, 1)
    x = conv_block(x, 512, 3)
    x = conv_block(x, 256, 1)
    y2 = conv_block(x, 512, 3)
    y2 = conv_block(y2, 3 * (num_classes + 5), 1, bn=False, leaky=False)

    x = conv_block(x, 128, 1)
    x = UpSampling2D(2)(x)
    x = Concatenate()([x, route_1])

    x = conv_block(x, 128, 1)
    x = conv_block(x, 256, 3)
    x = conv_block(x, 128, 1)
    x = conv_block(x, 256, 3)
    x = conv_block(x, 128, 1)
    y3 = conv_block(x, 256, 3)
    y3 = conv_block(y3, 3 * (num_classes + 5), 1, bn=False, leaky=False)

    return Model(inputs, [y1, y2, y3], name="yolov3")

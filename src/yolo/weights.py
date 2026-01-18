from __future__ import annotations

import numpy as np


class WeightReader:
    def __init__(self, weight_file: str):
        self.offset = 0
        with open(weight_file, "rb") as wf:
            self.header = np.fromfile(wf, dtype=np.int32, count=5)
            self.all_weights = np.fromfile(wf, dtype=np.float32)

    def read_bytes(self, size: int) -> np.ndarray:
        self.offset += size
        return self.all_weights[self.offset - size : self.offset]

    def load_weights(self, model) -> None:
        conv_layers = []
        for layer in model.layers:
            if layer.name.startswith("conv_"):
                idx = int(layer.name.split("_")[1])
                conv_layers.append((idx, layer))
        conv_layers.sort(key=lambda x: x[0])

        for idx, conv_layer in conv_layers:
            bn_layer = None
            try:
                bn_layer = model.get_layer(f"bn_{idx}")
            except ValueError:
                bn_layer = None

            kernel_shape = conv_layer.kernel.shape
            filters = int(kernel_shape[-1])
            kernel_size = int(kernel_shape[0])
            in_dim = int(kernel_shape[2])

            if bn_layer is not None:
                bn_weights = self.read_bytes(4 * filters)
                bn_weights = bn_weights.reshape((4, filters))
                bn_weights = bn_weights[[1, 0, 2, 3]]
            else:
                bias = self.read_bytes(filters)

            conv_shape = (filters, in_dim, kernel_size, kernel_size)
            conv_weights = self.read_bytes(np.prod(conv_shape))
            conv_weights = conv_weights.reshape(conv_shape)
            conv_weights = conv_weights.transpose([2, 3, 1, 0])

            if bn_layer is not None:
                conv_layer.set_weights([conv_weights])
                bn_layer.set_weights([bn_weights[0], bn_weights[1], bn_weights[2], bn_weights[3]])
            else:
                conv_layer.set_weights([conv_weights, bias])

        if self.offset != self.all_weights.size:
            unused = self.all_weights.size - self.offset
            if unused > 0:
                pass

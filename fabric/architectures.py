"""Declarative vision models. Shapes exclude the batch dimension."""

import hashlib
import json
import math

SMALL_CNN = {
    "version": 1,
    "blocks": [
        {"type": "Conv2D", "filters": 8, "kernel": 3, "stride": 2},
        {"type": "ReLU"},
        {"type": "MaxPool", "size": 4},
        {"type": "Flatten"},
        {"type": "Dense", "units": "classes"},
    ],
}
FIELDS = {
    "Conv2D": {"filters", "kernel", "stride"},
    "ReLU": set(),
    "MaxPool": {"size"},
    "Flatten": set(),
    "Dense": {"units"},
}
SMALL_DETECTOR = {
    "version": 1,
    "blocks": [
        {"type": "Conv2D", "filters": 16, "kernel": 5, "stride": 4},
        {"type": "ReLU"},
        {"type": "Conv2D", "filters": 32, "kernel": 3, "stride": 2},
        {"type": "ReLU"},
        {"type": "MaxPool", "size": 2},
    ],
    "anchor_sizes": [32, 96, 256],
    "roi_size": 3,
    "head_features": 128,
}


def inspect_network(spec, classes, mode="classification", features=None):
    detection = mode == "detection"
    fields = set(SMALL_DETECTOR if detection else SMALL_CNN)
    if (
        not isinstance(spec, dict)
        or set(spec) != fields
        or type(spec["version"]) is not int
        or spec["version"] != 1
    ):
        raise ValueError("Choose a version 1 architecture with a list of blocks.")
    blocks = spec["blocks"]
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 64:
        raise ValueError("Add between 1 and 64 blocks.")
    input_size = 640 if detection else 224
    if mode == "tabular" and (not isinstance(features, int) or features < 1):
        raise ValueError("Select numeric input features first.")
    shape = [features] if mode == "tabular" else [3, input_size, input_size]
    layers = []
    total = 0
    for number, block in enumerate(blocks, 1):
        kind = block.get("type") if isinstance(block, dict) else None
        label = f"Layer {number} ({kind})"
        if (
            not isinstance(kind, str)
            or kind not in FIELDS
            or set(block) != FIELDS[kind] | {"type"}
        ):
            raise ValueError(f"{label}: unknown block type or settings.")
        previous = shape
        params = 0
        if detection and kind in ("Flatten", "Dense"):
            raise ValueError(
                f"{label}: the detector backbone must preserve a spatial feature map."
            )

        def positive(key):
            value = block[key]
            if type(value) is not int or not 1 <= value <= 65536:
                raise ValueError(
                    f"{label}: {key} must be a positive integer up to 65536."
                )
            return value

        if kind in ("Conv2D", "MaxPool", "Flatten") and len(shape) != 3:
            raise ValueError(
                f"{label}: expected [channels, height, width], received {shape}."
            )
        if kind == "Conv2D":
            filters, kernel, stride = (
                positive("filters"),
                positive("kernel"),
                positive("stride"),
            )
            if kernel not in (1, 3, 5, 7) or stride > 8:
                raise ValueError(f"{label}: choose kernel 1, 3, 5 or 7 and stride 1–8.")
            params = filters * (shape[0] * kernel**2 + 1)
            shape = [
                filters,
                (shape[1] - 1) // stride + 1,
                (shape[2] - 1) // stride + 1,
            ]
        elif kind == "MaxPool":
            size = positive("size")
            if size > min(shape[1:]):
                raise ValueError(
                    f"{label}: expected height and width of at least {size}, received {shape}."
                )
            shape = [shape[0], shape[1] // size, shape[2] // size]
        elif kind == "Flatten":
            shape = [math.prod(shape)]
        elif kind == "Dense":
            if len(shape) != 1:
                raise ValueError(
                    f"{label}: expected [features], received {shape}. Add Flatten before Dense."
                )
            if block["units"] == "classes" and number != len(blocks):
                raise ValueError(f"{label}: the class output must be the final layer.")
            units = classes if block["units"] == "classes" else positive("units")
            params = (shape[0] + 1) * units
            shape = [units]
        if detection and kind in ("Conv2D", "MaxPool"):
            step = block["stride"] if kind == "Conv2D" else block["size"]
            if step not in (1, 2, 4, 8):
                raise ValueError(
                    f"{label}: choose a power-of-two downsampling factor up to 8."
                )
        total += params
        if total > 16_000_000 or math.prod(shape) > 4_000_000:
            raise ValueError(
                f"{label}: use at most 16M parameters in the network and 4M output values per layer."
            )
        layers.append(dict(input=previous, output=shape, parameters=params))
    if detection:
        channels, height, width = shape
        if width not in (5, 10, 20, 40, 80) or not any(
            b["type"] == "Conv2D" for b in blocks
        ):
            raise ValueError(
                f"Backbone output is {channels} × {height} × {width}. Include a convolution and downsample to 5, 10, 20, 40 or 80 pixels per side."
            )
        anchors, roi, hidden = (
            spec["anchor_sizes"],
            spec["roi_size"],
            spec["head_features"],
        )
        if (
            not isinstance(anchors, list)
            or not 1 <= len(anchors) <= 8
            or any(type(a) is not int or not 1 <= a <= input_size for a in anchors)
            or len(set(anchors)) != len(anchors)
        ):
            raise ValueError(
                "Choose 1–8 distinct anchor sizes between 1 and 640 pixels."
            )
        if type(roi) is not int or not 1 <= roi <= min(7, width):
            raise ValueError(
                f"ROI pooling size must be between 1 and {min(7, width)} for this feature map."
            )
        if type(hidden) is not int or not 1 <= hidden <= 1024:
            raise ValueError("Choose 1–1,024 features in the box head.")
        total += channels * (9 * channels + 1) + 15 * len(anchors) * (channels + 1)
        total += hidden * (channels * roi**2 + 1) + (hidden + 1) * (
            hidden + 5 * (classes + 1)
        )
        if total > 16_000_000:
            raise ValueError(
                "The detector exceeds 16M parameters. Reduce the backbone or box head."
            )
    elif blocks[-1] != {"type": "Dense", "units": "classes"}:
        raise ValueError("Finish with a Dense block whose output is Project classes.")
    revision = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return dict(layers=layers, parameters=total, revision=revision)


def build_layers(spec, info):
    from torch import nn

    layers = []
    for block, layer in zip(spec["blocks"], info["layers"]):
        kind = block["type"]
        if kind == "Conv2D":
            module = nn.Conv2d(
                layer["input"][0],
                block["filters"],
                block["kernel"],
                stride=block["stride"],
                padding=block["kernel"] // 2,
            )
        elif kind == "MaxPool":
            module = nn.MaxPool2d(block["size"])
        elif kind == "Flatten":
            module = nn.Flatten()
        elif kind == "ReLU":
            module = nn.ReLU()
        else:
            module = nn.Linear(layer["input"][0], layer["output"][0])
        layers.append(module)
    return nn.Sequential(*layers)


def build_network(spec, classes):
    from torch import nn

    layers = build_layers(spec, inspect_network(spec, classes))
    # Keep the final linear layer accessible through the existing classifier API.
    net = nn.Sequential()
    net.add_module("classifier", layers)
    return net


def build_detector(spec, classes):
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.anchor_utils import AnchorGenerator
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor, TwoMLPHead
    from torchvision.ops import MultiScaleRoIAlign

    info = inspect_network(spec, classes, "detection")
    backbone = build_layers(spec, info)
    channels = info["layers"][-1]["output"][0]
    backbone.out_channels = channels
    roi, hidden = spec["roi_size"], spec["head_features"]
    return FasterRCNN(
        backbone,
        num_classes=None,
        min_size=640,
        max_size=640,
        box_score_thresh=0.001,
        rpn_anchor_generator=AnchorGenerator(
            (tuple(spec["anchor_sizes"]),), ((0.5, 1.0, 2.0),)
        ),
        rpn_pre_nms_top_n_train=500,
        rpn_pre_nms_top_n_test=300,
        rpn_post_nms_top_n_train=200,
        rpn_post_nms_top_n_test=100,
        box_roi_pool=MultiScaleRoIAlign(["0"], roi, 2),
        box_head=TwoMLPHead(channels * roi**2, hidden),
        box_predictor=FastRCNNPredictor(hidden, classes + 1),
    )

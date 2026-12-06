"""Declarative image classifiers. Shapes exclude the batch dimension."""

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


def inspect_network(spec, classes):
    if (
        not isinstance(spec, dict)
        or set(spec) != {"version", "blocks"}
        or type(spec["version"]) is not int
        or spec["version"] != 1
    ):
        raise ValueError("Choose a version 1 architecture with a list of blocks.")
    blocks = spec["blocks"]
    if not isinstance(blocks, list) or not 1 <= len(blocks) <= 64:
        raise ValueError("Add between 1 and 64 blocks.")
    shape = [3, 224, 224]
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
        total += params
        if total > 16_000_000 or math.prod(shape) > 4_000_000:
            raise ValueError(
                f"{label}: use at most 16M parameters in the network and 4M output values per layer."
            )
        layers.append(dict(input=previous, output=shape, parameters=params))
    if blocks[-1] != {"type": "Dense", "units": "classes"}:
        raise ValueError("Finish with a Dense block whose output is Project classes.")
    revision = hashlib.sha256(
        json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    return dict(layers=layers, parameters=total, revision=revision)


def build_network(spec, classes):
    from torch import nn

    info = inspect_network(spec, classes)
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
    # Keep the final linear layer accessible through the existing classifier API.
    net = nn.Sequential()
    net.add_module("classifier", nn.Sequential(*layers))
    return net

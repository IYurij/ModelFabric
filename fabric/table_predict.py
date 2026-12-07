"""Predict from a ModelFabric tabular export. Requires NumPy."""

import json
import math
import sys
from pathlib import Path

import numpy as np


def predict_batch(model, values):
    x = (np.asarray(values, dtype=np.float64) - model["mean"]) / model["scale"]
    if not np.isfinite(x).all():
        raise ValueError("Enter finite numeric values for every feature.")
    if model["algorithm"] == "majority":
        return [model["majority"]] * len(x)
    for layer in model["layers"]:
        if layer["type"] == "Dense":
            x = x @ layer["weights"] + layer["bias"]
        else:
            x = np.maximum(x, 0)
    if not np.isfinite(x).all():
        raise ValueError("These inputs exceed the model's numeric range.")
    if model["task"] == "regression":
        return x[:, 0].tolist()
    return [model["classes"][i] for i in x.argmax(axis=1)]


def predict_row(model, row):
    if set(row) != set(model["features"]):
        raise ValueError(
            "Enter exactly these features: " + ", ".join(model["features"])
        )
    values = []
    for feature in model["features"]:
        try:
            number = float(row[feature])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Enter a number for {feature}.") from None
        if isinstance(row[feature], bool) or not math.isfinite(number):
            raise ValueError(f"Enter a finite number for {feature}.")
        values.append(number)
    return predict_batch(model, [values])[0]


if __name__ == "__main__":
    model = json.loads(
        Path(__file__).with_name("model.json").read_text(encoding="utf8")
    )
    row = json.loads(sys.stdin.read())
    print(json.dumps(predict_row(model, row), ensure_ascii=True, allow_nan=False))

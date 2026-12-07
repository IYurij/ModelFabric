"""Deterministic directional-filter lab with independent, perturbed test images."""

import base64
import io
import numpy as np
from PIL import Image
from .programs import STRIPE_INPUTS
from .table_predict import stripe_values
from .tabular import split_rows

COUNT = 48
PARTS = split_rows([str(i + 2) for i in range(COUNT)])


def example(index):
    test = index in PARTS["test"]
    angle = (0, 22, 48, 65)[PARTS["test"].index(index) % 4] if test else 0
    return dict(
        label=["Horizontal", "Vertical"][index % 2],
        rotation=angle,
        noise=0.16 if test else 0.0,
    )


def pixels(index):
    info = example(index)
    rng = np.random.default_rng(100 + index)
    angle = np.deg2rad((90 if index % 2 == 0 else 0) + info["rotation"])
    y, x = np.mgrid[:32, :32]
    phase = x * np.cos(angle) + y * np.sin(angle) + rng.uniform(0, 6)
    raw = np.where(np.sin(phase * 2 * np.pi / rng.uniform(5, 10)) > 0, 0.85, 0.15)
    return (
        np.rint(255 * np.clip(raw + rng.normal(0, info["noise"], raw.shape), 0, 1))
        / 255
    )


def csv_bytes():
    rows = [",".join([*STRIPE_INPUTS, "orientation"])]
    for i in range(COUNT):
        rows.append(
            ",".join([*(str(v) for v in stripe_values(pixels(i))), example(i)["label"]])
        )
    return ("\n".join(rows) + "\n").encode()


def preview(index):
    raw = pixels(index)
    stream = io.BytesIO()
    Image.fromarray((raw * 255).astype("uint8")).save(stream, "PNG")
    return dict(
        **example(index),
        image="data:image/png;base64," + base64.b64encode(stream.getvalue()).decode(),
        values=stripe_values(raw),
    )

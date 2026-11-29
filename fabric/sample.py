"""Synthetic inspection images for the built-in reproducible example."""

import io
import math
import random
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFilter
from .media import image_from
from .metrics import iou


def _render_bearing(seed, defect, size):
    rng = random.Random(seed)
    scene = Image.new("RGB", (size, size), "#272b2f")
    d = ImageDraw.Draw(scene)
    center = size * 0.5
    jitter = rng.uniform(-0.04, 0.04) * size
    cx, cy = center + jitter, center - jitter
    scale = rng.uniform(0.93, 1.02)

    def ellipse(radius, color, width=0):
        r = radius * size * scale
        box = (cx - r, cy - r, cx + r, cy + r)
        if width:
            d.ellipse(box, outline=color, width=width)
        else:
            d.ellipse(box, fill=color)

    for band in range(118, -1, -1):
        r = band / 300
        steel = 100 + int(30 * math.sin(band * 0.26) + 42 * math.sin(band * 0.09))
        if 65 < band < 94:
            steel = 46 + int(12 * math.sin(band * 0.34))
        if band < 44:
            steel = 34
        brightness = max(8, min(240, steel + rng.randint(-6, 6)))
        ellipse(r, (brightness, brightness + 3, brightness + 5))
    for i in range(10):
        a = (i * 0.2 + rng.random() * 0.006) * math.pi
        x = cx + size * 0.263 * scale * math.cos(a)
        y = cy + size * 0.263 * scale * math.sin(a)
        for j in range(20, 0, -1):
            r = size * 0.043 * j / 20
            k = 20 - j
            v = min(234, 60 + k * 8)
            d.ellipse(
                (
                    x - r - k * 0.001 * size,
                    y - r - k * 0.001 * size,
                    x + r - k * 0.001 * size,
                    y + r - k * 0.001 * size,
                ),
                fill=(v, v + 2, v + 4),
            )
    crack_boxes = []
    if defect:
        a = rng.uniform(0, math.tau)
        pts = []
        for rad in (0.18, 0.21, 0.235, 0.25, 0.29, 0.32, 0.36, 0.39):
            a += rng.uniform(-0.08, 0.08)
            pts.append(
                (
                    cx + math.cos(a) * rad * size * scale,
                    cy + math.sin(a) * rad * size * scale,
                )
            )
        width = max(2, size // 75)
        d.line(pts, fill="#14181c", width=width)
        xs, ys = zip(*pts)
        padding = width / 2 + 1
        crack_boxes.append(
            dict(
                label=0,
                xyxy=[
                    min(xs) - padding,
                    min(ys) - padding,
                    max(xs) + padding,
                    max(ys) + padding,
                ],
            )
        )
    return scene.filter(ImageFilter.GaussianBlur(0.35)), crack_boxes


def bearing(seed, defect, size=360):
    return _render_bearing(seed, defect, size)[0]


def sample_data(con, project, mode):
    for seed in [1, 0, *range(2, 30)]:
        stream = io.BytesIO()
        image, boxes = _render_bearing(seed, seed % 2, 360)
        image.save(stream, "PNG")
        stream.seek(0)
        image_from(
            con,
            project,
            stream,
            f"Bearing-{seed + 1:03}.png",
            label=seed % 2 if mode == "classification" and seed >= 2 else None,
            boxes=boxes if mode == "detection" and seed >= 2 else [],
            done=seed >= 2,
        )


def practice_frames(project, media):
    if project.get("template") != "bearing":
        return {}
    # Both practice frames were inserted first in every version of this template.
    return {
        item["id"]: seed
        for item, seed in zip(media[:2], (1, 0))
        if item["name"] == f"Bearing-{seed + 1:03}.png"
    }


@lru_cache(maxsize=2)
def practice_truth(seed):
    return _render_bearing(seed, seed % 2, 360)[1]


def check_practice(mode, seed, label, boxes, confirmed_empty):
    reference = practice_truth(seed)
    if mode == "classification":
        correct = label == seed
        name = "Crack" if seed else "Pass"
        message = f"The reference label is {name}. " + (
            "There is a crack in the ring." if seed else "The ring has no crack."
        )
    elif not reference:
        correct = not boxes and confirmed_empty
        message = (
            "This bearing has no crack. Remove any boxes and confirm that the image contains no objects."
            if not correct
            else "Correct. This clean bearing needs no boxes."
        )
    elif len(boxes) != 1:
        correct = False
        message = (
            "There is one crack. Draw one box around the highlighted area."
            if not boxes
            else "There is one crack. Keep one box around it and remove the extra boxes."
        )
    elif boxes[0]["label"] != 0:
        correct, message = False, "Choose the Crack class for this box."
    else:
        correct = iou(boxes[0]["xyxy"], reference[0]["xyxy"]) >= 0.5
        x, y, a, b = boxes[0]["xyxy"]
        u, v, c, d = reference[0]["xyxy"]
        message = (
            "Correct. Your box covers the crack."
            if correct
            else "Tighten your box around the crack."
            if x <= u and y <= v and a >= c and b >= d
            else "Move or resize your box to cover the highlighted crack."
        )
    return dict(
        correct=correct,
        message=message,
        reference=reference if mode == "detection" else [],
        highlight_empty=mode == "detection" and not reference and not correct,
    )

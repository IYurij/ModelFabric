"""Generate observations and read vehicle-specific plate evidence locally."""

import base64
import io
import json
import math
import re
import subprocess
import tempfile
from collections import defaultdict
from functools import lru_cache
from fractions import Fraction
from pathlib import Path

from PIL import Image, ImageOps

from .media import ff, check
from .legacy import translate_defaults
from .store import BUILTIN_ARCHITECTURES, MEDIA, RUNS, db, get, read_file
from .video import decode_frames


@lru_cache(maxsize=24)
def frame_index(filename):
    data = json.loads(
        ff(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_frames",
                "-show_entries",
                "stream=time_base:frame=best_effort_timestamp,duration",
                "-of",
                "json",
                str(MEDIA / filename),
            ]
        )
    )
    frames = data["frames"]
    check(frames, "This video has no frames.")
    base = Fraction(data["streams"][0]["time_base"])
    check(
        all("best_effort_timestamp" in f for f in frames),
        "A video frame has no presentation timestamp.",
    )
    stamps = [int(f["best_effort_timestamp"]) for f in frames]
    times = [float((stamp - stamps[0]) * base) for stamp in stamps]
    duration = float(int(frames[-1].get("duration") or 0) * base) or (
        times[-1] - times[-2] if len(times) > 1 else 0.04
    )
    return stamps, dict(times=times, end=times[-1] + duration)


def clock(filename):
    return frame_index(filename)[1]


@lru_cache(maxsize=32)
def png_frame(filename, number):
    stamps, timeline = frame_index(filename)
    check(0 <= number < len(stamps), "Choose an existing frame.")
    command = ["ffmpeg", "-nostdin", "-v", "error"]
    video = ["-i", str(MEDIA / filename), "-map", "0:v:0", "-vf"]
    output = [
        "-frames:v",
        "1",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "png",
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    at = timeline["times"][number]
    stamp = stamps[number]
    # Seek near the frame, then select its original stream PTS, including B-frames.
    if (
        at > 1
        and stamp
        not in stamps[max(0, number - 1) : number] + stamps[number + 1 : number + 2]
    ):
        image = ff(
            command
            + ["-copyts", "-ss", str(at - 1)]
            + video
            + [f"select=eq(pts\\,{stamp})"]
            + output
        )
        if image:
            return image
    # Duplicate timestamps and unusual container start offsets need the ordinal.
    return ff(command + video + [f"select=eq(n\\,{number})"] + output)


def crop(image, rect):
    x, y, r, b = rect
    return image.crop(
        (int(x), int(y), max(int(x) + 1, math.ceil(r)), max(int(y) + 1, math.ceil(b)))
    )


def detector_rows(analysis):
    with db() as con:
        for row in con.execute(
            "select number,data from video_frames where analysis=? order by number",
            (analysis,),
        ):
            yield row["number"], json.loads(row["data"])


def crossed(line, direction, p, q):
    x, y, r, b = line
    dx, dy = r - x, b - y
    a = dx * (p[1] - y) - dy * (p[0] - x)
    z = dx * (q[1] - y) - dy * (q[0] - x)
    if not (direction * a < 0 and direction * z > 0):
        return False
    f = a / (a - z)
    u = (p[0] + f * (q[0] - p[0]) - x) * dx + (p[1] + f * (q[1] - p[1]) - y) * dy
    return 0 <= u <= dx * dx + dy * dy


def classifier_classes(snap, legacy):
    if legacy:
        translate_defaults(snap["project"])
    return snap["project"]["classes"]


def load_classifier(key):
    from .learning import restore_model

    with db() as con:
        run = get(con, "runs", key)
        legacy = (
            get(con, "projects", run["project"]).get("template") == "legacy-bearing"
        )
    snap = read_file(RUNS / key / "snapshot.json")
    check(
        run["best"] is not None and snap["project"]["mode"] == "classification",
        "Choose a trained crop classifier.",
    )
    classes = classifier_classes(snap, legacy)
    net = restore_model(
        run.get("architecture", BUILTIN_ARCHITECTURES["classification"]),
        len(classes),
        RUNS / key / "best.pt",
        snap.get("definition"),
    )
    return net, classes


def derive(rule, job, media):
    from contextlib import ExitStack, closing
    from .learning import predict_image
    import torch

    signals = [s for s in rule.signals if s.source in ("motion", "classifier", "line")]
    labels = {r.id: r.label for r in rule.roles}
    models = {}
    for s in signals:
        check(
            labels[s.role] in job["classes"],
            "A role class is missing from the detector snapshot.",
        )
        if s.source == "classifier":
            check(s.model, "Select a trained crop classifier.")
            if s.model not in models:
                models[s.model] = load_classifier(s.model)
            classes = models[s.model][1]
            check(
                s.positive in classes
                and s.obscured in classes
                and s.positive != s.obscured,
                "Choose distinct active and obscured classifier labels.",
            )
    marks = []
    states = {}
    anchors = {}
    previous = {}

    def flush(key, end):
        signal, track = key
        start, value = states.pop(key)
        if end > start:
            marks.append(
                dict(signal=signal, track=track, start=start, end=end, value=value)
            )

    timeline = clock(media["file"])
    with ExitStack() as stack, torch.inference_mode():
        images = (
            stack.enter_context(closing(decode_frames(MEDIA / media["file"])))
            if models
            else None
        )
        for n, row in detector_rows(job["id"]):
            image = next(images)[1] if images else None
            t = row["time"]
            seen = set()
            for s in signals:
                for box in row["pred"]:
                    if job["classes"][box["label"]] != labels[s.role]:
                        continue
                    track = str(box["track"])
                    key = (s.id, track)
                    seen.add(key)
                    x, y, r, b = box["xyxy"]
                    center = ((x + r) / 2, (y + b) / 2)
                    if s.source == "line":
                        point = (center[0] / row["width"], center[1] / row["height"])
                        lx, ly, rx, ry = s.line
                        side = (rx - lx) * (point[1] - ly) - (ry - ly) * (point[0] - lx)
                        if abs(side) > 1e-10:
                            if key in previous and crossed(
                                s.line, s.direction, previous[key], point
                            ):
                                marks.append(
                                    dict(
                                        signal=s.id,
                                        track=track,
                                        start=t,
                                        end=t,
                                        value="active",
                                    )
                                )
                            previous[key] = point
                        continue
                    if s.source == "motion":
                        if (
                            key not in anchors
                            or math.dist(center, anchors[key][0]) > s.tolerance
                        ):
                            # A single observation gives no evidence of stationary motion.
                            if key in states:
                                flush(key, t)
                            anchors[key] = (center, t)
                        value = (
                            "active"
                            if t > anchors[key][1]
                            and t - anchors[key][1] + 1e-9 >= s.minimum
                            else "inactive"
                        )
                    else:
                        net, classes = models[s.model]
                        prediction = predict_image(
                            net, crop(image, box["xyxy"]), "classification", 0, "cpu"
                        )
                        label = classes[prediction["pred"]]
                        value = (
                            "unknown"
                            if prediction["score"] < s.confidence or label == s.obscured
                            else ("active" if label == s.positive else "inactive")
                        )
                    if key in states and states[key][1] != value:
                        flush(key, t)
                    if key not in states:
                        states[key] = (t, value)
            for key in set(states) - seen:
                flush(key, t)
            for table in (anchors, previous):
                for key in set(table) - seen:
                    del table[key]
        for key in list(states):
            flush(key, timeline["end"])
    return marks


def read_plates(images):
    if not images:
        return []
    with tempfile.TemporaryDirectory() as temp:
        for i, im in enumerate(images):
            im = ImageOps.autocontrast(im.convert("L"))
            scale = min(4, 1200 / max(im.size))
            im.resize(
                (max(1, round(im.width * scale)), max(1, round(im.height * scale))),
                Image.Resampling.LANCZOS,
            ).convert("RGB").save(Path(temp) / f"{i:04}.png")
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(Path(__file__).with_name("plate_ocr.ps1")),
                "-Folder",
                temp,
            ],
            capture_output=True,
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode:
            raise ValueError(
                "Windows OCR could not read the crops. Check the installed recognition language."
            )
        return [
            re.sub(r"[^A-Z0-9]", "", s.upper())
            for s in json.loads(result.stdout.decode("utf-8-sig"))
        ]


def plate_evidence(events, rule, job, media):
    label = next(r.label for r in rule.roles if r.id == rule.plate_role)
    check(rule.plate_label in job["classes"], "Choose a plate class in this detector.")
    rows = detector_rows(job["id"])
    for e in events:
        e["plate"] = dict(text=None, status="review", crops=[])
    ordered = sorted(events, key=lambda e: e["end"])
    start = 0
    for number, row in rows:
        t = row["time"]
        while start < len(ordered) and ordered[start]["end"] < t - 0.5:
            start += 1
        if start == len(ordered):
            break
        cars = [b for b in row["pred"] if job["classes"][b["label"]] == label]
        plates = defaultdict(list)
        for b in row["pred"]:
            if job["classes"][b["label"]] != rule.plate_label:
                continue
            x, y, r, bottom = b["xyxy"]
            owners = [
                car
                for car in cars
                if car["xyxy"][0] <= x < r <= car["xyxy"][2]
                and car["xyxy"][1] <= y < bottom <= car["xyxy"][3]
            ]
            if len(owners) == 1:
                plates[str(owners[0]["track"])].append(b)
        for i in range(start, len(ordered)):
            e = ordered[i]
            if e["end"] > t + 0.5:
                break
            track = e["actors"].get(rule.plate_role)
            if len(plates[track]) == 1:
                candidates = e["plate"]["crops"]
                candidates.append(
                    dict(
                        track=track, time=t, frame=number, rect=plates[track][0]["xyxy"]
                    )
                )
                candidates.sort(key=lambda v: abs(v["time"] - e["end"]))
                del candidates[5:]
    for e in events:
        crops = e["plate"]["crops"]
        images = []
        for c in crops:
            with Image.open(io.BytesIO(png_frame(media["file"], c["frame"]))) as im:
                images.append(crop(im, c["rect"]).convert("RGB"))
        try:
            readings = read_plates(images)
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            readings = [""] * len(images)
            e["plate"]["error"] = str(exc)
        for c, im, text in zip(crops, images, readings, strict=True):
            stream = io.BytesIO()
            im.thumbnail((640, 240))
            im.save(stream, "PNG")
            c.update(image=base64.b64encode(stream.getvalue()).decode(), reading=text)
        distinct = {r for r in readings if r}
        if len(distinct) == 1 and sum(bool(r) for r in readings) >= 2:
            e["plate"].update(text=next(iter(distinct)), status="read")

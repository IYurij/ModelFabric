"""Presentation-order video decoding and shot-local detection tracks."""

import json
import subprocess
from contextlib import contextmanager
from fractions import Fraction

import numpy as np
from PIL import Image

from .media import check, ff
from .metrics import iou


@contextmanager
def output_pipe(args):
    process = subprocess.Popen(
        args,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        yield process.stdout
        check(process.wait() == 0, "FFmpeg could not finish decoding this video.")
    finally:
        if process.poll() is None:
            process.kill()
        process.stdout.close()
        process.wait()


def decode_frames(path):
    """Pair decoded RGB frames with integer timestamps from the same video stream."""
    stream = json.loads(
        ff(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=time_base",
                "-of",
                "json",
                str(path),
            ]
        )
    )["streams"][0]
    base = Fraction(stream["time_base"])
    probe = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp,duration",
        "-of",
        "compact",
        str(path),
    ]
    decode = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-xerror",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-fps_mode",
        "passthrough",
        "-c:v",
        "ppm",
        "-f",
        "image2pipe",
        "pipe:1",
    ]
    with output_pipe(probe) as metadata, output_pipe(decode) as pixels:
        previous = first = None
        for line in metadata:
            if not line.startswith(b"frame|"):
                continue
            fields = dict(
                part.split(b"=", 1)
                for part in line.strip().split(b"|")[1:]
                if b"=" in part
            )
            stamp = fields.get(b"best_effort_timestamp", b"N/A")
            check(stamp != b"N/A", "A video frame has no presentation timestamp.")
            pts = int(stamp)
            check(
                previous is None or pts >= previous,
                "Video timestamps are out of presentation order.",
            )
            first = pts if first is None else first
            previous = pts
            check(pixels.readline() == b"P6\n", "Frame and timestamp counts differ.")
            width, height = map(int, pixels.readline().split())
            check(pixels.readline() == b"255\n", "Unsupported decoded pixel format.")
            rgb = pixels.read(width * height * 3)
            check(len(rgb) == width * height * 3, "The last video frame is incomplete.")
            duration = fields.get(b"duration", b"N/A")
            yield (
                dict(
                    pts=pts,
                    time_base=str(base),
                    source_time=float(pts * base),
                    time=float((pts - first) * base),
                    duration=float(int(duration) * base) if duration != b"N/A" else 0,
                ),
                Image.frombytes("RGB", (width, height), rgb),
            )
        check(
            first is not None and not pixels.read(1),
            "Frame and timestamp counts differ.",
        )


class ShotTracker:
    """Match same-class boxes to recent tracks using motion and overlap."""

    def __init__(self):
        self.scene = None
        self.shot = 1
        self.next_id = 1
        self.tracks = {}

    def update(self, image, boxes, time):
        scene = np.asarray(
            image.resize((32, 24), Image.Resampling.BOX), dtype=np.float32
        )
        if self.scene is not None and np.abs(scene - self.scene).mean() > 65:
            self.shot += 1
            self.tracks.clear()
        self.scene = scene
        candidates = []
        for track_id, (label, rect, velocity, last, missed) in list(
            self.tracks.items()
        ):
            elapsed = time - last
            if missed and (elapsed > 0.6 or missed > 3):
                del self.tracks[track_id]
                continue
            expected = rect + velocity * min(elapsed, 0.6)
            for index, box in enumerate(boxes):
                if box["label"] == label:
                    overlap = max(iou(expected, box["xyxy"]), iou(rect, box["xyxy"]))
                    if overlap >= 0.2:
                        candidates.append((overlap, track_id, index))
            self.tracks[track_id] = (label, rect, velocity, last, missed + 1)
        matches = {}
        used = set()
        for _, track_id, index in sorted(candidates, reverse=True):
            if index not in matches and track_id not in used:
                matches[index] = track_id
                used.add(track_id)
        for index, box in enumerate(boxes):
            rect = np.array(box["xyxy"])
            velocity = np.zeros(4)
            if index in matches:
                track_id = matches[index]
                _, old, _, last, _ = self.tracks[track_id]
                if time > last:
                    velocity = (rect - old) / (time - last)
            else:
                track_id = self.next_id
                self.next_id += 1
            self.tracks[track_id] = (box["label"], rect, velocity, time, 0)
            box["track"] = track_id
        return self.shot

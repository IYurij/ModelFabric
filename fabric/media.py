import hashlib
import io
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from .store import MEDIA, db, dump, get, records, save, uid


def check(value, message):
    if not value:
        raise ValueError(message)


def thumbnail(image):
    check(image["kind"] == "image", "Only images have thumbnails.")
    cache = MEDIA / "thumbnails"
    cache.mkdir(exist_ok=True)
    path = cache / (image["file"] + ".jpg")
    if not path.exists():
        with Image.open(MEDIA / image["file"]) as source:
            source.thumbnail((320, 240), Image.Resampling.LANCZOS)
            # Publish atomically so concurrent grid requests always get a complete file.
            temp = cache / (uid() + ".tmp")
            try:
                source.convert("RGB").save(temp, "JPEG", quality=82)
                try:
                    temp.rename(path)
                except FileExistsError:
                    pass
            finally:
                temp.unlink(missing_ok=True)
    return path


def add(con, project, data):
    data = {
        "id": uid(),
        "group": "",
        "source": None,
        "time": None,
        "notes": "",
        "label": None,
        "boxes": [],
        "done": False,
        "excluded": False,
        **data,
    }
    con.execute("insert into media values(?,?,?)", (data["id"], project, dump(data)))
    return data


def ff(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=180,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        check(
            result.returncode == 0, "FFmpeg could not read the file or extract a frame."
        )
        return result.stdout
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        raise ValueError(
            "Check that FFmpeg is installed and the video is accessible."
        ) from exc


def image_from(con, project, stream, name, **extra):
    try:
        with Image.open(stream) as src:
            img = ImageOps.exif_transpose(src).convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not read image {name}") from exc
    digest = hashlib.sha256(str(img.size).encode() + img.tobytes()).hexdigest()
    path = MEDIA / (digest + ".png")
    if not path.exists():
        tmp = MEDIA / (uid() + ".tmp")
        try:
            img.save(tmp, "PNG")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return add(
        con,
        project,
        {
            "kind": "image",
            "name": name,
            "file": path.name,
            "width": img.width,
            "height": img.height,
            "group": "img-" + digest,
            **extra,
        },
    )


def import_files(project, files, paths, coco, folder_labels):
    return len(import_media_ids(project, files, paths, coco, folder_labels))


def import_media_ids(project, files, paths, coco, folder_labels):
    with db() as con:
        con.execute("begin immediate")
        p = get(con, "projects", project)
        check(p["mode"] != "tabular", "Import a CSV in the tabular workspace.")
        by_name = {}
        for meta in records(con, "media", project):
            by_name.setdefault(meta["name"], []).append(meta)
        imported = []
        seen = set()
        for upload, relative in zip(files, paths, strict=True):
            name = Path(relative.replace("\\", "/")).name
            suffix = Path(name).suffix.lower()
            if suffix in (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"):
                with tempfile.NamedTemporaryFile(
                    dir=MEDIA, suffix=suffix, delete=False
                ) as tmp:
                    shutil.copyfileobj(upload.file, tmp)
                temp = Path(tmp.name)
                try:
                    probe = json.loads(
                        ff(
                            [
                                "ffprobe",
                                "-v",
                                "error",
                                "-select_streams",
                                "v:0",
                                "-show_entries",
                                "stream=width,height,nb_frames:format=duration",
                                "-of",
                                "json",
                                str(temp),
                            ]
                        )
                    )
                    check(probe["streams"], f"No video track in {name}")
                    duration = float(probe["format"].get("duration", 0))
                    check(
                        math.isfinite(duration) and duration > 0,
                        "Could not determine video duration.",
                    )
                    with temp.open("rb") as src:
                        digest = hashlib.file_digest(src, "sha256").hexdigest()
                    target = MEDIA / (digest + suffix)
                    if not target.is_file():
                        temp.replace(target)
                    m = add(
                        con,
                        project,
                        dict(
                            kind="video",
                            name=name,
                            file=target.name,
                            group="video-" + digest,
                            duration=duration,
                            **probe["streams"][0],
                        ),
                    )
                finally:
                    temp.unlink(missing_ok=True)
            else:
                extra = {}
                if folder_labels:
                    check(
                        p["mode"] == "classification",
                        "Class folder import requires a classification project.",
                    )
                    label = Path(relative.replace("\\", "/")).parent.name
                    check(
                        label in p["classes"],
                        f"Add the class '{label}' to the project first.",
                    )
                    extra = {"label": p["classes"].index(label), "done": True}
                m = image_from(con, project, upload.file, name, **extra)
            imported.append(m)
            by_name.setdefault(name, []).append(m)
            seen.add(m["id"])
        if coco is not None:
            check(
                p["mode"] == "detection",
                "COCO import requires an object detection project.",
            )
            apply_coco(con, p, by_name, coco, seen)
    return [item["id"] for item in imported]


def apply_coco(con, p, by_name, coco, new_ids):
    try:
        cats = {x["id"]: x["name"] for x in coco["categories"]}
        lookup = {}
        for image in coco["images"]:
            name = Path(image["file_name"].replace("\\", "/")).name
            matches = [m for m in by_name.get(name, []) if m["kind"] == "image"]
            new = [m for m in matches if m["id"] in new_ids]
            matches = new or matches
            check(len(matches) == 1, f"Expected exactly one image matching {name}.")
            m = matches[0]
            check(
                (image["width"], image["height"]) == (m["width"], m["height"]),
                f"Image dimensions for {name} differ from its COCO annotation.",
            )
            m.update(boxes=[], done=True)
            lookup[image["id"]] = m
        for anno in coco["annotations"]:
            check(
                not anno.get("iscrowd"),
                "COCO crowd annotations (iscrowd) are unsupported.",
            )
            x, y, w, h = anno["bbox"]
            label = cats[anno["category_id"]]
            check(
                label in p["classes"], f"Add the class '{label}' to the project first."
            )
            m = lookup[anno["image_id"]]
            rect = dict(label=p["classes"].index(label), xyxy=[x, y, x + w, y + h])
            validate_box(m, p, rect)
            m["boxes"].append(rect)
        for m in lookup.values():
            save(con, "media", m)
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("Invalid fields in COCO JSON.") from exc


def validate_box(m, p, rect):
    x, y, x2, y2 = rect["xyxy"]
    check(
        0 <= x < x2 <= m["width"] and 0 <= y < y2 <= m["height"],
        "The box is empty or extends outside the image.",
    )
    check(
        type(rect["label"]) is int and 0 <= rect["label"] < len(p["classes"]),
        "Unknown bounding box class.",
    )


def extract(project, key, start, end, step):
    with db() as con:
        m = get(con, "media", key)
    check(
        m["kind"] == "video" and 0 <= start < m["duration"],
        "The frame position is outside the video.",
    )
    end = start if end is None else min(end, m["duration"] - 0.0001)
    check(end >= start and step > 0, "Check the start, end and extraction interval.")
    count = math.floor((end - start) / step + 1e-7) + 1
    check(count <= 500, "Select up to 500 frames at a time.")
    with db() as con:
        for i in range(count):
            t = start + step * i
            raw = ff(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-ss",
                    str(t),
                    "-i",
                    str(MEDIA / m["file"]),
                    "-frames:v",
                    "1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "pipe:1",
                ]
            )
            image_from(
                con,
                project,
                io.BytesIO(raw),
                f"{m['name']} · {t:.3f} s",
                source=key,
                time=t,
                group=m["group"],
            )
    return count

"""Exercise the video worker with lossless VFR clips and known model checkpoints."""

import io
import math
import subprocess
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from acceptance import api, UploadFile
from fabric import events, video_jobs
from fabric.learning import model_for
from fabric.metrics import iou, summarize
from fabric.store import ROOT, RUNS, db, dump, now, uid, write_file
from fabric.video import decode_frames


def checkpoint(mode):
    classifier = mode == "classification"
    classes = ["Horizontal", "Vertical"] if classifier else ["Marker"]
    architecture = "custom_cnn" if classifier else "custom_detector"
    project = api.create(api.Project(name="Video " + mode, mode=mode, classes=classes))
    if classifier:
        definition = dict(
            version=1,
            blocks=[
                dict(type="Conv2D", filters=2, kernel=3, stride=1),
                dict(type="ReLU"),
                dict(type="MaxPool", size=4),
                dict(type="Flatten"),
                dict(type="Dense", units="classes"),
            ],
        )
    else:
        definition = dict(
            version=1,
            blocks=[
                dict(type="Conv2D", filters=1, kernel=1, stride=8),
                dict(type="ReLU"),
            ],
            anchor_sizes=[32],
            roi_size=1,
            head_features=1,
        )
    net = model_for(architecture, len(classes), definition=definition)
    # Deterministic reference weights: oriented edges for stripes, bright red regions for markers.
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        if classifier:
            conv, _, _, _, head = net.classifier
            conv.weight[:, 0, 1, 1] = 1
            conv.weight[0, 0, 0, 1] = conv.weight[1, 0, 1, 0] = -1
            half = head.in_features // 2
            head.weight[0, :half] = head.weight[1, half:] = 1 / half
        else:
            net.backbone[0].weight[0, 0, 0, 0] = 1
            rpn = net.rpn.head
            rpn.conv[0][0].weight[0, 0, 1, 1] = 1
            rpn.cls_logits.bias.fill_(-10)
            rpn.cls_logits.weight[1, 0, 0, 0] = 15
            net.roi_heads.box_head.fc6.weight.fill_(1)
            net.roi_heads.box_head.fc7.weight.fill_(1)
            pred = net.roi_heads.box_predictor.cls_score
            pred.weight[1, 0] = 10
            pred.bias[1] = -5
            net.roi_heads.box_predictor.bbox_pred.bias[6:8] = 5 * math.log(2)
    run = dict(
        id=uid(),
        project=project["id"],
        status="ready",
        stage="train",
        architecture=architecture,
        version="fixture",
        classes=classes,
        created=now(),
        history=[dict(epoch=1, score=1, loss=0)],
        config=dict(device="cpu", epochs=1, seed=42),
        best=1,
        threshold=0.9999,
        locked=False,
    )
    folder = RUNS / run["id"]
    folder.mkdir()
    torch.save(net.state_dict(), folder / "best.pt")
    write_file(
        folder / "snapshot.json",
        dict(project=project, definition=definition, media=[], parts={}),
    )
    rows = [
        dict(
            id="control",
            name="Control",
            width=160,
            height=80,
            truth=0 if classifier else [],
            pred=0 if classifier else [],
        )
    ]
    result = summarize(rows, classes, mode, run["threshold"])
    result.update(
        mode=mode, part="val", device="CPU", size=224 if classifier else 640, goals=[]
    )
    result["summary"]["latency"] = 1
    write_file(folder / "val.json", result)
    with db() as con:
        con.execute(
            "insert into runs values(?,?,?)", (run["id"], project["id"], dump(run))
        )
    return project["id"], run["id"]


TIMES = [0, 0.08, 0.24, 0.28, 0.48, 0.60]


def fixture(mode):
    folder = ROOT / mode
    folder.mkdir()
    images = []
    lines = ["ffconcat version 1.0"]
    for i, t in enumerate(TIMES):
        image = Image.new("RGB", (160, 80), (0, 0, 0) if i < 4 else (0, 255, 255))
        draw = ImageDraw.Draw(image)
        if mode == "classification":
            for n in range(0, 160, 12):
                draw.rectangle(
                    (0, n, 159, n + 5) if i < 3 else (n, 0, n + 5, 79), fill="white"
                )
        elif i != 2:
            for x in (40 + 2 * i, 108 - 2 * i):
                draw.rectangle((x - 8, 32, x + 8, 48), fill=(0, 128, 0))
                draw.rectangle((x - 4, 36, x + 4, 44), fill="red")
        # The frame number remains visible without activating the marker detector.
        draw.text((3, 2), str(i), fill=(0, 128, 0))
        for bit in range(3):
            draw.rectangle(
                (bit * 6, 72, bit * 6 + 5, 79),
                fill=(0, 220 if i & (1 << bit) else 0, 0),
            )
        image.save(folder / f"{i}.png")
        images.append(image)
        lines.append(f"file '{i}.png'")
        if i + 1 < len(TIMES):
            lines.append(f"duration {TIMES[i + 1] - t:.3f}")
    (folder / "frames.txt").write_text("\n".join(lines), encoding="ascii")
    path = folder / "variable.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(folder / "frames.txt"),
            "-fps_mode",
            "vfr",
            "-c:v",
            "ffv1",
            "-pix_fmt",
            "bgr0",
            "-output_ts_offset",
            "2",
            str(path),
        ],
        check=True,
    )
    return path, images


def check_reordered_clip(path):
    encoded = path.with_name("b-frames.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-bf",
            "2",
            "-x264-params",
            "b-adapt=0:scenecut=0",
            "-pix_fmt",
            "yuv420p",
            str(encoded),
        ],
        check=True,
    )
    types = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pict_type",
            "-of",
            "csv=p=0",
            str(encoded),
        ]
    )
    assert b"B" in types
    frames = list(decode_frames(encoded))
    assert [frame["time"] for frame, _ in frames] == TIMES
    for number, (_, image) in enumerate(frames):
        marker = sum(
            1 << bit for bit in range(3) if image.getpixel((3 + 6 * bit, 76))[1] > 110
        )
        assert marker == number


def upload(project, path):
    with path.open("rb") as f:
        return api.ingest(
            project, [UploadFile(f, filename=path.name)], "[]", None, False
        )["ids"][0]


def wait(run, key, partial=False):
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        job = next(j for j in api.video_history(run) if j["id"] == key)
        assert job["status"] != "failed", job
        if job["status"] not in video_jobs.ACTIVE or (partial and job["frames"] >= 2):
            return job
        time.sleep(0.025)
    raise AssertionError("Video worker timed out")


def exercise(mode):
    project, run = checkpoint(mode)
    path, images = fixture(mode)
    if mode == "classification":
        check_reordered_clip(path)
    decoded = list(decode_frames(path))
    assert [f["time"] for f, _ in decoded] == TIMES
    np.testing.assert_allclose(
        [f["source_time"] for f, _ in decoded],
        [2 + t for t in TIMES],
        rtol=0,
        atol=1e-9,
    )
    assert all(
        im.tobytes() == original.tobytes()
        for (_, im), original in zip(decoded, images, strict=True)
    )
    source = upload(project, path)
    split = api.detail(project)["split"]
    job = api.start_video_analysis(api.VideoAnalysis(run=run, source=source))
    key = job["id"]
    done = wait(run, key)
    assert done["status"] == "completed" and done["frames"] == len(images)
    rows = video_jobs.frame_page(key, 0, 24)
    assert [r["time"] for r in rows] == TIMES and done["last_time"] == TIMES[-1]
    for i, (row, image) in enumerate(zip(rows, images, strict=True)):
        f = io.BytesIO()
        image.save(f, "PNG")
        f.seek(0)
        still = api.try_image(run, UploadFile(f, filename="frame.png"))
        if mode == "classification":
            assert row["pred"] == still["pred"] == int(i >= 3)
            assert abs(row["score"] - still["score"]) < 1e-6
        else:
            assert [
                {k: v for k, v in b.items() if k != "track"} for b in row["pred"]
            ] == still["pred"]
            assert (row["width"], row["height"]) == (160, 80) and row["shot"] == (
                1 if i < 4 else 2
            )
            if i == 2:
                assert not row["pred"]
                continue
            for x in (40 + 2 * i, 108 - 2 * i):
                overlap = max(
                    iou([x - 8, 32, x + 8, 48], b["xyxy"]) for b in row["pred"]
                )
                assert overlap >= 0.5, (i, x, row["pred"])
    if mode == "detection":
        scenario = events.save_rule(
            project,
            events.Draft(
                rule=dict(
                    name="Marker crosses the line",
                    roles=[dict(id="marker", name="Marker", label="Marker")],
                    signals=[
                        dict(
                            id="cross",
                            name="Crosses",
                            kind="action",
                            role="marker",
                            source="line",
                            line=[41 / 160, 1, 41 / 160, 0],
                        )
                    ],
                    steps=[dict(action="cross")],
                )
            ),
        )
        matched = events.run_trial(
            scenario["id"],
            events.Trial(source=source, analysis=key, revision=1, mode="connected"),
        )
        assert [(e["track"], e["end"]) for e in matched["events"]] == [("1", TIMES[1])]
        for number, original in enumerate(images):
            with Image.open(
                io.BytesIO(events.frame_image(source, number).body)
            ) as evidence:
                assert evidence.convert("RGB").tobytes() == original.tobytes()

        def tracks(row):
            return [b["track"] for b in sorted(row["pred"], key=lambda b: b["xyxy"][0])]

        assert len(tracks(rows[0])) == 2 and tracks(rows[0]) == tracks(
            rows[1]
        ) == tracks(rows[3])
        assert set(tracks(rows[3])).isdisjoint(tracks(rows[4]))
        assert video_jobs.frame_page(key, 0, 1, 0.26)[0]["pred"] == []
        assert video_jobs.frame_page(key, 0, 1, 0.59)[0] == rows[4]
        long_path = path.with_name("long.mkv")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-stream_loop",
                "99",
                "-i",
                str(path),
                "-t",
                "22",
                "-c",
                "copy",
                str(long_path),
            ],
            check=True,
        )
        long_source = upload(project, long_path)
        other = api.start_video_analysis(
            api.VideoAnalysis(run=run, source=long_source)
        )["id"]
        assert wait(run, other, partial=True)["status"] == "running"
        stopping = api.cancel_video(other)
        cancelled = wait(run, other)
        assert (
            cancelled["status"] == "cancelled"
            and cancelled["frames"] == stopping["frames"] > 0
        )
        assert (
            video_jobs.frame_page(other, cancelled["frames"] - 1, 2)[0]["time"]
            == cancelled["last_time"]
        )
        assert not video_jobs.frame_page(other, cancelled["frames"], 1)
        assert video_jobs.frame_page(key, 0, 24) == rows
    assert api.detail(project)["split"] == split
    print(mode, run, key, "passed", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    print(ROOT, flush=True)
    for mode in ("classification", "detection"):
        exercise(mode)

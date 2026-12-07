"""Exercise scenario editing, local crop training, OCR, review and recording-level scoring."""

import io
import json
import subprocess
import zipfile
from PIL import Image, ImageDraw, ImageFont
from starlette.requests import Request
import torch

from acceptance import api, media, UploadFile, wait_for_worker
from fabric import events
from fabric.event_rules import Rule, compare, match
from fabric.event_sources import crossed
from fabric.store import ROOT, RUNS, db, dump, now, uid, write_file

CLASSES = ["Bus", "Car", "Plate"]
STATES = ["Retracted", "Extended", "Obscured"]


def create(name, mode, classes):
    return api.create(api.Project(name=name, mode=mode, classes=classes))["id"]


def mark(signal, track, start, end=None, value="active"):
    return dict(
        signal=signal,
        track=track,
        start=start,
        end=start if end is None else end,
        value=value,
    )


def parcel():
    roles = [dict(id=x, name=x, label="Car") for x in ("parcel", "light")]
    signals = [
        dict(id=k, name=k, role=role, kind=kind, source=src)
        for k, role, kind, src in [
            ("enter", "parcel", "action", "line"),
            ("exit", "parcel", "action", "line"),
            ("green", "light", "state", "manual"),
        ]
    ]
    signals[0].update(line=[0.3, 1, 0.3, 0])
    signals[1].update(line=[0.5, 1, 0.5, 0])
    return Rule(
        name="Parcel enters and exits",
        roles=roles,
        signals=signals,
        steps=[
            dict(action="enter"),
            dict(action="exit", delay=10, conditions=[dict(signal="green", seconds=2)]),
        ],
    )


def ordered():
    rule = parcel()
    obs = [
        mark("enter", "A", 0.2),
        mark("exit", "A", 10.2),
        mark("green", "L", 8.2, 11),
    ]
    ev, near = match(rule, obs)
    assert (
        len(ev) == 1 and not near and ev[0]["actors"] == {"parcel": "A", "light": "L"}
    )
    for change in [
        dict(start=10.201, end=10.201),
        dict(start=10.199, end=10.199),
        dict(track="B"),
    ]:
        a, n = match(rule, [obs[0], {**obs[1], **change}, obs[2]])
        assert not a and n and n[0]["trace"][0]["time"] == 0.2
    assert not match(rule, [*obs[:2], {**obs[2], "end": 10.2}])[0]
    assert match(rule, [*obs[:2], {**obs[2], "value": "unknown"}])[0][0]["uncertain"]
    assert not match(
        rule.model_copy(update={"steps": list(reversed(rule.steps))}), obs
    )[0]
    assert not crossed([0.5, 0.2, 0.5, 0], 1, (0.2, 0.6), (0.8, 0.6))
    assert not crossed([0.5, 1, 0.5, 0], 1, (0.8, 0.6), (0.2, 0.6))
    # Greedy nearest would consume the wrong reference for the second prediction.
    references = [
        dict(id=str(i), end=t, track="A", plate="") for i, t in enumerate((0, 2))
    ]
    predictions = [dict(id=str(i), end=t, track="A") for i, t in enumerate((1.1, 2.4))]
    assert len(compare(predictions, references, 1.2)["matches"]) == 2


def frame_rows(index, variant):
    # A bus moves, dwells and leaves. Car 2 passes, 3 stops short, 4 drives the other way.
    bus_x = 40 if index == 0 else (110 if index == 8 else 80)
    car_x = (30 + index * 63) if variant != 1 else (22 + index * 43)
    if variant == 4:
        car_x = 15 + index * 39
    stopped = min(80 + index * 28, 225)
    rects = [
        (0, 1, [bus_x, 10, bus_x + 170, 100]),
        (1, 2, [car_x, 125, car_x + 164, 179]),
        (1, 3, [stopped, 200, stopped + 164, 254]),
        (1, 4, [490 - index * 52, 270, 650 - index * 52, 319]),
    ]
    for vehicle, track, y in [(car_x, 5, 130), (stopped, 6, 205)]:
        rects.append((2, track, [vehicle + 9, y, vehicle + 150, y + 41]))
    return [
        dict(label=label, track=track, xyxy=rect, score=0.99)
        for label, track, rect in rects
    ]


def fixture(project, index, variant=0):
    folder = ROOT / ("clip-" + str(index))
    folder.mkdir()
    rows = []
    font = ImageFont.truetype("C:/Windows/Fonts/consolab.ttf", 33)
    for n in range(9):
        state = 0 if n in [0, 1, 7, 8] else (2 if n in [5, 6] else 1)
        rgb = [
            (20 + index, 20, 230 - index),
            (230 - index, 20 + index, 22),
            (22, 225 - index, 20 + index),
        ][state]
        im = Image.new("RGB", (720, 320), (15, 15 + index, 17))
        d = ImageDraw.Draw(im)
        boxes = frame_rows(n, variant)
        rows.append(dict(time=n * 0.5, width=720, height=320, pred=boxes))
        for b in boxes:
            d.rectangle(
                b["xyxy"],
                fill=rgb
                if b["label"] == 0
                else ("white" if b["label"] == 2 else "steelblue"),
            )
            if b["label"] == 2:
                text = (
                    "ZX9876" if b["track"] == 6 else ("AB1234" if variant != 1 else "")
                )
                if variant == 3 and n == 4 and b["track"] == 5:
                    text = "AC7890"
                d.text((b["xyxy"][0] + 5, b["xyxy"][1]), text, font=font, fill="black")
        im.save(folder / f"{n}.png")
    path = folder / "source.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-framerate",
            "2",
            "-i",
            str(folder / "%d.png"),
            "-c:v",
            "ffv1",
            str(path),
        ],
        check=True,
    )
    with path.open("rb") as f:
        source = media.import_media_ids(
            project,
            [UploadFile(f, filename=folder.name + ".mkv")],
            [folder.name + ".mkv"],
            None,
            False,
        )[0]
    return source, rows


def tracked(project, source, rows, run):
    job = dict(
        id=uid(),
        run=run,
        source=source,
        name=source,
        mode="detection",
        status="completed",
        classes=CLASSES,
        created=now(),
    )
    with db() as con:
        con.execute(
            "insert into video_analyses values(?,?,?,?)",
            (job["id"], run, source, dump(job)),
        )
        con.executemany(
            "insert into video_frames values(?,?,?,?,?,?)",
            [
                (job["id"], n, row["time"], dump(row), 0, 0)
                for n, row in enumerate(rows)
            ],
        )
    return job["id"]


def bus(model):
    return Rule(
        name="Stop-arm crossing",
        roles=[
            dict(id="bus", name="Bus", label="Bus"),
            dict(id="car", name="Passing vehicle", label="Car"),
        ],
        signals=[
            dict(
                id="stop",
                role="bus",
                name="Stopped",
                kind="state",
                source="motion",
                minimum=1,
                tolerance=4,
            ),
            dict(
                id="arm",
                role="bus",
                name="Arm extended",
                kind="state",
                source="classifier",
                model=model,
                positive="Extended",
                obscured="Obscured",
                confidence=0.45,
            ),
            dict(
                id="pass",
                role="car",
                name="Passes",
                kind="action",
                source="line",
                line=[0.5, 1, 0.5, 0],
            ),
        ],
        steps=[
            dict(action="pass", conditions=[dict(signal="stop"), dict(signal="arm")])
        ],
        plate_role="car",
        plate_label="Plate",
    )


def trial(draft, source, analysis, mode):
    return events.run_trial(
        draft["id"],
        events.Trial(
            source=source, analysis=analysis, mode=mode, revision=draft["revision"]
        ),
    )


def exercise():
    ordered()
    torch.set_num_threads(2)
    project = create("Roadside events", "detection", CLASSES)
    crop_project = create("Arm states", "classification", STATES)
    for i in range(3):
        source, rows = fixture(project, i)
        for label, n in enumerate([0, 3, 5]):
            rect = rows[n]["pred"][0]["xyxy"]
            crop = events.save_crop(
                project,
                source,
                events.CropLabel(
                    project=crop_project,
                    label=STATES[label],
                    frame=n,
                    track="1",
                    box=[v / (320 if j % 2 else 720) for j, v in enumerate(rect)],
                ),
            )
            assert crop["done"] and crop["label"] == label
    config = api.Training(
        architecture="custom_cnn", epochs=16, device="cpu", random_init=True
    )
    model = api.train(crop_project, config)["id"]
    trained = wait_for_worker(crop_project, model)
    assert (
        trained["best"] is not None and max(h["score"] for h in trained["history"]) == 1
    ), trained
    # The deterministic detector output isolates rule/track association from detector accuracy.
    detector = uid()
    (RUNS / detector).mkdir()
    write_file(
        RUNS / detector / "snapshot.json",
        dict(project={"classes": CLASSES, "mode": "detection"}, media=[], parts={}),
    )
    with db() as con:
        con.execute(
            "insert into runs values(?,?,?)",
            (
                detector,
                project,
                dump(
                    dict(
                        id=detector,
                        project=project,
                        status="ready",
                        classes=CLASSES,
                        history=[],
                        config={},
                        best=1,
                        mode="detection",
                        created=now(),
                    )
                ),
            ),
        )
    rule = bus(model)
    draft = events.save_rule(project, events.Draft(rule=rule))
    key = draft["id"]
    parcel_rule = parcel()
    parcel_rule.steps[1].conditions = []
    parcel_draft = events.save_rule(project, events.Draft(rule=parcel_rule))
    for variant in range(5):
        source, rows = fixture(project, variant + 3, variant)
        analysis = tracked(project, source, rows, detector)
        t = 3 if variant == 1 else 2
        rec = "field-" + str(variant)
        events.assign_recording(
            project, source, events.Recording(recording=rec, split="test")
        )
        assert events.clip_data(key, source, analysis)["split"] == "test"
        data = dict(
            marks=[
                mark("stop", "1", 1.5, 4),
                mark("arm", "1", 1, 2.5),
                mark("pass", "2", 2),
            ],
            references=[],
            reference_complete=True,
            boxes=[dict(frame=4, track="1", label="Bus", rect=[0.1, 0, 0.3, 0.3])],
        )
        if variant not in (2, 4):
            data["references"].append(
                dict(
                    id="expected",
                    track="2",
                    start=t,
                    end=t,
                    plate="AB1234" if variant == 0 else "",
                )
            )
        if variant == 0:
            data["references"].append(
                dict(id="missing", track="3", start=2, end=2, plate="")
            )
        events.store_notes(
            key, source, events.NotesUpdate(version=0, notes=data), analysis
        )
        manual = trial(draft, source, analysis, "manual")
        assert len(manual["events"]) == 1
        data["marks"][-1] = mark("pass", "2", 2.5)
        events.store_notes(
            key, source, events.NotesUpdate(version=1, notes=data), analysis
        )
        assert not trial(draft, source, analysis, "manual")["events"]
        result = trial(draft, source, analysis, "connected")
        if variant == 4:
            assert not result["events"]
            assert any(
                "was inactive" in n["reason"] and n["time"] == 3.5
                for n in result["near"]
            )
            continue
        assert len(result["events"]) == 1, result["marks"]
        e = result["events"][0]
        assert (
            e["track"] == "2" and e["end"] == t and e["uncertain"] == (variant == 1)
        ), (e, result["marks"])
        stopped = [
            m
            for m in result["marks"]
            if m["signal"] == "stop" and m["value"] == "active"
        ]
        assert [(m["start"], m["end"]) for m in stopped] == [(1.5, 4)]
        assert (
            all(c["track"] == "2" for c in e["plate"]["crops"])
            and len(e["plate"]["crops"]) == 3
        )
        assert e["plate"]["text"] == ("AB1234" if variant in [0, 2] else None), e[
            "plate"
        ]
        events.review(
            result["id"], e["id"], events.Review(status="confirmed", plate="AC1234")
        )
        restored = events.result(result["id"])["events"][0]
        assert (
            restored["review"]["plate"] == "AC1234" and restored["plate"] == e["plate"]
        )
        request = Request(
            dict(
                type="http",
                scheme="http",
                server=("localhost", 8790),
                path="/",
                headers=[],
            )
        )
        for _ in range(2):
            response = events.export_record(result["id"], e["id"], request)
            with zipfile.ZipFile(io.BytesIO(response.body)) as archive:
                record = json.loads(archive.read("event.json"))
                assert record["event"]["id"] == e["id"] and record["models"] == [model]
                assert record["model_versions"][model]["best"] == trained["best"]
                for f in record["evidence"]:
                    n = f["frame"]
                    with (
                        Image.open(
                            ROOT / f"clip-{variant + 3}" / f"{n}.png"
                        ) as original,
                        Image.open(io.BytesIO(archive.read(f["file"]))) as exported,
                    ):
                        assert exported.convert("RGB").tobytes() == original.tobytes()
                    assert (
                        f["url"].endswith("~" + str(n))
                        and archive.read(f["file"])
                        == events.frame_image(source, n).body
                    )
        if variant == 0:
            first = result
            first_source = source
            first_job = analysis
        if variant in (0, 1):
            assert any(
                o["track"] == "2"
                for o in trial(parcel_draft, source, analysis, "connected")["events"]
            )
    report = events.held_out(key, 0.1)
    assert (
        report["tp"],
        report["fn"],
        report["fp"],
        report["exact"],
        report["readable"],
        report["timing"],
    ) == (3, 1, 1, 1, 1, 0), report
    # Re-grouping a crop-training recording with a field clip must exclude that clip.
    snapshot = json.loads((RUNS / model / "snapshot.json").read_text(encoding="utf8"))
    used = next(
        m["event_source"]
        for m in snapshot["media"]
        if m["id"] in snapshot["parts"]["train"]
    )
    events.assign_recording(
        project, used, events.Recording(recording="field-0", split="test")
    )
    assert (
        events.clip_data(key, used)["split"]
        == events.clip_data(key, first_source)["split"]
        == "test"
    )
    reduced = events.held_out(key, 0.1)
    assert reduced["tp"] == 2 and len(reduced["overlap"]) == 1
    try:
        events.save_crop(
            project,
            used,
            events.CropLabel(
                project=crop_project,
                label=STATES[0],
                frame=0,
                track="1",
                box=[0.1, 0, 0.3, 0.3],
            ),
        )
    except ValueError as exc:
        assert "development recording" in str(exc)
    else:
        raise AssertionError("Held-out crop was exported for training")
    # Manual notes seed detector timelines. Concurrent edits cannot overwrite an existing version.
    notes = events.NotesUpdate(version=0, notes={"marks": [mark("pass", "2", 1)]})
    events.store_notes(key, first_source, notes)
    try:
        events.store_notes(key, first_source, notes)
    except ValueError as exc:
        assert "changed" in str(exc)
    else:
        raise AssertionError("Stale notes overwrote a timeline")
    assert len(events.clip_data(key, first_source)["notes"]["marks"]) == 1
    assert len(events.clip_data(key, first_source, first_job)["notes"]["marks"]) == 3
    rule.signals[0].source = ""
    latest = events.save_rule(project, events.Draft(rule=rule, id=key, revision=1))
    assert latest["revision"] == 2
    try:
        trial(latest, first_source, first_job, "connected")
    except ValueError as exc:
        assert "Stopped" in str(exc)
    else:
        raise AssertionError("Missing source was accepted")
    assert events.result(first["id"])["rule"]["signals"][0]["source"] == "motion"
    assert not events.held_out(key, 0.1)["clips"]
    print("Event scenarios passed. Test storage:", ROOT, flush=True)


if __name__ == "__main__":
    exercise()

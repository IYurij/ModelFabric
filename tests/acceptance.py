"""Exercise both complete local pipelines on synthetic fixtures, including real ONNX inference."""
# ruff: noqa: E402 -- Set the isolated data root before importing the application.

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.chdir(REPO)
VERIFY = REPO / ".verify"
VERIFY.mkdir(exist_ok=True)
os.environ["MODELFABRIC_DATA"] = tempfile.mkdtemp(prefix="acceptance-", dir=VERIFY)
os.environ["TORCH_HOME"] = str(REPO / "workspace" / "cache")
from starlette.datastructures import UploadFile
from fabric import api, media
from fabric.sample import bearing
from fabric.store import RUNS, db, get, read_file, save


def image_upload(index):
    stream = io.BytesIO()
    bearing(index, index % 2, 128).resize((160, 96)).save(stream, "PNG")
    stream.seek(0)
    return UploadFile(stream, filename=f"{index}.png")


def wait_for_worker(project, run_id):
    deadline = time.monotonic() + 1200
    while time.monotonic() < deadline:
        status = next(run for run in api.detail(project)["runs"] if run["id"] == run_id)
        if status["status"] == "failed":
            log = RUNS / run_id / "worker.log"
            raise AssertionError(
                log.read_text(encoding="utf8", errors="replace")[-4000:]
            )
        if status["status"] not in api.ACTIVE:
            return status
        time.sleep(1)
    raise TimeoutError(f"Worker {run_id} did not finish")


def import_detection(project, uploads):
    coco = {
        "categories": [{"id": 7, "name": "ring"}],
        "images": [
            {"id": i, "file_name": f"{i}.png", "width": 160, "height": 96}
            for i in range(12)
        ],
        "annotations": [
            {"id": i, "image_id": i, "category_id": 7, "bbox": [16, 8, 128, 80]}
            for i in range(12)
            if i % 3
        ],
    }
    media.import_files(project, uploads, [u.filename for u in uploads], coco, False)
    item = api.detail(project)["media"][1]
    api.annotate(
        item["id"],
        api.Annotation(boxes=[api.Box(label=0, xyxy=(17, 9, 141, 85))], done=True),
    )
    video = Path(os.environ["MODELFABRIC_DATA"]) / "fixture.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x96:rate=4",
            "-t",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    with video.open("rb") as stream:
        media.import_files(
            project,
            [UploadFile(stream, filename="video.mp4")],
            ["video.mp4"],
            None,
            False,
        )
    source = api.detail(project)["media"][-1]
    api.frames(source["id"], api.Clip(start=0, end=1, step=0.5))
    frames = api.detail(project)["media"][-3:]
    for frame in frames:
        api.annotate(frame["id"], api.Annotation(boxes=[], done=True))
    groups = api.detail(project)["split"]["parts"].values()
    assert any(all(frame["id"] in group for frame in frames) for group in groups)
    # Training geometry and result overlays share the original pixel coordinate system.
    from fabric.learning import load_image, restore, targets
    import torch

    item = next(m for m in api.detail(project)["media"] if m["id"] == item["id"])
    _, transform = load_image(item, "detection")
    prepared = targets(item, transform, torch.device("cpu"))["boxes"][0].tolist()
    assert restore(prepared, item, transform) == item["boxes"][0]["xyxy"]
    return item


def exercise(mode):
    project = api.create(
        api.Project(
            name=f"QA {mode}",
            mode=mode,
            classes=["A", "B"] if mode == "classification" else ["ring"],
            goals=[api.Goal(metric="recall", target=0.8)],
        )
    )["id"]
    uploads = [image_upload(i) for i in range(12)]
    if mode == "classification":
        paths = [("A", "B")[i % 2] + "/" + u.filename for i, u in enumerate(uploads)]
        media.import_files(project, uploads, paths, None, True)
        media.import_files(project, [image_upload(99)], ["extra.png"], None, False)
        item = api.detail(project)["media"][-1]
        api.annotate(item["id"], api.Annotation(label=1, done=True))
    else:
        item = import_detection(project, uploads)
    run = api.train(project, api.Training(epochs=1))
    architecture = "resnet18" if mode == "classification" else "fasterrcnn_resnet50_fpn"
    assert run["architecture"] == architecture
    run_id = run["id"]
    folder = RUNS / run_id
    snapshot = (folder / "snapshot.json").read_bytes()
    update = (
        api.Annotation(label=0, done=True)
        if mode == "classification"
        else api.Annotation(boxes=[], done=True)
    )
    api.annotate(item["id"], update)
    assert snapshot == (folder / "snapshot.json").read_bytes()
    assert wait_for_worker(project, run_id)["status"] == "ready"
    validation = api.results(run_id, "val")
    assert validation["architecture"] == architecture
    assert validation["rows"] and validation["goals"]
    # Preview the same wide image used in a validation row, before any test/export.
    original = max(
        validation["rows"],
        key=lambda row: len(row["pred"]) if mode == "detection" else 0,
    )
    source = next(
        m
        for m in read_file(folder / "snapshot.json")["media"]
        if m["id"] == original["id"]
    )
    saved_split = api.detail(project)["split"]
    saved_val = (folder / "val.json").read_bytes()
    with (media.MEDIA / source["file"]).open("rb") as image:
        prediction = api.try_image(run_id, UploadFile(image, filename="unseen.png"))
    assert (prediction["width"], prediction["height"]) == (
        source["width"],
        source["height"],
    )
    if mode == "classification":
        assert (
            prediction["pred"] == original["pred"]
            and abs(prediction["score"] - original["score"]) < 0.001
        )
    else:
        from fabric.metrics import iou

        assert len(prediction["pred"]) == len(original["pred"])
        for box in original["pred"]:
            assert any(
                b["label"] == box["label"] and iou(b["xyxy"], box["xyxy"]) > 0.98
                for b in prediction["pred"]
            )
    assert (
        api.detail(project)["split"] == saved_split
        and saved_val == (folder / "val.json").read_bytes()
    )
    threshold = api.Threshold(threshold=0.4 if mode == "detection" else 0.5)
    if mode == "detection":
        api.action(run_id, "validate", threshold)
        assert wait_for_worker(project, run_id)["status"] == "ready"
        assert (
            api.results(run_id, "val")["comparison"]["threshold"]
            == validation["threshold"]
        )
    api.action(run_id, "export", threshold)
    assert wait_for_worker(project, run_id)["status"] == "exported"
    with zipfile.ZipFile(folder / "model.zip") as archive:
        assert {
            "model.onnx",
            "classes.json",
            "model.json",
            "best.pt",
            "report.html",
            "test.json",
        } <= set(archive.namelist())
        manifest = json.loads(archive.read("model.json"))
        assert manifest["architecture"] == architecture
        verification = manifest["verification"]
        assert b"<html lang='en'>" in archive.read("report.html")
        assert api.results(run_id, "test")["explanation"][
            "headline"
        ].encode() in archive.read("report.html").replace(b"&quot;", b'"')
        assert verification["frames"] >= 1
        if mode == "detection":
            assert verification["empty_case"]
        print(mode, run_id, verification, flush=True)
    if mode == "classification":
        assert sum(map(sum, validation["matrix"])) == len(validation["rows"])
    assert read_file(folder / "test.json")["goals"]
    # Reopen the same experiment with the metadata layout used by older releases.
    test_result = api.results(run_id, "test")
    assert test_result["architecture"] == architecture
    with (media.MEDIA / source["file"]).open("rb") as image:
        final_prediction = api.try_image(run_id, UploadFile(image, filename="unseen.png"))
    with db() as con:
        historical = get(con, "runs", run_id)
        assert historical.pop("architecture") == architecture
        save(con, "runs", historical)
    assert api.results(run_id, "test") == test_result
    with (media.MEDIA / source["file"]).open("rb") as image:
        historical_prediction = api.try_image(run_id, UploadFile(image, filename="unseen.png"))
    assert historical_prediction == final_prediction


def check_practice_project(mode):
    project = api.example(mode)
    detail = api.detail(project["id"])
    pending = [image for image in detail["media"] if not image["done"]]
    assert len(detail["media"]) == 30 and len(pending) == 2
    assert project["mode"] == mode
    if mode == "classification":
        assert project["classes"] == ["Pass", "Crack"]
        assert all(image["label"] is None for image in pending)
    else:
        assert project["classes"] == ["Crack"]
        assert any(image["boxes"] for image in detail["media"])
        assert any(image["done"] and not image["boxes"] for image in detail["media"])


def check_explanations():
    from fabric.metrics import explain, summarize

    rows = [dict(id="one", truth=0, pred=0), dict(id="two", truth=0, pred=1)]
    result = summarize(rows, ["Pass", "Crack"], "classification", 0.5)
    result["mode"] = "classification"
    summary = explain(result)
    assert summary["headline"] == "Correctly labeled 1 of 2 images."
    assert len(summary["links"]) == 1 and summary["links"][0]["count"] == 1
    assert len(summary["absent"]) == 1 and '"Crack"' in summary["absent"][0]
    target = dict(label=0, xyxy=[0, 0, 8, 8])
    sample = dict(id="wide", truth=[target], pred=[dict(**target, score=0.9)])
    result = summarize([sample], ["Crack"], "detection", 0.5)
    result["mode"] = "detection"
    assert [link["count"] for link in explain(result)["links"]] == [0, 0]


if __name__ == "__main__":
    check_explanations()
    for task in sys.argv[1:] or ["classification", "detection"]:
        check_practice_project(task)
        exercise(task)

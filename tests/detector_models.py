"""Train, compare, export and import the three detector architectures."""

import copy
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
import torch

from acceptance import RUNS, UploadFile, api, image_upload, media, wait_for_worker
from fabric.architectures import build_detector
from fabric.learning import DETECTOR_FACTORIES, model_for, prepare, restore_model
from fabric.metrics import iou
from fabric.store import DETECTORS, ROOT, read_file


def check_mobile_checkpoints(project):
    architecture = "fasterrcnn_mobilenet_v3_large_fpn"
    _, weights = DETECTOR_FACTORIES[architecture]
    weights.get_state_dict(check_hash=True, progress=False)
    reference = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.split("/")[-1]
    with reference.open("rb") as stream:
        imported = api.upload_weights(
            project, UploadFile(stream, filename=reference.name), architecture
        )
    assert imported["sha256"].startswith(weights.url.rsplit("-", 1)[1].split(".")[0])
    with Image.open(image_upload(1).file) as im:
        image = prepare(im, "detection")[0][None]
    # Both trainable batch normalization (scratch) and frozen COCO statistics
    # must reconstruct exactly from a checkpoint without downloading weights.
    with TemporaryDirectory(dir=ROOT) as tmp, torch.inference_mode():
        checkpoint = Path(tmp) / "mobile.pt"
        for source in (None, reference):
            model = model_for(architecture, 1, imported=source).eval()
            expected = model(image)[0]
            torch.save(model.state_dict(), checkpoint)
            actual = restore_model(architecture, 1, checkpoint)(image)[0]
            assert all(
                torch.equal(expected[k], actual[k])
                for k in ("boxes", "scores", "labels")
            )


def exercise():
    torch.set_num_threads(6)
    key = api.create(
        api.Project(name="Detector comparison", mode="detection", classes=["ring"])
    )["id"]
    restored = api.create(
        api.Project(name="Restored detectors", mode="detection", classes=["ring"])
    )["id"]
    print(f"Fixture {ROOT} project {key}", flush=True)
    check_mobile_checkpoints(key)
    for project in (key, restored):
        images = [image_upload(i) for i in range(10)]
        media.import_files(project, images, [im.filename for im in images], None, False)
        for im in api.detail(project)["media"]:
            api.annotate(
                im["id"],
                api.Annotation(
                    boxes=[api.Box(label=0, xyxy=(16, 8, 144, 88))],
                    done=True,
                    group=im["name"],
                ),
            )
    definition = copy.deepcopy(api.detail(key)["small_detector"])
    definition["head_features"] = 96
    definition["anchor_sizes"] = [32, 128]
    info = api.save_architecture(key, definition)
    assert info["parameters"] == sum(
        p.numel() for p in build_detector(definition, 1).parameters()
    )
    try:
        api.check_architecture(key, dict(definition, roi_size=8))
    except ValueError as exc:
        assert "ROI" in str(exc)
    else:
        raise AssertionError("Invalid head accepted")
    checkpoints = []
    for arch, threshold in zip((*DETECTORS, "custom_detector"), (0.05, 0.15, 0.1)):
        config = api.Training(architecture=arch, epochs=1)
        run = api.train(key, config)["id"]
        wait_for_worker(key, run)
        if arch == "custom_detector":
            api.save_architecture(key, dict(definition, head_features=64))
            assert api.results(run, "val")["architecture_revision"] == info["revision"]
        limit = api.Threshold(threshold=threshold)
        api.action(run, "validate", limit)
        wait_for_worker(key, run)
        val = api.results(run, "val")
        print(arch, val["device"], val["summary"], flush=True)
        api.action(run, "export", limit)
        exported = wait_for_worker(key, run)
        assert exported["status"] == "exported" and exported["parity"]["empty_case"]
        with (RUNS / run / "model.zip").open("rb") as f:
            bundle = api.upload_bundle(restored, UploadFile(f, filename=arch + ".zip"))
        original = api.try_image(run, image_upload(19))
        imported = api.preview_bundle(restored, bundle["id"], image_upload(19))
        assert original == imported and imported["threshold"] == threshold
        # A scratch detector can put its proposals entirely in the letterbox padding.
        # Also exercise the nonempty result on a square input with no padding.
        square = io.BytesIO()
        with Image.open(image_upload(19).file) as im:
            im.resize((160, 160)).save(square, "PNG")
        square.seek(0)
        expected = api.try_image(run, UploadFile(square, filename="square.png"))
        square.seek(0)
        actual = api.preview_bundle(
            restored, bundle["id"], UploadFile(square, filename="square.png")
        )
        assert expected == actual and (expected["pred"] or original["pred"])
        assert all(
            0 <= b["xyxy"][0] < b["xyxy"][2] <= 160
            and 0 <= b["xyxy"][1] < b["xyxy"][3] <= 96
            for b in imported["pred"]
        )
        checkpoints.append(run)
        if arch == "custom_detector":
            assert bundle["definition"] == definition
            child = api.train(
                restored,
                api.Training(
                    architecture=arch, bundle_id=bundle["id"], epochs=1, layers="output"
                ),
            )
            assert (
                child["threshold"] == threshold
                and wait_for_worker(restored, child["id"])["status"] == "ready"
            )
    files = [RUNS / run / "val.json" for run in checkpoints[:2]]
    before = [f.read_bytes() for f in files]
    sides = api.compare_detections(key, *checkpoints[:2])
    for side, path in zip(sides, files):
        original = read_file(path)
        assert (
            side["threshold"] == 0.15
            and side["summary"]["map"] == original["summary"]["map"]
        )
        for row, old in zip(side["rows"], original["rows"]):
            kept = [b for b in old["pred"] if b["score"] >= 0.15]
            (truth,) = row["truth"]
            found = any(
                b["label"] == truth["label"] and iou(b["xyxy"], truth["xyxy"]) >= 0.5
                for b in kept
            )
            assert row["pred"] == kept and row["fn"] == int(not found)
            assert row["fp"] == len(kept) - int(found)
    assert [f.read_bytes() for f in files] == before
    print(
        "Passed detector architecture, comparison, ZIP preview and fine-tuning checks."
    )


if __name__ == "__main__":
    exercise()

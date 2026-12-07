"""Check imported and randomly initialized Faster R-CNN on wide images, including offline ONNX."""

import io
import json
import os
import runpy
import sys
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch

from acceptance import api, image_upload, media, REPO, RUNS, UploadFile, wait_for_worker
from fabric.export import Portable, compare
from fabric.learning import model_for, prepare, restore_model
from fabric.store import ROOT, WEIGHTS

ARCH = "fasterrcnn_resnet50_fpn"


def detector_photo(index):
    if index % 3:
        return image_upload(index)
    # Negative examples contain an empty scene, with a different shade for each source.
    stream = io.BytesIO()
    shade = 110 + 3 * index
    Image.new("RGB", (160, 96), (shade, shade, shade)).save(stream, "PNG")
    stream.seek(0)
    return UploadFile(stream, filename=f"{index}.png")


def exercise(reference):
    torch.set_num_threads(4)
    os.environ["TORCH_HOME"] = str(ROOT / "empty-cache")
    guard = ROOT / "sitecustomize.py"
    guard.write_text(
        "import sys\ndef offline(event, args):\n"
        "    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'): raise OSError('Offline detector test')\n"
        "sys.addaudithook(offline)\n",
        encoding="utf8",
    )
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    runpy.run_path(str(guard))
    classes = ["ring", "center"]
    key = api.create(
        api.Project(name="Wide detector check", mode="detection", classes=classes)
    )["id"]
    photos = [detector_photo(i) for i in range(12)]
    media.import_files(key, photos, [p.filename for p in photos], None, False)
    for i, item in enumerate(api.detail(key)["media"]):
        boxes = (
            []
            if i % 3 == 0
            else [
                api.Box(label=0, xyxy=(14, 6, 144, 87)),
                api.Box(label=1, xyxy=(61, 32, 98, 60)),
            ]
        )
        api.annotate(
            item["id"], api.Annotation(boxes=boxes, done=True, group=item["name"])
        )
    wrong = io.BytesIO()
    torch.save(model_for("resnet18", 2).state_dict(), wrong)
    wrong.seek(0)
    try:
        api.upload_weights(key, UploadFile(wrong, filename="classifier.pt"), ARCH)
    except ValueError as exc:
        assert "Faster R-CNN" in str(exc)
    else:
        raise AssertionError("A classifier file was accepted as a detector")
    assert not api.detail(key)["imported_weights"] and not api.detail(key)["runs"]
    with reference.open("rb") as stream:
        source = api.upload_weights(key, UploadFile(stream, filename=reference.name))
    copy = WEIGHTS / key / (source["sha256"] + ".pth")
    with copy.open("rb") as stream:
        imported = model_for(ARCH, 2, imported=stream)
    base = torch.load(reference, map_location="cpu", weights_only=True)
    predictor = imported.roi_heads.box_predictor
    assert (
        predictor.cls_score.out_features == 3 and predictor.bbox_pred.out_features == 12
    )
    transferred = imported.state_dict()
    for name in (
        "backbone.body.conv1.weight",
        "roi_heads.box_head.fc6.weight",
        "rpn.head.cls_logits.weight",
    ):
        assert torch.equal(base[name], transferred[name])
    del base, imported, predictor, transferred

    def train(epochs=1, **cfg):
        run = api.train(key, api.Training(epochs=epochs, device="cpu", **cfg))
        assert wait_for_worker(key, run["id"])["status"] == "ready"
        return run["id"]

    transfer = train(weights_sha256=source["sha256"])
    assert api.results(transfer, "val")["source_weights"] == source
    # Compare every returned candidate: this check measures the coordinate transform.
    api.action(transfer, "validate", api.Threshold(threshold=0))
    wait_for_worker(key, transfer)
    photo = api.try_image(transfer, image_upload(37))
    assert photo["classes"] == classes and photo["pred"]
    assert (photo["width"], photo["height"]) == (160, 96)
    net = restore_model(ARCH, 2, RUNS / transfer / "best.pt")
    with Image.open(image_upload(37).file) as im, torch.inference_mode():
        raw = net(prepare(im, "detection")[0].unsqueeze(0))[0]
    projected = []
    for coords, label in zip(raw["boxes"].tolist(), raw["labels"].tolist()):
        # Independent inverse for this 160 x 96 fixture: scale by 4, pad 128 px vertically.
        left, top, right, bottom = coords
        rect = np.clip(
            [left / 4, (top - 128) / 4, right / 4, (bottom - 128) / 4],
            0,
            [160, 96, 160, 96],
        )
        if rect[2] > rect[0] and rect[3] > rect[1]:
            projected.append((rect, label - 1))
    assert len(projected) == len(photo["pred"])
    for (rect, label), box in zip(projected, photo["pred"]):
        assert classes[label] == classes[box["label"]]
        np.testing.assert_allclose(rect, box["xyxy"], atol=1e-3)
    del net
    for box in photo["pred"]:
        x1, y1, x2, y2 = box["xyxy"]
        assert (
            0 <= x1 < x2 <= 160
            and 0 <= y1 < y2 <= 96
            and 0 <= box["label"] < len(classes)
        )

    torch.manual_seed(42)
    initial = model_for(ARCH, 2)
    assert all(p.requires_grad for p in initial.backbone.parameters())
    # With more tied anchors than slots, ONNX TopK keeps the lowest indices per level.
    rpn = initial.rpn.eval()
    limit = rpn.pre_nms_top_n()
    levels = [limit + 2, 2]
    indices = rpn._get_top_n_idx(torch.ones(1, sum(levels)), levels)
    assert indices.tolist() == [[*range(limit), limit + 2, limit + 3]]
    del rpn
    stem = initial.backbone.body.conv1.weight.detach().clone()
    del initial
    scratch = train(epochs=16, random_init=True)
    trained = restore_model(ARCH, 2, RUNS / scratch / "best.pt")
    assert not torch.equal(stem, trained.backbone.body.conv1.weight)
    assert not list((ROOT / "empty-cache").rglob("*.pth"))
    threshold = api.Threshold(threshold=0.30)
    api.action(scratch, "validate", threshold)
    wait_for_worker(key, scratch)
    api.action(scratch, "export", threshold)
    assert wait_for_worker(key, scratch)["status"] == "exported"
    with zipfile.ZipFile(RUNS / scratch / "model.zip") as archive:
        assert json.loads(archive.read("classes.json")) == classes
        manifest = json.loads(archive.read("model.json"))
        assert (
            manifest["verification"]["empty_case"]
            and manifest["threshold"] == threshold.threshold
        )
    session = ort.InferenceSession(
        str(RUNS / scratch / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    wrap = Portable(trained, "detection").eval()
    with Image.open(image_upload(37).file) as wide:
        frames = [
            prepare(wide, "detection")[0],
            prepare(Image.new("RGB", (160, 96), "black"), "detection")[0],
        ]
    counts = []
    with torch.inference_mode():
        for frame in frames:
            batch = frame.unsqueeze(0)
            expected = [v.numpy() for v in wrap(batch)]
            actual = session.run(None, {"image": batch.numpy()})
            counts.append(compare(expected, actual, manifest["threshold"]))
    assert counts[0] > 0 and counts[1] == 0, counts
    print(
        f"Passed imported head and original-pixel boxes; scratch PyTorch/ONNX detections {counts} at threshold {threshold.threshold}.",
        flush=True,
    )


if __name__ == "__main__":
    exercise(
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else REPO
        / "workspace/cache/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"
    )

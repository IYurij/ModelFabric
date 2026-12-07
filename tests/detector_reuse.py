"""Exercise detector checkpoint reuse, frozen buffers and class-head replacement."""

import hashlib
from unittest.mock import patch

from PIL import Image
import torch

from acceptance import RUNS, api, image_upload, media, wait_for_worker
from fabric import learning, worker
from fabric.store import db, get, save


def exercise():
    torch.set_num_threads(6)
    project = api.Project(name="Detector reuse", mode="detection", classes=["ring"])
    key = api.create(project)["id"]
    photos = [image_upload(i) for i in range(8)]
    media.import_files(key, photos, [p.filename for p in photos], None, False)
    ring = api.Box(label=0, xyxy=(14, 6, 144, 87))
    for item in api.detail(key)["media"]:
        api.annotate(item["id"], api.Annotation(boxes=[ring], done=True))

    def start(**options):
        return api.train(key, api.Training(epochs=1, device="cpu", **options))

    parent_id = start(random_init=True)["id"]
    assert wait_for_worker(key, parent_id)["status"] == "ready"
    api.action(parent_id, "validate", api.Threshold(threshold=0.05))
    wait_for_worker(key, parent_id)
    parent_path = RUNS / parent_id / "best.pt"
    with parent_path.open("rb") as f:
        original_hash = hashlib.file_digest(f, "sha256").digest()
    with db() as con:
        # Runs saved before architecture and class metadata lived in the run record.
        old = get(con, "runs", parent_id)
        del old["classes"], old["architecture"]
        save(con, "runs", old)
    assert api.detail(key)["runs"][0]["classes"] == ["ring"]
    with Image.open(image_upload(37).file) as image:
        trial = learning.prepare(image, "detection")[0][None]
    parent = learning.restore_model("fasterrcnn_resnet50_fpn", 1, parent_path)
    with torch.inference_mode():
        expected = parent(trial)[0]
    assert len(expected["boxes"]) > 0
    del parent

    # Execute this worker in-process to inspect the model before its first update.
    with patch.object(api, "launch", side_effect=lambda con, run, action: run):
        child = start(parent_run=parent_id, layers="output")
    assert child["threshold"] == 0.05 and child["id"] != parent_id
    train_epoch = learning.train_epoch

    def inspected_epoch(net, *args):
        with torch.inference_mode():
            actual = net.eval()(trial)[0]
        for field in ("boxes", "labels", "scores"):
            assert torch.equal(expected[field], actual[field])
        return train_epoch(net, *args)

    with patch.object(learning, "train_epoch", side_effect=inspected_epoch):
        worker.run(child["id"], "train")
    before = learning.load_tensors(parent_path)
    after = learning.load_tensors(RUNS / child["id"] / "best.pt")
    changed = {name for name in before if not torch.equal(before[name], after[name])}
    assert changed == {
        "roi_heads.box_predictor." + suffix
        for suffix in (
            "cls_score.weight",
            "cls_score.bias",
            "bbox_pred.weight",
            "bbox_pred.bias",
        )
    }, changed
    del after

    project.classes.append("center")
    api.edit_project(key, project)
    center = api.Box(label=1, xyxy=(61, 32, 98, 60))
    for item in api.detail(key)["media"]:
        api.annotate(item["id"], api.Annotation(boxes=[ring, center], done=True))
    try:
        start(parent_run=parent_id)
    except ValueError as exc:
        assert "Class names or their order differ" in str(exc)
    else:
        raise AssertionError("Changed classes require confirmation")
    full = start(parent_run=parent_id, replace_head=True)
    assert wait_for_worker(key, full["id"])["status"] == "ready"
    updated = learning.load_tensors(RUNS / full["id"] / "best.pt")
    assert updated["roi_heads.box_predictor.cls_score.weight"].shape[0] == 3
    assert updated["roi_heads.box_predictor.bbox_pred.weight"].shape[0] == 12
    assert not torch.equal(
        before["backbone.body.conv1.weight"], updated["backbone.body.conv1.weight"]
    )
    with parent_path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").digest() == original_hash
    print(
        "Passed detector reuse, predictor-only training and full-network class expansion."
    )


if __name__ == "__main__":
    exercise()

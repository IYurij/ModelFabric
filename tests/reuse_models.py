"""Exercise classifier selection, checkpoint reuse and moving a ZIP to a fresh data root."""

import json
import subprocess
import sys
import zipfile
from pathlib import Path

from acceptance import api, image_upload, media, wait_for_worker, REPO, RUNS, UploadFile
import torch
from torchvision.models import MobileNet_V3_Small_Weights, ResNet18_Weights


def fixture(classes):
    project = api.create(
        api.Project(name="Reuse check", mode="classification", classes=classes)
    )["id"]
    photos = [image_upload(i) for i in range(12)]
    media.import_files(
        project,
        photos,
        [f"{classes[i % 2]}/{p.filename}" for i, p in enumerate(photos)],
        None,
        True,
    )
    return project


def train(project, **settings):
    r = api.train(project, api.Training(epochs=1, device="cpu", **settings))
    return wait_for_worker(project, r["id"])


def restored(zip_path, expected):
    project = fixture(["Crack", "Pass"])
    with zip_path.open("rb") as stream:
        bundle = api.upload_bundle(project, UploadFile(stream, filename="model.zip"))
    assert bundle["classes"] == ["Pass", "Crack"]
    actual = api.preview_bundle(project, bundle["id"], image_upload(95))
    assert actual["classes"] == bundle["classes"] and actual["pred"] == expected["pred"]
    assert abs(actual["score"] - expected["score"]) < 1e-6
    cfg = dict(architecture=bundle["architecture"], bundle_id=bundle["id"])
    try:
        train(project, **cfg)
    except ValueError as exc:
        assert "order" in str(exc)
    else:
        raise AssertionError("Reordered classes accepted without confirmation")
    assert not api.detail(project)["runs"]
    r = train(project, **cfg, replace_head=True)
    assert api.results(r["id"], "val")["classes"] == ["Crack", "Pass"]
    print(
        "Clean storage: ZIP prediction matches and replacement head trained.",
        flush=True,
    )


def exercise():
    project = fixture(["Pass", "Crack"])
    # Fetch each official reference once, then exercise the local-file API.
    reference = {}
    for name, weights in [
        ("resnet18", ResNet18_Weights.DEFAULT),
        ("mobilenet_v3_small", MobileNet_V3_Small_Weights.DEFAULT),
    ]:
        weights.get_state_dict(progress=False, check_hash=True)
        reference[name] = (
            Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
        )
    with reference["resnet18"].open("rb") as stream:
        try:
            api.upload_weights(
                project, UploadFile(stream, filename="wrong.pt"), "mobilenet_v3_small"
            )
        except ValueError as exc:
            assert "do not match" in str(exc)
        else:
            raise AssertionError("Accepted a mismatched architecture")
    r = train(project)
    parent = train(project, architecture="mobilenet_v3_small")
    with reference["mobilenet_v3_small"].open("rb") as stream:
        source = api.upload_weights(
            project, UploadFile(stream, filename="mobile.pth"), "mobilenet_v3_small"
        )
    mobile = train(
        project, architecture="mobilenet_v3_small", weights_sha256=source["sha256"]
    )
    key = mobile["id"]
    original = api.try_image(key, image_upload(95))
    checkpoint = RUNS / key / "best.pt"
    before = torch.load(checkpoint, weights_only=True)
    base = torch.load(reference["mobilenet_v3_small"], weights_only=True)
    assert before["classifier.3.weight"].shape[0] == 2
    assert not torch.equal(before["features.0.0.weight"], base["features.0.0.weight"])
    child = train(
        project, architecture="mobilenet_v3_small", parent_run=key, layers="output"
    )
    after = torch.load(RUNS / child["id"] / "best.pt", weights_only=True)
    changed = {k for k in before if not torch.equal(before[k], after[k])}
    assert changed == {"classifier.3.bias", "classifier.3.weight"}
    assert child["id"] != key and api.try_image(key, image_upload(95)) == original
    assert child["history"] and len(child["history"]) == len(mobile["history"]) == 1
    assert {x["architecture"] for x in (r, parent)} == {
        "resnet18",
        "mobilenet_v3_small",
    }
    assert len({x["version"] for x in (r, parent, mobile, child)}) == 1
    assert all(x["training_seconds"] > 0 for x in (r, mobile, child))
    api.action(key, "export", api.Threshold())
    assert wait_for_worker(project, key)["status"] == "exported"
    archive = RUNS / key / "model.zip"
    with zipfile.ZipFile(archive) as z:
        assert json.loads(z.read("model.json"))["verification"]["frames"] > 0
    subprocess.run(
        [
            sys.executable,
            __file__,
            str(archive),
            json.dumps({k: original[k] for k in ("pred", "score")}),
        ],
        cwd=REPO,
        check=True,
    )
    print(
        "Verified both classifiers, checkpoint reuse, layer updates and ONNX parity.",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        restored(Path(sys.argv[1]), json.loads(sys.argv[2]))
    else:
        exercise()

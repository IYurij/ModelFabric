"""Check offline initialization, block definitions, revisions and a portable custom CNN."""

import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np
import onnxruntime as ort
from PIL import Image
import torch
from torch import nn

from acceptance import api, media, RUNS, UploadFile
from reuse_models import train
from fabric.architectures import build_network, SMALL_CNN
from fabric.learning import model_for, prepare, restore_model
from fabric.store import ROOT, WEIGHTS


def stripes(index):
    y, x = np.indices((48, 64))
    coord = x if index % 2 else y
    array = (((coord + index // 2) // (2 + index % 3) % 2) * 160 + index).astype(
        "uint8"
    )
    stream = io.BytesIO()
    Image.fromarray(array).convert("RGB").save(stream, "PNG")
    stream.seek(0)
    return UploadFile(stream, filename=f"stripes-{index}.png")


def fresh_install(archive, prediction):
    project = api.create(
        api.Project(
            name="Restored stripes",
            mode="classification",
            classes=["horizontal", "vertical"],
        )
    )["id"]
    with archive.open("rb") as stream:
        bundle = api.upload_bundle(project, UploadFile(stream, filename="custom.zip"))
    actual = api.preview_bundle(project, bundle["id"], stripes(31))
    assert (
        actual["pred"] == prediction["pred"]
        and abs(actual["score"] - prediction["score"]) < 1e-6
    )
    net = restore_model(
        "custom_cnn",
        2,
        WEIGHTS / project / (bundle["id"] + ".pt"),
        bundle["definition"],
    )
    with Image.open(stripes(31).file) as im:
        tensor = prepare(im, "classification")[0].unsqueeze(0)
    with torch.no_grad():
        expected = net(tensor).softmax(1).numpy()
    with zipfile.ZipFile(archive) as z:
        session = ort.InferenceSession(
            z.read("model.onnx"), providers=["CPUExecutionProvider"]
        )
        actual = session.run(None, {"image": tensor.numpy()})[0]
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def exercise():
    cache = ROOT / "empty-cache"
    os.environ["TORCH_HOME"] = str(cache)
    # Guard the actual training workers, including the first model construction.
    (ROOT / "sitecustomize.py").write_text(
        "import sys\ndef offline(event,args):\n"
        "    if event in ('socket.connect','socket.getaddrinfo'): raise OSError('Offline test')\n"
        "sys.addaudithook(offline)\n",
        encoding="utf8",
    )
    os.environ["PYTHONPATH"] = str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", "")
    classes = ["horizontal", "vertical"]
    project = api.create(
        api.Project(name="Custom stripes", mode="classification", classes=classes)
    )["id"]
    images = [stripes(i) for i in range(16)]
    media.import_files(
        project,
        images,
        [f"{classes[i % 2]}/{m.filename}" for i, m in enumerate(images)],
        None,
        True,
    )
    torch.manual_seed(42)
    first = model_for("resnet18", 2).state_dict()
    torch.manual_seed(42)
    second = model_for("resnet18", 2).state_dict()
    assert all(torch.equal(v, second[k]) for k, v in first.items())
    del first, second
    ids = [
        train(project, architecture="resnet18", random_init=True)["id"]
        for _ in range(2)
    ]
    a, b = [torch.load(RUNS / key / "best.pt", weights_only=True) for key in ids]
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    assert not list(cache.rglob("*.pth"))
    del a, b

    reference = nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(4),
        nn.Flatten(),
        nn.Linear(8 * 28 * 28, 2),
    )
    net = build_network(json.loads(json.dumps(SMALL_CNN)), 2)
    net.classifier.load_state_dict(reference.state_dict())
    x = torch.randn(1, 3, 224, 224)
    assert torch.equal(reference(x), net(x))
    info = api.check_architecture(project, SMALL_CNN)
    assert info["parameters"] == sum(p.numel() for p in reference.parameters())
    invalid = {"version": 1, "blocks": [{"type": "Dense", "units": "classes"}]}
    try:
        train(project, architecture="custom_cnn", definition=invalid)
    except ValueError as exc:
        assert (
            "Layer 1" in str(exc)
            and "[features]" in str(exc)
            and "[3, 224, 224]" in str(exc)
        )
    else:
        raise AssertionError("Invalid architecture accepted")
    assert len(api.detail(project)["runs"]) == 2
    run = train(project, architecture="custom_cnn", definition=SMALL_CNN)
    key = run["id"]
    pred = api.try_image(key, stripes(31))
    edited = copy.deepcopy(SMALL_CNN)
    edited["blocks"][0]["filters"] = 12
    changed = api.save_architecture(project, edited)
    assert info["parameters"] != changed["parameters"]
    later = train(project, architecture="custom_cnn")
    assert (
        later["architecture_revision"]
        == changed["revision"]
        != run["architecture_revision"]
    )
    result = api.results(key, "val")
    assert (
        result["definition"] == SMALL_CNN
        and result["rows"]
        and api.try_image(key, stripes(31)) == pred
    )
    assert api.detail(project)["project"]["custom_architecture"] == edited
    api.action(key, "export", api.Threshold())
    from acceptance import wait_for_worker

    assert wait_for_worker(project, key)["status"] == "exported"
    archive = RUNS / key / "model.zip"
    subprocess.run(
        [
            sys.executable,
            __file__,
            str(archive),
            json.dumps({k: pred[k] for k in ("score", "pred")}),
        ],
        check=True,
    )
    print(
        "Passed: offline ResNet, stripes CNN, shape errors, saved revisions and fresh ZIP/ONNX parity.",
        flush=True,
    )


if __name__ == "__main__":
    if len(sys.argv) == 3:
        fresh_install(Path(sys.argv[1]), json.loads(sys.argv[2]))
    else:
        exercise()

"""Offline acceptance test. Pass a local Torchvision 1,000-class ResNet-18 state dictionary."""

import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile


def exercise(reference):
    import torch
    from starlette.datastructures import UploadFile
    from fabric import api
    from fabric.learning import model_for
    from fabric.sample import bearing, practice_frames
    from fabric.store import ROOT, RUNS, WEIGHTS

    def wait(run_id):
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            run = next(r for r in api.detail(project)["runs"] if r["id"] == run_id)
            if run["status"] not in api.ACTIVE:
                assert run["status"] in ("ready", "exported"), run.get("error")
                return
            time.sleep(0.5)
        raise AssertionError("Worker timed out")

    project = api.example("classification")["id"]
    detail = api.detail(project)
    for key, label in practice_frames(detail["project"], detail["media"]).items():
        api.annotate(key, api.Annotation(label=label, done=True))

    wrong = io.BytesIO()
    torch.save({"different_layer": torch.zeros(1)}, wrong)
    module = io.BytesIO()
    torch.save(torch.nn.Linear(1, 1), module)
    for contents, expected in [
        (b"damaged", "Cannot read"),
        (module.getvalue(), "Cannot read"),
        (wrong.getvalue(), "do not match"),
    ]:
        try:
            api.upload_weights(
                project, UploadFile(io.BytesIO(contents), filename="invalid.pt")
            )
        except ValueError as exc:
            assert expected in str(exc), exc
        else:
            raise AssertionError("Accepted invalid weights")
    assert api.detail(project)["imported_weights"] == []

    original = ROOT / "reference.pth"
    shutil.copyfile(reference, original)
    with original.open("rb") as stream:
        source = api.upload_weights(project, UploadFile(stream, filename=original.name))
    original.unlink()
    with reference.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    assert source == {"filename": original.name, "sha256": checksum}
    assert api.detail(project)["imported_weights"] == [dict(source, architecture="resnet18")]
    local = WEIGHTS / project / (checksum + ".pth")
    with local.open("rb") as stream:
        net = model_for("resnet18", 2, imported=stream)
    pretrained = torch.load(reference, weights_only=True, map_location="cpu")
    assert pretrained["fc.weight"].shape[0] == 1000 and net.fc.out_features == 2
    backbone = net.state_dict()
    assert all(
        torch.equal(backbone[k], v)
        for k, v in pretrained.items()
        if not k.startswith("fc.")
    )
    del backbone, pretrained, net

    run = api.train(
        project, api.Training(epochs=1, device="cpu", weights_sha256=checksum)
    )
    key = run["id"]
    wait(key)
    assert api.results(key, "val")["source_weights"] == source
    # A completed run needs only its own checkpoint for all remaining operations.
    local.unlink()
    photo = io.BytesIO()
    bearing(151, True).save(photo, "PNG")
    photo.seek(0)
    prediction = api.try_image(key, UploadFile(photo, filename="separate.png"))
    assert prediction["classes"] == ["Pass", "Crack"] and prediction["pred"] in (0, 1)
    api.action(key, "export", api.Threshold())
    wait(key)
    with zipfile.ZipFile(RUNS / key / "model.zip") as bundle:
        manifest = json.loads(bundle.read("model.json"))
        assert (
            manifest["architecture"] == "resnet18"
            and manifest["source_weights"] == source
        )
        assert manifest["verification"][
            "frames"
        ] > 0 and checksum.encode() in bundle.read("report.html")
    assert not list(Path(os.environ["TORCH_HOME"]).rglob("*.pth"))
    assert not (ROOT / "network-attempt").exists()
    print("Offline import, backbone, preview and ONNX export verified.", flush=True)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[1]
    reference = Path(sys.argv[1]).resolve(strict=True)
    if sys.argv[2:] == ["--isolated"]:
        exercise(reference)
    else:
        verify = repo / ".verify"
        verify.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=verify, prefix="offline-import-") as temp:
            root = Path(temp)
            # Python imports sitecustomize on startup, including in both real workers.
            (root / "sitecustomize.py").write_text(
                "import os, sys\n"
                "def offline(event, args):\n"
                "    if event in ('socket.connect', 'socket.getaddrinfo', 'socket.sendto'):\n"
                "        open(os.path.join(os.environ['MODELFABRIC_DATA'], 'network-attempt'), 'a').close()\n"
                "        raise OSError('Network disabled for the offline acceptance test')\n"
                "sys.addaudithook(offline)\n",
                encoding="utf-8",
            )
            subprocess.run(
                [sys.executable, __file__, str(reference), "--isolated"],
                cwd=repo,
                env={
                    **os.environ,
                    "MODELFABRIC_DATA": temp,
                    "TORCH_HOME": str(root / "empty-cache"),
                    "PYTHONPATH": os.pathsep.join([temp, str(repo)]),
                },
                check=True,
            )

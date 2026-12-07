import hashlib
import os
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

from .store import BUILTIN_ARCHITECTURES, CLASSIFIERS, DETECTORS, ROOT, WEIGHTS, db, get

RESNET18_FILE = "resnet18-f37072fd.pth"
RESNET18_URL = "https://download.pytorch.org/models/" + RESNET18_FILE
RESNET18_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"


def check_classification(project_id):
    with db() as con:
        project = get(con, "projects", project_id)
    if project["mode"] != "classification":
        raise ValueError("Classifier weights require a classification project.")


def import_weights(project_id, upload, architecture=None):
    return save_weights(
        project_id,
        Path(upload.filename or "weights.pth").name,
        upload.file,
        architecture=architecture,
    )


def download_resnet18(project_id):
    check_classification(project_id)
    cache = Path(os.environ.get("TORCH_HOME", ROOT / "cache")) / "hub" / "checkpoints"
    for candidate in (
        WEIGHTS / project_id / (RESNET18_SHA256 + ".pth"),
        cache / RESNET18_FILE,
    ):
        if candidate.is_file():
            with candidate.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() == RESNET18_SHA256:
                    stream.seek(0)
                    return save_weights(
                        project_id, RESNET18_FILE, stream, RESNET18_SHA256
                    )
    try:
        with urlopen(RESNET18_URL, timeout=30) as stream:
            return save_weights(project_id, RESNET18_FILE, stream, RESNET18_SHA256)
    except (OSError, HTTPException) as exc:
        raise ValueError(
            "Could not download and save the weights from PyTorch. Check your connection and available disk space, then retry."
        ) from exc


def save_weights(
    project_id, filename, source, expected_digest=None, architecture="resnet18"
):
    from .learning import detector_from_weights, imported_classifier

    with db() as con:
        mode = get(con, "projects", project_id)["mode"]
    if architecture is None:
        architecture = BUILTIN_ARCHITECTURES[mode]
    is_detector = architecture in DETECTORS
    if not is_detector and architecture not in CLASSIFIERS:
        raise ValueError("Choose a supported model architecture.")
    if is_detector != (mode == "detection"):
        raise ValueError("Choose weights for this project's task type.")

    folder = WEIGHTS / project_id
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "upload.pth"
        with path.open("wb") as dest:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                dest.write(chunk)
        checksum = digest.hexdigest()
        if expected_digest is not None and checksum != expected_digest:
            raise ValueError(
                "The downloaded file failed its SHA-256 check. Try downloading it again."
            )
        with path.open("rb") as stream:
            if is_detector:
                detector_from_weights(stream, architecture=architecture)
            else:
                imported_classifier(stream, architecture)
        with db() as con:
            con.execute("begin immediate")
            if get(con, "projects", project_id)["mode"] != mode:
                raise ValueError("Choose weights for this project's task type.")
            saved = folder / (checksum + ".pth")
            intact = False
            if saved.is_file():
                with saved.open("rb") as existing:
                    intact = (
                        hashlib.file_digest(existing, "sha256").hexdigest() == checksum
                    )
            if not intact:
                path.replace(saved)
            con.execute(
                "insert into imported_weights(project,sha256,filename,architecture) values(?,?,?,?) on conflict(project,sha256) "
                "do update set filename=excluded.filename",
                (project_id, checksum, filename, architecture),
            )
        return dict(filename=filename, sha256=checksum)

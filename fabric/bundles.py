import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from .store import CLASSIFIER_PREPROCESSING, CLASSIFIERS, WEIGHTS, db, dump, get, uid
from .weights import check_classification
from .architectures import inspect_network


def import_bundle(project_id, upload):
    from .learning import restore_model

    check_classification(project_id)
    folder = WEIGHTS / project_id
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staged = Path(temp) / "best.pt"
        try:
            with zipfile.ZipFile(upload.file) as archive:
                for name, limit in (
                    ("model.json", 1 << 20),
                    ("classes.json", 1 << 20),
                    ("best.pt", 256 << 20),
                ):
                    if (
                        archive.namelist().count(name) != 1
                        or archive.getinfo(name).file_size > limit
                    ):
                        raise ValueError(f"Invalid ModelFabric ZIP entry: {name}.")
                manifest = json.loads(archive.read("model.json"))
                classes = json.loads(archive.read("classes.json"))
                if (
                    not isinstance(manifest, dict)
                    or manifest.get("mode") != "classification"
                    or manifest.get("architecture") not in (*CLASSIFIERS, "custom_cnn")
                ):
                    raise ValueError(
                        "Choose a ModelFabric ZIP for a supported classifier."
                    )
                if (
                    manifest.get("preprocessing") != CLASSIFIER_PREPROCESSING
                    or manifest.get("input")
                    != {
                        "name": "image",
                        "shape": [1, 3, 224, 224],
                        "dtype": "float32",
                        "channels": "RGB",
                    }
                    or manifest.get("outputs") != ["probabilities"]
                ):
                    raise ValueError(
                        "This ZIP uses an unsupported input, preprocessing or output format."
                    )
                if (
                    not isinstance(classes, list)
                    or not 2 <= len(classes) <= 10000
                    or not all(isinstance(c, str) and c.strip() for c in classes)
                    or len(set(classes)) != len(classes)
                ):
                    raise ValueError(
                        "The ZIP must contain unique class names in output order."
                    )
                custom = manifest["architecture"] == "custom_cnn"
                definition = manifest.get("definition") if custom else None
                if custom:
                    revision = inspect_network(definition, len(classes))["revision"]
                    if manifest.get("architecture_revision") != revision:
                        raise ValueError(
                            "The architecture revision does not match its block definition."
                        )
                with archive.open("best.pt") as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
            restore_model(manifest["architecture"], len(classes), staged, definition)
        except (zipfile.BadZipFile, RuntimeError, KeyError, NotImplementedError) as exc:
            raise ValueError(
                "Cannot restore this ModelFabric export. Check its manifest and weights."
            ) from exc
        item = dict(
            id=uid(),
            filename=Path(upload.filename or "model.zip").name,
            architecture=manifest["architecture"],
            classes=classes,
            preprocessing=manifest["preprocessing"],
        )
        if custom:
            item.update(definition=definition, architecture_revision=revision)
        path = folder / (item["id"] + ".pt")
        try:
            with db() as con:
                con.execute("begin immediate")
                if get(con, "projects", project_id)["mode"] != "classification":
                    raise ValueError("Choose a classification project.")
                staged.replace(path)
                con.execute(
                    "insert into bundles values(?,?,?)",
                    (item["id"], project_id, dump(item)),
                )
        except Exception:
            path.unlink(missing_ok=True)
            raise
        return item

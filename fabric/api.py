from functools import lru_cache
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Literal

import psutil
from fastapi import FastAPI, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .media import check, extract, import_media_ids, thumbnail, validate_box
from .sample import _render_bearing, sample_data, practice_frames, check_practice
from PIL import ImageDraw
from .legacy import migrate_examples, translate_snapshot
from .architectures import SMALL_CNN, SMALL_DETECTOR, inspect_network
from . import video_jobs
from . import tabular
from . import wsp
from .events import router as events_router
from .store import (
    BUILTIN_ARCHITECTURES,
    CLASSIFIERS,
    CUSTOM_ARCHITECTURES,
    DETECTORS,
    MEDIA,
    RUNS,
    WEIGHTS,
    db,
    dump,
    get,
    init,
    now,
    read_file,
    records,
    save,
    split_data,
    uid,
    write_file,
)

init()
migrate_examples()
app = FastAPI(title="ModelFabric", docs_url=None, redoc_url=None)
app.include_router(events_router)
app.include_router(tabular.router)
app.include_router(wsp.router)
ACTIVE = {"training", "validating", "exporting"}


@app.middleware("http")
async def local_only(request: Request, call_next):
    host = request.url.hostname
    origin = request.headers.get("origin")
    if host not in ("localhost", "127.0.0.1", "::1", "testserver") or (
        origin and origin != str(request.base_url).rstrip("/")
    ):
        return JSONResponse(
            {"detail": "Only the local interface is allowed."}, status_code=403
        )
    return await call_next(request)


@app.exception_handler(ValueError)
async def bad_input(request, exc):
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(KeyError)
async def missing(request, exc):
    return JSONResponse({"detail": "Record not found."}, status_code=404)


class Goal(BaseModel):
    metric: Literal["recall", "precision", "f1", "accuracy", "map", "latency"]
    label: int | None = None
    target: float = Field(ge=0)


class Project(BaseModel):
    name: str = Field(min_length=1, max_length=160)
    mode: Literal["classification", "detection", "tabular"]
    description: str = ""
    decision: str = ""
    classes: list[str] = Field(default_factory=list)
    goals: list[Goal] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_project(self):
        self.name = self.name.strip()
        if self.mode == "tabular":
            check(
                self.name and not self.classes and not self.goals,
                "Name the project. Choose its target after importing a CSV.",
            )
            return self
        self.classes = [s.strip() for s in self.classes]
        check(
            self.name
            and self.classes
            and all(self.classes)
            and len(set(self.classes)) == len(self.classes),
            "Enter a project name and unique, nonempty class names.",
        )
        check(
            self.mode != "classification" or len(self.classes) >= 2,
            "Classification requires at least two classes.",
        )
        for g in self.goals:
            check(
                g.metric == "latency" or g.target <= 1,
                "The metric target must be between 0 and 1.",
            )
            check(
                g.label is None
                or (
                    g.metric in ("recall", "precision", "f1")
                    and 0 <= g.label < len(self.classes)
                ),
                "Invalid class for this criterion.",
            )
            check(
                g.metric
                not in (("accuracy",) if self.mode == "detection" else ("map",)),
                "This criterion is unavailable for this task.",
            )
        return self


def insert_project(con, p):
    item = dict(id=uid(), created=now(), **p)
    con.execute(
        "insert into projects values(?,?,?)", (item["id"], dump(item), item["created"])
    )
    return item


@app.get("/api/projects")
def projects():
    with db() as con:
        return [
            {**json.loads(r[0]), "images": r[1], "experiments": r[2], "rows": r[3]}
            for r in con.execute("""
        select p.data,(select count(*) from media m where m.project=p.id and json_extract(m.data,'$.kind')='image'),
        (select count(*) from runs r where r.project=p.id),coalesce(json_extract(t.data,'$.count'),0)
        from projects p left join tabular_datasets t on t.project=p.id order by p.rowid desc""")
        ]


@app.post("/api/projects")
def create(p: Project):
    with db() as con:
        return insert_project(con, p.model_dump())


@app.post("/api/example")
def example(mode: Literal["classification", "detection"] = "classification"):
    with db() as con:
        p = insert_project(
            con,
            dict(
                name="Bearing inspection"
                if mode == "classification"
                else "Bearing crack detection",
                mode=mode,
                template="bearing",
                description="Identify cracked bearing rings in inspection images."
                if mode == "classification"
                else "Locate each crack on the bearing ring.",
                decision="Send cracked bearings for a second inspection.",
                classes=["Pass", "Crack"] if mode == "classification" else ["Crack"],
                goals=[
                    dict(
                        metric="recall",
                        label=1 if mode == "classification" else 0,
                        target=0.95,
                    ),
                    dict(metric="latency", label=None, target=100),
                ],
            ),
        )
        sample_data(con, p["id"], mode)
        return p


@app.post("/api/wsp/examples/{kind}")
def program_example(kind: Literal["affine", "xor", "stripes", "iris"]):
    examples = Path(__file__).resolve().parents[1] / "public" / "examples"
    columns = tabular.Columns
    if kind == "stripes":
        raw = wsp.stripes.csv_bytes()
        name, cols = (
            "Directional stripe filters",
            columns(features=wsp.programs.STRIPE_INPUTS, target="orientation"),
        )
    elif kind == "iris":
        raw = (examples / "iris.csv").read_bytes()
        name, cols = (
            "Iris species",
            columns(features=["petal_length", "petal_width"], target="species"),
        )
    elif kind == "xor":
        raw = (examples / "tabular-xor.csv").read_bytes()
        name, cols = (
            "Program XOR",
            columns(features=["left", "right"], target="label", group="batch"),
        )
    else:
        raw = ("x,y\n" + "".join(f"{i},{2 * i + 3}\n" for i in range(-8, 9))).encode()
        name, cols = (
            "One weight and a bias",
            columns(features=["x"], target="y", task="regression"),
        )
    data = tabular.describe(raw, kind + ".csv")
    tabular.store_csv(raw, data["sha256"])
    *_, split = tabular.prepare(data, cols)
    data.update(revision=1, columns=cols.model_dump(), split=split)
    project = Project(name=name, mode="tabular").model_dump()
    project["weight_example"] = kind
    if kind == "stripes":
        project["stripe_source"] = data["sha256"]
    with db() as con:
        p = insert_project(con, project)
        con.execute("insert into tabular_datasets values(?,?)", (p["id"], dump(data)))
    return p


@app.get("/api/preview.png")
def preview(boxed: bool = False):
    stream = io.BytesIO()
    image, boxes = _render_bearing(4, True, 600)
    if boxed:
        ImageDraw.Draw(image).rectangle(boxes[0]["xyxy"], outline="#bdf36a", width=6)
    image.save(stream, "PNG")
    return Response(
        stream.getvalue(),
        media_type="image/png",
        headers={"Cache-Control": "max-age=86400"},
    )


@app.put("/api/projects/{key}")
def edit_project(key: str, p: Project):
    with db() as con:
        con.execute("begin immediate")
        old = get(con, "projects", key)
        check(
            (old["mode"] == "tabular") == (p.mode == "tabular"),
            "Create a separate project to change the data type.",
        )
        if records(con, "media", key) or records(con, "runs", key):
            check(
                p.mode == old["mode"]
                and p.classes[: len(old["classes"])] == old["classes"],
                "After importing data, keep the existing class order and task type. You can append new classes.",
            )
        old.update(p.model_dump())
        save(con, "projects", old)
        return old


def live_run(con, r):
    if r["status"] in ACTIVE and r.get("pid"):
        try:
            proc = psutil.Process(r["pid"])
            alive = proc.is_running() and abs(proc.create_time() - r["birth"]) < 1
        except psutil.Error:
            alive = False
        if not alive:
            r.update(status="failed", error="The worker process was interrupted.")
            save(con, "runs", r)
    return r


def dataset_version(project, images, parts):
    return hashlib.sha256(
        dump([project["mode"], project["classes"], images, parts]).encode()
    ).hexdigest()[:12]


@lru_cache(maxsize=128)
def legacy_dataset_version(key):
    snapshot = read_file(RUNS / key / "snapshot.json")
    translate_snapshot(snapshot)
    return dataset_version(snapshot["project"], snapshot["media"], snapshot["parts"])


@app.get("/api/projects/{key}")
def detail(key: str):
    with db() as con:
        con.execute("begin immediate")
        p = get(con, "projects", key)
        media = records(con, "media", key)
        runs = [live_run(con, r) for r in reversed(records(con, "runs", key))]
        if p["mode"] == "tabular":
            return dict(
                project=p, media=[], runs=runs, table=tabular.project_table(con, key)
            )
        for run in runs:
            if "classes" not in run and run["best"] is not None:
                run["classes"] = snapshot_classes(
                    run["id"], p.get("template") == "legacy-bearing"
                )
        if p.get("template") == "legacy-bearing":
            for run in runs:
                run["dataset_version"] = legacy_dataset_version(run["id"])
        images = [m for m in media if m["kind"] == "image" and not m["excluded"]]
        split = split_data(p, images)
        return dict(
            bundles=records(con, "bundles", key),
            small_detector=SMALL_DETECTOR if p["mode"] == "detection" else None,
            small_cnn=SMALL_CNN if p["mode"] == "classification" else None,
            imported_weights=[
                dict(row)
                for row in con.execute(
                    "select filename,sha256,architecture from imported_weights where project=? order by rowid desc",
                    (key,),
                )
            ],
            practice_ids=list(practice_frames(p, media)),
            version=dataset_version(p, images, split["parts"]),
            project=p,
            media=media,
            split=split,
            runs=runs,
        )


@app.get("/api/experiments")
def experiments():
    with db() as con:
        con.execute("begin immediate")
        return [
            {"r": live_run(con, json.loads(row[0])), "p": json.loads(row[1])}
            for row in con.execute(
                "select r.data,p.data from runs r join projects p on r.project=p.id order by r.rowid desc"
            )
        ]


@app.post("/api/projects/{key}/import")
def ingest(
    key: str,
    files: list[UploadFile] = File(default=[]),
    paths: str = Form("[]"),
    coco: UploadFile | None = File(None),
    folders: bool = Form(False),
):
    names = json.loads(paths) or [f.filename for f in files]
    annotations = json.load(coco.file) if coco else None
    ids = import_media_ids(key, files, names, annotations, folders)
    return {"imported": len(ids), "ids": ids}


@app.get("/api/media/{key}/file")
def media_file(key: str):
    with db() as con:
        m = get(con, "media", key)
    return FileResponse(MEDIA / m["file"])


@app.get("/api/media/{key}/thumbnail")
def media_thumbnail(key: str):
    with db() as con:
        image = get(con, "media", key)
    return FileResponse(
        thumbnail(image),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=31536000, immutable"},
    )


class Clip(BaseModel):
    start: float = Field(ge=0)
    end: float | None = None
    step: float = Field(default=1, gt=0)


@app.post("/api/media/{key}/frames")
def frames(key: str, clip: Clip):
    with db() as con:
        row = con.execute("select project from media where id=?", (key,)).fetchone()
    if not row:
        raise KeyError(key)
    return {"count": extract(row[0], key, **clip.model_dump())}


class Box(BaseModel):
    label: int
    xyxy: tuple[float, float, float, float]


class Annotation(BaseModel):
    label: int | None = None
    boxes: list[Box] | None = None
    done: bool | None = None
    group: str | None = None
    notes: str | None = None
    excluded: bool | None = None


@app.post("/api/media/{key}/practice-check")
def practice_check(key: str, draft: Annotation):
    with db() as con:
        image = get(con, "media", key)
        pid = con.execute("select project from media where id=?", (key,)).fetchone()[0]
        project = get(con, "projects", pid)
        practice = practice_frames(project, records(con, "media", pid))
    check(
        key in practice,
        "Reference feedback is only available for the two practice images.",
    )
    boxes = [b.model_dump() for b in draft.boxes or []]
    for box in boxes:
        validate_box(image, project, box)
    return check_practice(
        project["mode"], practice[key], draft.label, boxes, draft.done
    )


@app.patch("/api/media/{key}")
def annotate(key: str, data: Annotation):
    with db() as con:
        con.execute("begin immediate")
        m = get(con, "media", key)
        project = con.execute(
            "select project from media where id=?", (key,)
        ).fetchone()[0]
        p = get(con, "projects", project)
        changes = data.model_dump(exclude_unset=True)
        if "group" in changes:
            check(
                m["kind"] == "image"
                and not m["source"]
                and not m.get("event_source")
                and changes["group"]
                and changes["group"].strip(),
                "Video frames inherit their source group. Other images need a nonempty group name.",
            )
        m.update(changes)
        if m["kind"] == "image":
            if p["mode"] == "classification":
                check(
                    m["label"] is None or 0 <= m["label"] < len(p["classes"]),
                    "Unknown class.",
                )
                check(not m["done"] or m["label"] is not None, "Choose a class.")
            else:
                for box in m["boxes"]:
                    validate_box(m, p, box)
        save(con, "media", m)
        return m


@app.post("/api/projects/{key}/weights")
def upload_weights(
    key: str,
    file: UploadFile = File(...),
    architecture: Literal[
        "resnet18",
        "mobilenet_v3_small",
        "fasterrcnn_mobilenet_v3_large_fpn",
        "fasterrcnn_resnet50_fpn",
    ]
    | None = None,
):
    from .weights import import_weights

    return import_weights(key, file, architecture)


@lru_cache(maxsize=256)
def snapshot_classes(run_id, legacy):
    snap = read_file(RUNS / run_id / "snapshot.json")
    if legacy:
        translate_snapshot(snap)
    return snap["project"]["classes"]


@app.post("/api/projects/{key}/bundles")
def upload_bundle(key: str, file: UploadFile = File(...)):
    from .bundles import import_bundle

    return import_bundle(key, file)


@app.post("/api/projects/{key}/bundles/{bundle_id}/preview/image")
def preview_bundle(key: str, bundle_id: str, image: UploadFile = File(...)):
    from .learning import preview_image

    with db() as con:
        row = con.execute(
            "select data from bundles where project=? and id=?", (key, bundle_id)
        ).fetchone()
        if row is None:
            raise KeyError(bundle_id)
        bundle = json.loads(row["data"])
    return preview_image(
        WEIGHTS / key / (bundle_id + ".pt"),
        bundle["architecture"],
        dict(mode=bundle.get("mode", "classification"), classes=bundle["classes"]),
        bundle.get("threshold", 0.5),
        image.file,
        bundle.get("definition"),
    )


@app.post("/api/projects/{key}/architecture/check")
def check_architecture(key: str, definition: dict):
    with db() as con:
        project = get(con, "projects", key)
        if project["mode"] == "tabular":
            return tabular.inspect_table(definition, tabular.project_table(con, key))
    return inspect_network(definition, len(project["classes"]), project["mode"])


@app.put("/api/projects/{key}/architecture")
def save_architecture(key: str, definition: dict):
    with db() as con:
        con.execute("begin immediate")
        project = get(con, "projects", key)
        info = (
            tabular.inspect_table(definition, tabular.project_table(con, key))
            if project["mode"] == "tabular"
            else inspect_network(definition, len(project["classes"]), project["mode"])
        )
        project["custom_architecture"] = definition
        save(con, "projects", project)
        return info


@app.post("/api/projects/{key}/weights/resnet18/download")
def download_project_weights(key: str):
    from .weights import download_resnet18

    return download_resnet18(key)


class Training(BaseModel):
    epochs: int = Field(default=5, ge=1, le=500)
    device: Literal["auto", "cpu"] = "auto"
    seed: int = Field(default=42, ge=0, le=2147483647)
    weights_sha256: str | None = Field(default=None, pattern="^[0-9a-f]{64}$")
    architecture: (
        Literal[
            "resnet18",
            "mobilenet_v3_small",
            "fasterrcnn_mobilenet_v3_large_fpn",
            "fasterrcnn_resnet50_fpn",
            "custom_cnn",
            "custom_detector",
        ]
        | None
    ) = None
    parent_run: str | None = None
    bundle_id: str | None = None
    replace_head: bool = False
    layers: Literal["full", "output"] = "full"
    random_init: bool = False
    definition: dict | None = None


def launch(con, r, action):
    folder = RUNS / r["id"]
    (folder / "stop").unlink(missing_ok=True)
    with (folder / "worker.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "fabric.worker", r["id"], action],
            stdout=log,
            stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    r.update(pid=proc.pid, birth=psutil.Process(proc.pid).create_time(), error=None)
    save(con, "runs", r)
    return r


def idle(con):
    video_jobs.ensure_idle(con)
    for row in con.execute(
        "select data from runs where json_extract(data,'$.status') in ('training','exporting','validating')"
    ):
        check(
            live_run(con, json.loads(row[0]))["status"] not in ACTIVE,
            "Wait for the current operation to finish.",
        )


class VideoAnalysis(BaseModel):
    run: str
    source: str


@app.post("/api/video-analyses")
def start_video_analysis(request: VideoAnalysis):
    with db() as con:
        con.execute("begin immediate")
        idle(con)
        return video_jobs.start(con, request.run, request.source)


@app.get("/api/video-analyses")
def video_history(run: str):
    return video_jobs.history(run)


@app.post("/api/video-analyses/{key}/cancel")
def cancel_video(key: str):
    return video_jobs.cancel(key)


@app.get("/api/video-analyses/{key}/frames")
def video_frames(
    key: str,
    start: int = Query(0, ge=0),
    count: int = Query(12, ge=1, le=24),
    at: float | None = Query(None, ge=0, allow_inf_nan=False),
):
    return video_jobs.frame_page(key, start, count, at)


@app.post("/api/projects/{key}/table/train")
def train_table(key: str, config: tabular.TrainTable):
    with db() as con:
        con.execute("begin immediate")
        idle(con)
        p = get(con, "projects", key)
        data = tabular.project_table(con, key)
        check(
            data and data["columns"] and data["revision"] == config.revision,
            "Save the current columns before training.",
        )
        columns = data["columns"]
        classes = data["split"]["classes"]
        programmed = config.algorithm in ("wsp", "wsp_tuned", "random_tuned")
        check(
            programmed
            or (config.algorithm == "linear") == (columns["task"] == "regression"),
            "Choose an algorithm for this target type.",
        )
        if config.algorithm in ("logistic", "dense"):
            check(len(classes) >= 2, "The training split needs at least two classes.")
        definition = (
            config.definition or p.get("custom_architecture") or tabular.DENSE_TEMPLATE
        )
        if config.algorithm == "dense":
            tabular.inspect_table(definition, data)
        origin = None
        if programmed:
            definition, origin = wsp.resolve(con, key, data, config)
        version = hashlib.sha256(dump([data["sha256"], columns]).encode()).hexdigest()[
            :16
        ]
        run = dict(
            id=uid(),
            project=key,
            status="training",
            stage="table",
            created=now(),
            classes=classes,
            config=dict(seed=42, device="cpu"),
            history=[],
            best=None,
            architecture=config.algorithm,
            version=version,
            dataset_version=version,
            table_revision=data["revision"],
        )
        folder = RUNS / run["id"]
        folder.mkdir()
        write_file(
            folder / "snapshot.json",
            dict(
                project=p,
                table=data,
                algorithm=config.algorithm,
                definition=definition
                if programmed or config.algorithm == "dense"
                else None,
                origin=origin,
                epochs=config.epochs,
                encoder="stripes-v1"
                if p.get("stripe_source") == data["sha256"]
                and columns["features"] == wsp.programs.STRIPE_INPUTS
                else None,
                version=version,
            ),
        )
        con.execute("insert into runs values(?,?,?)", (run["id"], key, dump(run)))
        return launch(con, run, "table")


@app.post("/api/projects/{key}/train")
def train(key: str, config: Training):
    with db() as con:
        con.execute("begin immediate")
        idle(con)
        p = get(con, "projects", key)
        check(p["mode"] != "tabular", "Choose a tabular algorithm for this project.")
        media = [
            m
            for m in records(con, "media", key)
            if not m["excluded"] and m["kind"] == "image"
        ]
        split = split_data(p, media)
        check(not split["errors"], " ".join(split["errors"]))
        snap = dict(project=p, media=media, parts=split["parts"])
        architecture = config.architecture or BUILTIN_ARCHITECTURES[p["mode"]]
        classification = p["mode"] == "classification"
        check(
            architecture in (*CLASSIFIERS, "custom_cnn")
            if classification
            else architecture in (*DETECTORS, "custom_detector"),
            "Choose an architecture for this task.",
        )
        reusing = config.parent_run is not None or config.bundle_id is not None
        check(
            not config.random_init
            or (
                architecture in ("resnet18", *CUSTOM_ARCHITECTURES, *DETECTORS)
                and not reusing
                and config.weights_sha256 is None
            ),
            "Select a supported architecture and start a new run without source weights for random initialization.",
        )
        check(
            config.definition is None or architecture in CUSTOM_ARCHITECTURES,
            "Choose a custom architecture to use a block definition.",
        )
        definition = config.definition
        check(
            sum(
                x is not None
                for x in (config.weights_sha256, config.bundle_id, config.parent_run)
            )
            <= 1,
            "Choose one source of starting weights.",
        )
        threshold = 0.5
        if config.parent_run is not None:
            parent = get(con, "runs", config.parent_run)
            check(
                parent["project"] == key
                and parent["best"] is not None
                and parent["status"] not in ACTIVE,
                "Choose a completed checkpoint in this project.",
            )
            check(
                parent.get("architecture", BUILTIN_ARCHITECTURES[p["mode"]])
                == architecture,
                "Select the architecture of the source run.",
            )
            if not classification:
                threshold = read_file(RUNS / parent["id"] / "val.json")["threshold"]
            source_classes = snapshot_classes(
                parent["id"], p.get("template") == "legacy-bearing"
            )
            if architecture in CUSTOM_ARCHITECTURES:
                definition = read_file(RUNS / parent["id"] / "snapshot.json")[
                    "definition"
                ]
            check(
                (RUNS / parent["id"] / "best.pt").is_file(),
                "The source checkpoint is missing.",
            )
        if config.bundle_id is not None:
            row = con.execute(
                "select data from bundles where id=? and project=?",
                (config.bundle_id, key),
            ).fetchone()
            check(row is not None, "Select a ZIP imported into this project.")
            bundle = json.loads(row["data"])
            check(
                bundle["architecture"] == architecture,
                "Select the architecture of the imported ZIP.",
            )
            if not classification:
                threshold = bundle["threshold"]
            source_classes = bundle["classes"]
            if architecture in CUSTOM_ARCHITECTURES:
                definition = bundle["definition"]
            check(
                (WEIGHTS / key / (bundle["id"] + ".pt")).is_file(),
                "The imported checkpoint is missing.",
            )
        if config.parent_run is not None or config.bundle_id is not None:
            check(
                source_classes == p["classes"] or config.replace_head,
                "Class names or their order differ. Choose a new output layer.",
            )
            snap["source_classes"] = source_classes
        if config.weights_sha256 is not None:
            source = con.execute(
                "select filename,sha256,architecture from imported_weights where project=? and sha256=?",
                (key, config.weights_sha256),
            ).fetchone()
            check(source is not None, "Select weights imported into this project.")
            check(
                source["architecture"] == architecture,
                "The selected weights do not match this architecture.",
            )
            check(
                (WEIGHTS / key / (source["sha256"] + ".pth")).is_file(),
                "The project copy is missing. Import the weights file again.",
            )
            snap["source_weights"] = {k: source[k] for k in ("filename", "sha256")}
        version = dataset_version(p, media, split["parts"])
        revision = None
        if architecture in CUSTOM_ARCHITECTURES:
            check(
                config.definition is None or config.definition == definition,
                "The selected checkpoint uses a different architecture revision.",
            )
            if definition is None:
                definition = p.get(
                    "custom_architecture",
                    SMALL_CNN if classification else SMALL_DETECTOR,
                )
            revision = inspect_network(definition, len(p["classes"]), p["mode"])[
                "revision"
            ]
            snap.update(definition=definition, architecture_revision=revision)
        r = dict(
            id=uid(),
            project=key,
            created=now(),
            version=version,
            architecture=architecture,
            architecture_revision=revision,
            classes=p["classes"],
            source_weights=snap.get("source_weights"),
            status="training",
            history=[],
            config=config.model_dump(),
            threshold=threshold,
            locked=False,
            stage="train",
            best=None,
        )
        folder = RUNS / r["id"]
        folder.mkdir()
        write_file(folder / "snapshot.json", snap)
        con.execute("insert into runs values(?,?,?)", (r["id"], key, dump(r)))
        return launch(con, r, "train")


class Threshold(BaseModel):
    threshold: float = Field(default=0.5, ge=0, le=1)


@app.post("/api/runs/{key}/{action}")
def action(key: str, action: Literal["stop", "validate", "export"], cfg: Threshold):
    with db() as con:
        con.execute("begin immediate")
        r = live_run(con, get(con, "runs", key))
        if action == "stop":
            check(r["status"] == "training", "Training has already finished.")
            (RUNS / key / "stop").touch()
            return {"stopping": True}
        idle(con)
        check((RUNS / key / "best.pt").exists(), "Train a model first.")
        check(
            not r["locked"]
            or (
                action == "export"
                and r["status"] == "failed"
                and cfg.threshold == r["threshold"]
            ),
            "Test evaluation settings are locked.",
        )
        if action == "export":
            validation = RUNS / key / "val.json"
            check(
                validation.exists()
                and cfg.threshold == read_file(validation)["threshold"],
                "Validate the selected threshold first.",
            )
            r["locked"] = True
        r.update(
            threshold=cfg.threshold,
            status="validating" if action == "validate" else "exporting",
            stage=action,
        )
        return launch(con, r, action)


@app.get("/api/runs/{key}/results/{part}")
def results(key: str, part: Literal["val", "test"]):
    with db() as con:
        run = get(con, "runs", key)
        project = get(con, "projects", run["project"])
    path = RUNS / key / (part + ".json")
    if not path.exists():
        raise KeyError(key)
    result = read_file(path)
    # Runs predating architecture metadata used exactly one architecture per task.
    result["architecture"] = run.get(
        "architecture", BUILTIN_ARCHITECTURES[result["mode"]]
    )
    result["source_weights"] = run.get("source_weights")
    result["architecture_revision"] = run.get("architecture_revision")
    if run.get("architecture") in CUSTOM_ARCHITECTURES:
        result["definition"] = read_file(path.parent / "snapshot.json")["definition"]
    if project.get("template") == "legacy-bearing":
        translate_snapshot(read_file(path.parent / "snapshot.json"), result)
    from .metrics import correct_frames, explain

    result["explanation"] = explain(result)
    other = "test" if part == "val" else "val"
    other_path = path.with_name(other + ".json")
    history = run["history"]
    selected_epoch = run.get("selected_epoch")
    if selected_epoch is None:
        # Older runs kept the first checkpoint to reach the best validation score.
        selected_epoch = next(
            (e["epoch"] for e in history if e["score"] == run["best"]), None
        )
    result["training_summary"] = {
        "completed_epochs": len(history),
        "selected_epoch": selected_epoch,
        part: correct_frames(result),
        other: correct_frames(read_file(other_path)) if other_path.exists() else None,
    }
    return result


@app.get("/api/projects/{key}/compare-detections")
def compare_detections(key: str, left: str, right: str):
    from .metrics import threshold_detection_rows

    with db() as con:
        project = get(con, "projects", key)
        runs = [get(con, "runs", run_id) for run_id in (left, right)]
    check(
        project["mode"] == "detection" and left != right,
        "Choose two detector experiments.",
    )
    check(
        all(
            r["project"] == key and r["best"] is not None and r["status"] not in ACTIVE
            for r in runs
        ),
        "Choose two finished experiments from this project.",
    )
    check(
        runs[0]["version"] == runs[1]["version"],
        "Choose experiments trained on the same dataset version.",
    )
    pair = [read_file(RUNS / r["id"] / "val.json") for r in runs]
    check(
        pair[0]["classes"] == pair[1]["classes"]
        and {row["id"] for row in pair[0]["rows"]}
        == {row["id"] for row in pair[1]["rows"]},
        "The saved validation images or classes differ.",
    )
    # Older validation files only contain boxes above their original threshold.
    threshold = max(result["threshold"] for result in pair)
    comparison = []
    for result in pair:
        if threshold != result["threshold"]:
            threshold_detection_rows(result["rows"], result["classes"], threshold)
        comparison.append(
            dict(
                rows=result["rows"],
                classes=result["classes"],
                threshold=threshold,
                summary={k: result["summary"][k] for k in ("map", "latency")},
                size=result["size"],
                device=result["device"],
            )
        )
    return comparison


@app.get("/api/runs/{key}/download")
def download(key: str):
    with db() as con:
        r = get(con, "runs", key)
        project = get(con, "projects", r["project"])
    check(r["status"] == "exported", "The export has not been verified yet.")
    folder = RUNS / key
    path = folder / "model.zip"
    if "lang='ru'" in (folder / "report.html").read_text(encoding="utf8")[:100]:
        from .export import english_archive

        path = english_archive(
            folder, r["parity"], project.get("template") == "legacy-bearing"
        )
    return FileResponse(path, filename=f"ModelFabric-{key[:8]}.zip")


@app.post("/api/runs/{key}/preview/image")
def try_image(key: str, image: UploadFile = File(...)):
    with db() as con:
        run = get(con, "runs", key)
        project = get(con, "projects", run["project"])
    folder = RUNS / key
    check(
        run["best"] is not None and run["status"] not in ACTIVE,
        "Wait for the experiment to finish.",
    )
    snap = read_file(folder / "snapshot.json")
    if project.get("template") == "legacy-bearing":
        translate_snapshot(snap)
    from .learning import preview_image

    return preview_image(
        folder / "best.pt",
        run.get("architecture", BUILTIN_ARCHITECTURES[snap["project"]["mode"]]),
        snap["project"],
        read_file(folder / "val.json")["threshold"],
        image.file,
        snap.get("definition"),
    )


if Path("dist").is_dir():
    app.mount("/", StaticFiles(directory="dist", html=True), name="ui")

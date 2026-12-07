"""CSV datasets, reproducible splits and local tabular model packages."""

import csv
import hashlib
import io
import json
import math
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, File, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .architectures import inspect_network, build_layers
from .media import check
from .store import ROOT, RUNS, db, dump, get, read_file, uid, update_run, write_file
from .table_predict import predict_batch, predict_row

router = APIRouter(prefix="/api")
PARTS = ("train", "val", "test")
DENSE_TEMPLATE = {
    "version": 1,
    "blocks": [
        {"type": "Dense", "units": 16},
        {"type": "ReLU"},
        {"type": "Dense", "units": "classes"},
    ],
}


class Columns(BaseModel):
    target: str
    features: list[str]
    group: str | None = None
    task: Literal["classification", "regression"] = "classification"
    unit: str = ""


class Setup(BaseModel):
    revision: int
    columns: Columns


class TrainTable(BaseModel):
    revision: int
    algorithm: Literal[
        "majority", "logistic", "linear", "dense", "wsp", "wsp_tuned", "random_tuned"
    ]
    definition: dict | None = None
    candidate: str | None = None
    source_run: str | None = None
    epochs: int = Field(default=20, ge=1, le=500)


def project_table(con, project):
    p = get(con, "projects", project)
    check(p["mode"] == "tabular", "Choose a tabular project.")
    row = con.execute(
        "select data from tabular_datasets where project=?", (project,)
    ).fetchone()
    return json.loads(row[0]) if row else None


def parse_csv(raw):
    try:
        stream = io.StringIO(raw.decode("utf-8-sig"), newline="")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"Invalid UTF-8 at byte {exc.start + 1}. Save the CSV as UTF-8."
        ) from None
    rows = []
    lines = []
    reader = csv.reader(stream, strict=True)
    try:
        headers = [s.strip() for s in next(reader, [])]
        check(headers and all(headers), "CSV row 1 needs a name for each column.")
        check(
            len(headers) == len(set(headers)),
            "CSV row 1 contains duplicate column names.",
        )
        while True:
            start = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if not row:
                continue
            check(
                len(row) == len(headers),
                f"CSV row {start}: expected {len(headers)} fields, found {len(row)}.",
            )
            lines.append(start)
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"CSV row {max(1, reader.line_num)}: {exc}.") from None
    check(rows, "The CSV contains headers but no data rows.")
    return headers, lines, rows


def numeric(value):
    try:
        return math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def describe(raw, filename):
    headers, lines, rows = parse_csv(raw)
    return dict(
        filename=filename,
        sha256=hashlib.sha256(raw).hexdigest(),
        headers=headers,
        count=len(rows),
        sample=[dict(line=n, values=r) for n, r in zip(lines[:8], rows[:8])],
        numeric=[h for i, h in enumerate(headers) if all(numeric(r[i]) for r in rows)],
    )


def csv_path(digest):
    return ROOT / "tables" / (digest + ".csv")


def store_csv(raw, digest):
    path = csv_path(digest)
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        temp = path.with_name(uid() + ".tmp")
        try:
            temp.write_bytes(raw)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


@router.post("/projects/{project}/table/preview")
def preview_csv(project: str, file: UploadFile = File(...)):
    with db() as con:
        project_table(con, project)
    return describe(file.file.read(), file.filename or "data.csv")


@router.post("/projects/{project}/table/import")
def import_csv(project: str, revision: int, file: UploadFile = File(...)):
    raw = file.file.read()
    data = describe(raw, file.filename or "data.csv")
    with db() as con:
        con.execute("begin immediate")
        old = project_table(con, project)
        check(
            revision == (old["revision"] if old else 0),
            "The dataset changed. Reopen the project.",
        )
        if old and old["sha256"] == data["sha256"]:
            return old
        store_csv(raw, data["sha256"])
        data.update(revision=revision + 1, columns=None, split=None)
        con.execute(
            "insert or replace into tabular_datasets values(?,?)", (project, dump(data))
        )
    return data


def split_rows(keys):
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[k].append(i)
    check(
        len(groups) >= 3,
        "Use at least three independent groups or rows for training, validation and test.",
    )
    ordered = sorted(
        groups,
        key=lambda k: (-len(groups[k]), hashlib.sha256(("42/" + k).encode()).digest()),
    )
    parts = {k: [] for k in PARTS}
    goals = dict(zip(PARTS, [len(keys) * f for f in (0.7, 0.15, 0.15)]))
    for i, k in enumerate(ordered):
        members = groups[k]
        empty = [p for p in PARTS if not parts[p]]
        choices = empty if len(ordered) - i == len(empty) else PARTS

        def cost(p):
            before = len(parts[p]) - goals[p]
            return ((before + len(members)) ** 2 - before**2) / goals[p]

        parts[min(choices, key=cost)].extend(members)
    return {k: sorted(v) for k, v in parts.items()}


def matrix(data, columns):
    headers, lines, rows = parse_csv(csv_path(data["sha256"]).read_bytes())
    names = columns.features
    check(
        names and len(names) == len(set(names)),
        "Choose one or more distinct numeric features.",
    )
    check(
        columns.target in headers and all(n in headers for n in names),
        "Choose columns from this CSV.",
    )
    check(columns.target not in names, "The target cannot be an input feature.")
    check(
        columns.group is None
        or (columns.group in headers and columns.group not in [*names, columns.target]),
        "Use a separate column for grouping.",
    )
    features = [headers.index(n) for n in names]
    target = headers.index(columns.target)
    group = headers.index(columns.group) if columns.group is not None else None
    x = []
    y = []
    keys = []
    for line, row in zip(lines, rows):
        for i in features + ([target] if columns.task == "regression" else []):
            check(
                numeric(row[i]), f"CSV row {line}: {headers[i]} needs a finite number."
            )
        label = row[target].strip()
        check(bool(label), f"CSV row {line}: the target is empty.")
        key = row[group].strip() if group is not None else str(line)
        check(bool(key), f"CSV row {line}: the group is empty.")
        x.append([float(row[i]) for i in features])
        y.append(float(label) if columns.task == "regression" else label)
        keys.append(key)
    return np.asarray(x, dtype=float), y, lines, keys


def prepare(data, columns):
    x, y, lines, keys = matrix(data, columns)
    parts = split_rows(keys)
    train = x[parts["train"]]
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    check(
        np.isfinite(mean).all() and np.isfinite(scale).all(),
        "Feature values exceed the supported numeric range.",
    )
    scale[scale == 0] = 1
    classes = (
        sorted({y[i] for i in parts["train"]})
        if columns.task == "classification"
        else []
    )
    summary = dict(
        counts={k: len(v) for k, v in parts.items()},
        groups=len(set(keys)),
        mean=mean.tolist(),
        scale=scale.tolist(),
        classes=classes,
    )
    return x, y, lines, parts, summary


@router.put("/projects/{project}/table/columns")
def choose_columns(project: str, body: Setup):
    with db() as con:
        data = project_table(con, project)
    check(
        data is not None and data["revision"] == body.revision,
        "The dataset changed. Reopen the project.",
    )
    selection = body.columns.model_dump()
    if data["columns"] == selection:
        return data
    *_, summary = prepare(data, body.columns)
    data.update(columns=selection, revision=body.revision + 1, split=summary)
    with db() as con:
        con.execute("begin immediate")
        check(
            project_table(con, project)["revision"] == body.revision,
            "The dataset changed. Reopen the project.",
        )
        con.execute(
            "update tabular_datasets set data=? where project=?", (dump(data), project)
        )
    return data


def inspect_table(definition, data):
    check(
        data and data["columns"] and len(data["split"]["classes"]) >= 2,
        "Save classification columns with at least two training classes.",
    )
    return inspect_network(
        definition,
        len(data["split"]["classes"]),
        "tabular",
        len(data["columns"]["features"]),
    )


def fit_table(key):
    started = time.perf_counter()
    folder = RUNS / key
    snap = read_file(folder / "snapshot.json")
    data = snap["table"]
    algorithm = snap["algorithm"]
    columns = Columns(**data["columns"])
    x, y, _, parts, summary = prepare(data, columns)
    snap["parts"] = parts
    write_file(folder / "snapshot.json", snap)
    train = parts["train"]
    classes = summary["classes"]
    model = dict(
        format="ModelFabric tabular 1",
        algorithm=algorithm,
        features=columns.features,
        target=columns.target,
        task=columns.task,
        unit=columns.unit,
        classes=classes,
        mean=summary["mean"],
        scale=summary["scale"],
        layers=[],
    )
    z = (x[train] - np.array(model["mean"])) / model["scale"]
    check(
        np.isfinite(z).all(),
        "The normalized values exceed the supported numeric range.",
    )
    steps = 0
    if algorithm in ("wsp", "wsp_tuned", "random_tuned"):
        from .programs import fit_program, verify_onnx

        if classes:
            from collections import Counter

            counts = Counter(y[i] for i in train)
            model["majority"] = max(classes, key=counts.get)
        steps = fit_program(
            model, snap["definition"], x, y, train, algorithm, folder, snap["epochs"]
        )
        model["origin"] = snap["origin"]
        if snap.get("encoder"):
            model["encoder"] = snap["encoder"]
        (folder / "model.onnx").write_bytes(verify_onnx(model, x[parts["val"]][:128]))
    elif algorithm == "linear":
        design = np.column_stack([z, np.ones(len(z))])
        coef = np.linalg.lstsq(design, np.array(y)[train], rcond=None)[0]
        model["layers"] = [
            dict(type="Dense", weights=coef[:-1, None].tolist(), bias=[float(coef[-1])])
        ]
    else:
        indices = {c: i for i, c in enumerate(classes)}
        labels = np.array([indices[y[i]] for i in train])
        model["majority"] = classes[int(np.bincount(labels).argmax())]
        if algorithm in ("dense", "logistic"):
            import torch
            from torch import nn

            torch.manual_seed(42)
            torch.set_num_threads(min(4, torch.get_num_threads()))
            if algorithm == "dense":
                spec = snap["definition"]
                net = build_layers(spec, inspect_table(spec, data))
            else:
                net = nn.Sequential(nn.Linear(z.shape[1], len(classes)))
            net = net.double()
            values = torch.from_numpy(z)
            targets = torch.from_numpy(labels.astype(np.int64))
            opt = torch.optim.Adam(net.parameters(), lr=0.03)
            for _ in range(160):
                if (folder / "stop").exists():
                    raise InterruptedError()
                # Bound activation memory on larger CSVs.
                for batch in torch.randperm(len(values)).split(256):
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(
                        net(values[batch]), targets[batch]
                    )
                    loss.backward()
                    opt.step()
                    steps += 1
            for layer in net:
                if isinstance(layer, nn.Linear):
                    model["layers"].append(
                        dict(
                            type="Dense",
                            weights=layer.weight.detach().numpy().T.tolist(),
                            bias=layer.bias.detach().tolist(),
                        )
                    )
                else:
                    model["layers"].append(dict(type="ReLU"))
    if (folder / "stop").exists():
        raise InterruptedError()
    write_file(folder / "table-model.json", model)
    update_run(
        key,
        status="ready",
        device="CPU",
        optimizer_steps=steps,
        elapsed_seconds=time.perf_counter() - started,
    )


def loaded(key):
    with db() as con:
        r = get(con, "runs", key)
    check(
        r.get("stage") == "table" and r["status"] == "ready",
        "Choose a completed tabular run.",
    )
    folder = RUNS / key
    return read_file(folder / "table-model.json"), read_file(folder / "snapshot.json")


@router.post("/table-runs/{key}/predict")
def try_row(key: str, row: dict):
    model, _ = loaded(key)
    return {"prediction": predict_row(model, row)}


def scores(model, truth, predictions):
    if model["task"] == "regression":
        error = float(np.mean(np.abs(np.array(predictions) - truth)))
        check(
            math.isfinite(error),
            "The absolute error exceeds the supported numeric range.",
        )
        return {"mae": error}
    return dict(
        correct=sum(t == p for t, p in zip(truth, predictions, strict=True)),
        baseline=truth.count(model["majority"]),
    )


@router.get("/table-runs/{key}/results")
def results(key: str, part: Literal["val", "test"] = "val", compare: str = ""):
    model, snap = loaded(key)
    data = snap["table"]
    x, y, lines, _ = matrix(data, Columns(**data["columns"]))
    ids = snap["parts"][part]
    predictions = predict_batch(model, x[ids])
    other = None
    comparison_metrics = None
    truth = [y[i] for i in ids]
    if compare:
        comparison, previous = loaded(compare)
        check(
            previous["project"]["id"] == snap["project"]["id"]
            and previous["version"] == snap["version"]
            and previous["parts"] == snap["parts"],
            "Compare runs on the same data and columns.",
        )
        other = predict_batch(comparison, x[ids])
        comparison_metrics = scores(comparison, truth, other)
    rows = [
        dict(
            line=lines[i],
            values=x[i].tolist(),
            truth=y[i],
            predicted=predictions[j],
            other=other[j] if other is not None else None,
        )
        for j, i in enumerate(ids)
    ]
    return dict(
        rows=rows,
        metrics=scores(model, truth, predictions),
        comparison=comparison_metrics,
        features=model["features"],
        target=model["target"],
        unit=model["unit"],
        task=model["task"],
        filename=data["filename"],
        origin=model.get("origin"),
        encoder=model.get("encoder"),
        program=snap.get("definition") if "origin" in model else None,
        epochs=snap.get("epochs")
        if model["algorithm"] in ("wsp_tuned", "random_tuned")
        else None,
        part=part,
    )


@router.get("/table-runs/{key}/benchmark")
def benchmark(key: str, part: Literal["val", "test"] = "val"):
    _, snap = loaded(key)
    data = snap["table"]
    x, y, lines, _ = matrix(data, Columns(**data["columns"]))
    ids = snap["parts"][part]
    truth = [y[i] for i in ids]
    with db() as con:
        runs = con.execute(
            "select data from runs where project=? and json_extract(data,'$.version')=? and json_extract(data,'$.status')='ready' and json_extract(data,'$.stage')='table' order by rowid",
            (snap["project"]["id"], snap["version"]),
        ).fetchall()
    entries = []
    for record in runs:
        run = json.loads(record[0])
        model, saved = loaded(run["id"])
        if saved["parts"] != snap["parts"]:
            continue
        predictions = predict_batch(model, x[ids])
        errors = [
            dict(line=lines[i], actual=t, prediction=p)
            for i, t, p in zip(ids, truth, predictions)
            if t != p
        ]
        if model["task"] == "regression":
            errors.sort(key=lambda e: abs(e["actual"] - e["prediction"]), reverse=True)
        entries.append(
            dict(
                id=run["id"],
                algorithm=model["algorithm"],
                metrics=scores(model, truth, predictions),
                steps=run.get("optimizer_steps"),
                seconds=run.get("elapsed_seconds"),
                origin=model.get("origin"),
                errors=errors[:3],
            )
        )
    return dict(rows=len(ids), entries=entries)


@router.get("/table-runs/{key}/export")
def export_table(key: str):
    model, snap = loaded(key)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        if "origin" in model:
            z.write(RUNS / key / "model.onnx", "model.onnx")
            z.writestr("program.json", dump(snap["definition"]))
            z.writestr("origin.json", dump(model["origin"]))
            z.writestr(
                "ONNX.txt",
                (
                    "Input: float64 grayscale [batch,1,32,32] in [0,1]. Resize to 32x32 using PIL bilinear."
                    if model.get("encoder")
                    else "Input: float64 [batch,features], raw numbers in model.json feature order."
                )
                + " Output: raw scores in class order (first maximum wins), or one regression value.",
            )
        z.writestr("model.json", dump(model))
        z.write(Path(__file__).with_name("table_predict.py"), "predict.py")
        z.writestr(
            "README.txt",
            "Install NumPy. Run python predict.py and pass one JSON object on standard input.\nFeatures in training order: "
            + ", ".join(model["features"])
            + "\nRun: "
            + key
            + "\nDataset version: "
            + snap["version"]
            + "\n",
        )
    return Response(
        archive.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="table-{key}.zip"'},
    )

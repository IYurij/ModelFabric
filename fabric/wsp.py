"""Reviewable, bounded local proposals and one-example model interventions."""

import http.client
import json
import time
import numpy as np
from fastapi import APIRouter, File, UploadFile
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from . import programs, stripes, tabular
from .store import db, dump, get, now, uid
from .media import check
from .table_predict import forward, row_values, stripe_values

router = APIRouter(prefix="/api")


def current(project, revision):
    with db() as con:
        data = tabular.project_table(con, project)
    check(
        data and data["columns"] and data["revision"] == revision,
        "Save the current data and columns first.",
    )
    return data


@router.get("/projects/{project}/wsp/template")
def template(project: str, revision: int):
    return programs.template(current(project, revision))


def inspect_values(model, row, disabled):
    values = [row_values(model, row)]
    responses = {}
    scores = forward(model, values, responses=responses)[0]
    check(
        not disabled or disabled in responses, "Choose a named feature from this model."
    )

    def output(scores):
        return dict(
            prediction=model["classes"][int(scores.argmax())]
            if model["classes"]
            else float(scores[0]),
            scores=scores.tolist(),
        )

    return dict(
        outputs=model["classes"] or [model["target"]],
        responses=responses,
        original=output(scores),
        modified=output(forward(model, values, disabled)[0]) if disabled else None,
    )


@router.post("/table-runs/{key}/inspect")
def inspect(key: str, row: dict, disabled: str = ""):
    model, _ = tabular.loaded(key)
    check("origin" in model, "Choose a programmed experiment.")
    return inspect_values(model, row, disabled)


@router.get("/table-runs/{key}/stripe")
def stripe(key: str, line: int, disabled: str = ""):
    model, _ = tabular.loaded(key)
    check(
        model.get("encoder") == "stripes-v1" and 2 <= line < stripes.COUNT + 2,
        "Choose a stripe image from this experiment.",
    )
    item = stripes.preview(line - 2)
    return {
        **item,
        **inspect_values(model, dict(zip(model["features"], item["values"])), disabled),
    }


@router.post("/table-runs/{key}/stripe")
def upload_stripe(key: str, file: UploadFile = File(...), disabled: str = ""):
    model, _ = tabular.loaded(key)
    check(
        model.get("encoder") == "stripes-v1", "Choose a directional-filter experiment."
    )
    try:
        with Image.open(file.file) as img:
            check(
                img.width * img.height <= 32_000_000,
                "Choose an image under 32 megapixels.",
            )
            raw = (
                np.asarray(
                    img.convert("L").resize((32, 32), Image.Resampling.BILINEAR),
                    dtype=float,
                )
                / 255
            )
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise ValueError("Choose a readable image.") from None
    return inspect_values(
        model, dict(zip(model["features"], stripe_values(raw))), disabled
    )


def local_request(path, body=None):
    conn = http.client.HTTPConnection(
        "127.0.0.1", 11434, timeout=240 if path == "chat" else 8
    )
    try:
        conn.request(
            "GET" if body is None else "POST",
            "/api/" + path,
            None if body is None else dump(body).encode(),
            {"Content-Type": "application/json"},
        )
        response = conn.getresponse()
        raw = response.read(2_000_001)
        check(len(raw) <= 2_000_000, "Ollama returned too much data.")
        value = json.loads(raw)
        check(
            response.status == 200,
            "Ollama: " + str(value.get("error", "request failed"))[:300],
        )
        return value
    except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
        raise ValueError(
            "Could not read a response from local Ollama at 127.0.0.1:11434. "
            + str(exc)
        ) from None
    finally:
        conn.close()


@router.get("/wsp/local-models")
def models():
    return [
        m["name"]
        for m in local_request("tags").get("models", [])
        if not m.get("remote_model") and not m["name"].endswith(":cloud")
    ]


def propose(model, prompt):
    check(model in models(), "Choose an installed local Ollama model.")
    info = local_request("show", {"model": model})
    check(
        not (info.get("remote_model") or info.get("remote_host")),
        "Choose local weights for the proposal.",
    )
    number = {"type": "number"}

    def array(items):
        return {"type": "array", "items": items}

    layer = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["Dense", "ReLU"]},
            "weights": array(array(number)),
            "bias": array(number),
            "names": array({"type": "string"}),
        },
        "required": ["type"],
        "additionalProperties": False,
    }
    schema = {
        "type": "object",
        "properties": {"layers": array(layer)},
        "required": ["layers"],
        "additionalProperties": False,
    }
    reply = local_request(
        "chat",
        dict(
            model=model,
            stream=False,
            think=False,
            format=schema,
            options=dict(temperature=0, num_predict=2048),
            messages=[
                dict(
                    role="system",
                    content="Program a small neural network from the supplied data. Return a JSON object with layers only. Dense weights are input by output; add one bias for each output. Optional unique names describe outputs. ReLU has only type. Inputs use raw units. Prefer compact, hand-checkable weights. The first maximum score chooses the class. Fit the supplied training examples; use validation feedback on revision.",
                ),
                dict(role="user", content=dump(prompt)),
            ],
        ),
    )
    try:
        return json.loads(reply["message"]["content"])
    except (KeyError, TypeError, json.JSONDecodeError):
        if reply.get("done_reason") == "length":
            raise ValueError(
                "The response reached the generation limit. Use a smaller weight program on the next attempt."
            ) from None
        raise ValueError("Ollama did not return a complete weight program.") from None


class Start(BaseModel):
    revision: int
    model: str = Field(min_length=1, max_length=160)
    budget: int = Field(default=3, ge=1, le=3)


def save_session(con, s):
    con.execute("update wsp_sessions set data=? where id=?", (dump(s), s["id"]))


@router.post("/projects/{project}/wsp/sessions")
def start(project: str, body: Start):
    data = current(project, body.revision)
    programs.template(data)
    s = dict(
        id=uid(),
        project=project,
        revision=body.revision,
        model=body.model,
        budget=body.budget,
        candidates=[],
        created=now(),
    )
    with db() as con:
        con.execute(
            "insert into wsp_sessions values(?,?,?)", (s["id"], project, dump(s))
        )
    return s


@router.get("/projects/{project}/wsp/sessions")
def sessions(project: str, revision: int):
    with db() as con:
        tabular.project_table(con, project)
        saved = [
            json.loads(row[0])
            for row in con.execute(
                "select data from wsp_sessions where project=? and json_extract(data,'$.revision')=? order by rowid desc",
                (project, revision),
            )
        ]
        for session in saved:
            expire_requests(session)
        return saved


def expire_requests(session):
    for candidate in session["candidates"]:
        if (
            candidate["status"] == "generating"
            and time.time() - candidate["started"] >= 300
        ):
            candidate.update(
                status="failed", error="The earlier request was interrupted."
            )


def prompt_for(data, x, y, parts, previous):
    cols = data["columns"]

    def examples(indices):
        return [dict(inputs=x[i].tolist(), target=y[i]) for i in indices]

    # Sample across the whole training split even when the CSV is class-sorted.
    train = parts["train"]
    indices = [
        train[i] for i in np.linspace(0, len(train) - 1, min(16, len(train)), dtype=int)
    ]
    m = len(data["split"]["classes"]) or 1
    shape_example = {
        "layers": [programs.dense([[0] * m for _ in cols["features"]], [0] * m)]
    }
    prompt = dict(
        input_order=cols["features"],
        task=cols["task"],
        output_order=data["split"]["classes"],
        target=cols["target"],
        training=examples(indices),
        shape_example=shape_example,
    )
    if previous:
        prompt.update(
            previous_program=previous["program"],
            validation_errors=previous["examples"],
            validation_score=previous["quality"],
        )
    return prompt


def changes(before, after):
    def leaves(node, path=""):
        if isinstance(node, dict):
            for k, v in node.items():
                yield from leaves(v, f"{path}.{k}" if path else k)
        elif isinstance(node, list):
            for i, v in enumerate(node):
                yield from leaves(v, f"{path}[{i}]")
        else:
            yield path, node

    a, b = dict(leaves(before)), dict(leaves(after))
    return [
        dict(path=k, before=a.get(k), after=b.get(k))
        for k in sorted(a.keys() | b.keys())
        if a.get(k) != b.get(k)
    ]


def assess(spec, data, x, y, lines, parts):
    cols = data["columns"]
    ids = parts["val"]
    classes = data["split"]["classes"]
    scores = forward(
        dict(
            layers=spec["layers"],
            features=cols["features"],
            mean=[0] * x.shape[1],
            scale=[1] * x.shape[1],
        ),
        x[ids],
    )
    predictions = (
        [classes[i] for i in scores.argmax(1)] if classes else scores[:, 0].tolist()
    )
    errors = [
        dict(line=lines[i], inputs=x[i].tolist(), target=y[i], predicted=p)
        for i, p in zip(ids, predictions)
        if y[i] != p
    ]
    if not classes:
        errors.sort(key=lambda r: abs(r["predicted"] - r["target"]), reverse=True)
    quality = (
        {"correct": len(ids) - len(errors)}
        if classes
        else {"mae": float(np.mean([abs(y[i] - p) for i, p in zip(ids, predictions)]))}
    )
    return dict(
        quality={**quality, "rows": len(ids)},
        errors=[r["line"] for r in errors],
        examples=errors[:8],
    )


@router.post("/wsp/sessions/{key}/next")
def next_candidate(key: str):
    with db() as con:
        con.execute("begin immediate")
        s = get(con, "wsp_sessions", key)
        candidates = s["candidates"]
        expire_requests(s)
        check(len(candidates) < s["budget"], "Candidate budget exhausted.")
        check(
            not any(c["status"] == "generating" for c in candidates),
            "A proposal is already running.",
        )
        index = len(candidates)
        candidate = dict(number=index + 1, status="generating", started=time.time())
        candidates.append(candidate)
        save_session(con, s)
    try:
        data = current(s["project"], s["revision"])
        x, y, lines, parts, _ = tabular.prepare(
            data, tabular.Columns(**data["columns"])
        )
        previous = next(
            (c for c in reversed(candidates[:-1]) if c["status"] == "ready"), None
        )
        prompt = prompt_for(data, x, y, parts, previous)
        if index and candidates[index - 1]["status"] == "failed":
            prompt["last_request_error"] = candidates[index - 1]["error"]
        spec = propose(s["model"], prompt)
        parameters = programs.validate(spec, data)
        result = assess(spec, data, x, y, lines, parts)
        old = set(previous["errors"]) if previous else set()
        new = set(result["errors"])
        candidate.update(
            **result,
            program=spec,
            parameters=parameters,
            status="ready",
            parent=previous["number"] if previous else None,
            changes=changes(previous["program"], spec) if previous else [],
            appeared=sorted(new - old) if previous else [],
            resolved=sorted(old - new) if previous else [],
        )
    except Exception as exc:
        candidate.update(status="failed", error=str(exc)[:500])
    candidate["seconds"] = round(time.time() - candidate["started"], 3)
    with db() as con:
        con.execute("begin immediate")
        s = get(con, "wsp_sessions", key)
        if s["candidates"][index]["status"] == "generating":
            s["candidates"][index] = candidate
            save_session(con, s)
    return s


def resolve(con, project, data, config):
    origin = {"method": "User-supplied program"}
    spec = config.definition
    check(
        sum(v is not None for v in (spec, config.candidate, config.source_run)) == 1,
        "Choose one weight program, candidate or saved experiment.",
    )
    if config.candidate:
        session, sep, num = config.candidate.partition(":")
        s = get(con, "wsp_sessions", session)
        check(
            s["project"] == project
            and s["revision"] == data["revision"]
            and sep
            and num in [str(i + 1) for i in range(len(s["candidates"]))],
            "Choose a candidate from this dataset revision.",
        )
        c = s["candidates"][int(num) - 1]
        check(c["status"] == "ready", "Review a validated candidate.")
        spec = c["program"]
        origin = dict(
            method="Local Ollama proposal",
            model=s["model"],
            session=session,
            candidate=c["number"],
            budget=s["budget"],
            proposal_seconds=c["seconds"],
            requests_used=len(s["candidates"]),
            session_seconds=round(
                sum(entry.get("seconds", 0) for entry in s["candidates"]), 3
            ),
        )
    if config.source_run:
        parent = get(con, "runs", config.source_run)
        check(
            parent["project"] == project
            and parent["architecture"] == "wsp"
            and parent["table_revision"] == data["revision"]
            and config.algorithm in ("wsp_tuned", "random_tuned"),
            "Choose a completed programmed run on the current data.",
        )
        model, snap = tabular.loaded(config.source_run)
        spec = snap["definition"]
        origin = dict(
            method="Programmed initialization"
            if config.algorithm == "wsp_tuned"
            else "Random initialization",
            source_run=config.source_run,
            source=model["origin"],
        )
    elif config.algorithm != "wsp":
        raise ValueError("Choose the saved weight program to compare initializations.")
    origin["parameters"] = programs.validate(spec, data)
    return spec, origin

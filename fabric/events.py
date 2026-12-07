"""Local event editor, immutable scenario trials, review and export."""

import base64
import io
import json
import zipfile
from bisect import bisect_right
from typing import Literal
from fastapi import APIRouter, Query, Request
from fastapi.responses import Response
from pydantic import Field
from PIL import Image

from .event_rules import Annotations, Input, Name, Rule, compare, match
from .event_sources import (
    classifier_classes,
    clock,
    crop,
    derive,
    plate_evidence,
    png_frame,
)
from .media import check, image_from
from .store import RUNS, db, dump, get, now, read_file, records, save, uid

router = APIRouter(prefix="/api")


def source_for(con, project, key):
    row = con.execute(
        "select data from media where project=? and id=?", (project, key)
    ).fetchone()
    check(row is not None, "Choose a video from this project.")
    media = json.loads(row[0])
    check(media["kind"] == "video", "Choose a video file.")
    return media


def analysis_for(con, source, key):
    if not key:
        return None
    job = get(con, "video_analyses", key)
    check(
        job["source"] == source
        and job["mode"] == "detection"
        and job["status"] == "completed",
        "Choose a completed detector analysis of this clip.",
    )
    return job


def notes_for(con, scenario, source, analysis):
    row = con.execute(
        "select version,data from event_notes where scenario=? and source=? and analysis=?",
        (scenario, source, analysis),
    ).fetchone()
    if row is None and analysis:
        original = con.execute(
            "select version,data from event_notes where scenario=? and source=? and analysis=''",
            (scenario, source),
        ).fetchone()
        if original:
            return dict(version=-original[0], **json.loads(original[1]))
    return (
        dict(version=row[0], **json.loads(row[1]))
        if row
        else dict(version=0, **Annotations().model_dump())
    )


def recording_for(con, project, m):
    row = con.execute(
        "select recording from event_recordings where project=? and file=?",
        (project, m["group"]),
    ).fetchone()
    name = row[0] if row else m["group"]
    split = con.execute(
        "select split from recording_splits where project=? and recording=?",
        (project, name),
    ).fetchone()
    return dict(recording=name, split=split[0] if split else "development")


def training_recordings(con, project, model, cache):
    """Resolve source recordings used to fit or select this local checkpoint."""
    if model not in cache:
        snapshot = read_file(RUNS / model / "snapshot.json")
        used = set(snapshot["parts"].get("train", [])) | set(
            snapshot["parts"].get("val", [])
        )
        sources = {
            m.get("event_source") or m.get("source")
            for m in snapshot["media"]
            if m["id"] in used
        }
        groups = set()
        for source in sources - {None}:
            video = get(con, "media", source)
            groups.add(recording_for(con, project, video)["recording"])
        parent = get(con, "runs", model).get("config", {}).get("parent_run")
        if parent:
            groups.update(training_recordings(con, project, parent, cache))
        cache[model] = groups
    return cache[model]


@router.get("/projects/{project}/events")
def workspace(project: str):
    with db() as con:
        get(con, "projects", project)
        jobs = [
            json.loads(r[0])
            for r in con.execute(
                "select a.data from video_analyses a join runs r on r.id=a.run where r.project=? and json_extract(a.data,'$.mode')='detection' and json_extract(a.data,'$.status')='completed' order by a.rowid desc",
                (project,),
            )
        ]
        classifiers = []
        for r in con.execute(
            """select r.id,p.id,json_extract(p.data,'$.name'),json_extract(r.data,'$.classes'),json_extract(p.data,'$.template')
            from runs r join projects p on p.id=r.project where json_extract(p.data,'$.mode')='classification'
            and json_extract(r.data,'$.best') is not null and json_extract(r.data,'$.status') not in ('training','exporting','validating') order by r.rowid desc"""
        ):
            if not (RUNS / r[0] / "best.pt").is_file():
                continue
            classes = (
                json.loads(r[3])
                if r[3] and r[4] != "legacy-bearing"
                else classifier_classes(
                    read_file(RUNS / r[0] / "snapshot.json"), r[4] == "legacy-bearing"
                )
            )
            classifiers.append(dict(id=r[0], project=r[1], name=r[2], classes=classes))
        projects = [
            json.loads(r[0])
            for r in con.execute(
                "select data from projects where json_extract(data,'$.mode')='classification'"
            )
        ]
        return dict(
            scenarios=records(con, "scenarios", project),
            analyses=jobs,
            classifiers=classifiers,
            crop_projects=[
                dict(id=p["id"], name=p["name"], classes=p["classes"]) for p in projects
            ],
        )


class Draft(Input):
    rule: Rule
    id: str = ""
    revision: int = Field(0, ge=0)


@router.post("/projects/{project}/scenarios")
def save_rule(project: str, body: Draft):
    rule = body.rule.model_dump()
    with db() as con:
        con.execute("begin immediate")
        p = get(con, "projects", project)
        check(
            all(r["label"] in p["classes"] for r in rule["roles"]),
            "Map each role to a project class.",
        )
        check(
            not rule["plate_label"] or rule["plate_label"] in p["classes"],
            "Choose a project class for plate evidence.",
        )
        if body.id:
            old = get(con, "scenarios", body.id)
            check(
                old["project"] == project and old["revision"] == body.revision,
                "This draft changed. Reopen it before saving.",
            )
            if old["rule"] == rule:
                return old
        item = dict(
            id=body.id or uid(),
            project=project,
            revision=body.revision + 1 if body.id else 1,
            rule=rule,
        )
        if body.id:
            save(con, "scenarios", item)
        else:
            con.execute(
                "insert into scenarios values(?,?,?)", (item["id"], project, dump(item))
            )
        return item


@router.get("/event-clips/{source}/clock")
def clip_clock(source: str):
    with db() as con:
        m = get(con, "media", source)
        check(m["kind"] == "video", "Choose a video.")
    return clock(m["file"])


@router.get("/event-clips/{source}/frame/{number}")
def frame_image(source: str, number: int):
    with db() as con:
        m = get(con, "media", source)
    check(m["kind"] == "video", "Choose a video.")
    return Response(
        png_frame(m["file"], number),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.get("/event-analyses/{analysis}/tracks/{number}")
def frame_tracks(analysis: str, number: int):
    with db() as con:
        j = get(con, "video_analyses", analysis)
        row = con.execute(
            "select data from video_frames where analysis=? and number=?",
            (analysis, number),
        ).fetchone()
    if not row or j["mode"] != "detection":
        return []
    frame = json.loads(row[0])
    return [
        dict(
            track=str(b["track"]),
            label=j["classes"][b["label"]],
            rect=[
                v / (frame["height"] if i % 2 else frame["width"])
                for i, v in enumerate(b["xyxy"])
            ],
        )
        for b in frame["pred"]
    ]


@router.get("/scenarios/{key}/clip/{source}")
def clip_data(key: str, source: str, analysis: str = ""):
    with db() as con:
        scenario = get(con, "scenarios", key)
        m = source_for(con, scenario["project"], source)
        analysis_for(con, source, analysis)
        history = [
            dict(id=r[0], revision=r[1], created=r[2], mode=r[3])
            for r in con.execute(
                """select id,json_extract(data,'$.revision'),json_extract(data,'$.created'),json_extract(data,'$.mode') from event_results where scenario=? and source=? and json_extract(data,'$.analysis')=? order by rowid desc""",
                (key, source, analysis),
            )
        ]
        return dict(
            notes=notes_for(con, key, source, analysis),
            history=history,
            **recording_for(con, scenario["project"], m),
        )


class NotesUpdate(Input):
    version: int
    notes: Annotations


@router.put("/scenarios/{key}/clip/{source}")
def store_notes(key: str, source: str, body: NotesUpdate, analysis: str = ""):
    with db() as con:
        con.execute("begin immediate")
        scenario = get(con, "scenarios", key)
        m = source_for(con, scenario["project"], source)
        analysis_for(con, source, analysis)
        old = notes_for(con, key, source, analysis)
        check(
            old["version"] == body.version,
            "This timeline changed. Reload it before saving.",
        )
        times = clock(m["file"])
        intervals = {}
        signals = {s["id"]: s for s in scenario["rule"]["signals"]}
        role_classes = {r["id"]: r["label"] for r in scenario["rule"]["roles"]}
        labels = {}
        for box in body.notes.boxes:
            check(
                box.label in role_classes.values(),
                "Choose a class used by a scenario role.",
            )
            check(
                labels.setdefault(box.track, box.label) == box.label,
                "One track must keep the same class.",
            )
        for mark in body.notes.marks:
            check(mark.signal in signals, "Save the observation definition first.")
            label = role_classes[signals[mark.signal]["role"]]
            check(
                labels.setdefault(mark.track, label) == label,
                "The observed track belongs to a different class.",
            )
            action = signals[mark.signal]["kind"] == "action"
            check(
                0 <= mark.start <= mark.end <= times["end"] + 1e-6
                and (
                    (
                        mark.start == mark.end
                        and mark.value == "active"
                        and mark.start <= times["times"][-1]
                    )
                    if action
                    else mark.start < mark.end
                ),
                "Check the observation times. States need a nonempty interval.",
            )
            intervals.setdefault((mark.signal, mark.track), []).append(
                (mark.start, mark.end)
            )
        for ranges in intervals.values():
            ordered = sorted(ranges)
            check(
                all(a[1] <= b[0] and a != b for a, b in zip(ordered, ordered[1:])),
                "Observations on one track must not overlap or repeat.",
            )
        check(
            all(b.frame < len(times["times"]) for b in body.notes.boxes),
            "Choose an existing frame.",
        )
        check(
            len({(b.frame, b.track) for b in body.notes.boxes})
            == len(body.notes.boxes),
            "Choose one box per track on each frame.",
        )
        check(
            len({r.id for r in body.notes.references}) == len(body.notes.references)
            and all(
                0 <= r.start <= r.end <= times["end"] + 1e-6
                for r in body.notes.references
            ),
            "Check reference intervals and IDs.",
        )
        data = body.notes.model_dump()
        version = max(0, body.version) + 1
        con.execute(
            "insert or replace into event_notes values(?,?,?,?,?)",
            (key, source, analysis, version, dump(data)),
        )
        return dict(version=version, **data)


class Recording(Input):
    recording: Name
    split: Literal["development", "test"]


@router.put("/projects/{project}/event-clips/{source}/recording")
def assign_recording(project: str, source: str, body: Recording):
    with db() as con:
        con.execute("begin immediate")
        m = source_for(con, project, source)
        con.execute(
            "insert or replace into event_recordings values(?,?,?)",
            (project, m["group"], body.recording),
        )
        con.execute(
            "insert or replace into recording_splits values(?,?,?)",
            (project, body.recording, body.split),
        )
        # Propagate changes to editable crop datasets. Saved model snapshots keep their groups.
        con.execute(
            """update media set data=json_set(data,'$.group',?)
               where json_extract(data,'$.event_source') in
               (select id from media where project=? and json_extract(data,'$.group')=? and json_extract(data,'$.kind')='video')""",
            (body.recording, project, m["group"]),
        )
        return recording_for(con, project, m)


class CropLabel(Input):
    project: Name
    label: Name
    box: tuple[float, float, float, float]
    frame: int = Field(ge=0)
    track: Name


@router.post("/projects/{project}/event-clips/{source}/crop")
def save_crop(project: str, source: str, body: CropLabel):
    with db() as con:
        con.execute("begin immediate")
        m = source_for(con, project, source)
        target = get(con, "projects", body.project)
        group = recording_for(con, project, m)
        check(
            group["split"] != "test",
            "Use a development recording to add training crops.",
        )
        check(
            target["mode"] == "classification" and body.label in target["classes"],
            "Choose a class in the crop training project.",
        )
        x, y, r, b = body.box
        check(0 <= x < r <= 1 and 0 <= y < b <= 1, "Select a participant box.")
        existing = con.execute(
            """select data from media where project=? and json_extract(data,'$.event_source')=?
                                and json_extract(data,'$.event_frame')=? and json_extract(data,'$.event_track')=?""",
            (body.project, source, body.frame, body.track),
        ).fetchall()
        for row in existing:
            item = json.loads(row[0])
            if item.get("event_rect") == list(body.box):
                item.update(label=target["classes"].index(body.label), done=True)
                save(con, "media", item)
                return item
        with Image.open(io.BytesIO(png_frame(m["file"], body.frame))) as image:
            part = crop(
                image,
                (x * image.width, y * image.height, r * image.width, b * image.height),
            )
            buf = io.BytesIO()
            part.save(buf, "PNG")
            buf.seek(0)
        return image_from(
            con,
            body.project,
            buf,
            f"{m['name']} · {body.frame + 1} · {body.track}",
            group=group["recording"],
            event_source=source,
            event_frame=body.frame,
            event_track=body.track,
            event_rect=body.box,
            label=target["classes"].index(body.label),
            done=True,
        )


class Trial(Input):
    source: Name
    analysis: str = ""
    revision: int
    mode: Literal["manual", "connected"]


@router.post("/scenarios/{key}/trials")
def run_trial(key: str, body: Trial):
    with db() as con:
        con.execute("begin")
        s = get(con, "scenarios", key)
        p = s["project"]
        check(s["revision"] == body.revision, "Reload the current scenario revision.")
        m = source_for(con, p, body.source)
        job = analysis_for(con, body.source, body.analysis)
        notes = notes_for(con, key, body.source, body.analysis)
    rule = Rule.model_validate(s["rule"])
    check(rule.steps, "Add an action step before running the scenario.")
    used = {step.action for step in rule.steps} | {
        c.signal for step in rule.steps for c in step.conditions
    }
    signals = [sig for sig in rule.signals if sig.id in used]
    marks = [m for m in notes["marks"] if m["signal"] in used]
    if body.mode == "connected":
        missing = [sig.name for sig in signals if not sig.source]
        check(not missing, "Choose an observation source for: " + ", ".join(missing))
        manual = {sig.id for sig in signals if sig.source == "manual"}
        marks = [m for m in marks if m["signal"] in manual]
        if any(sig.source != "manual" for sig in signals):
            check(
                job is not None,
                "Choose a completed detector analysis for automatic observations.",
            )
            marks += derive(rule.model_copy(update={"signals": signals}), job, m)
    events, near = match(rule, marks)
    if rule.plate_role and rule.plate_label and body.mode == "connected":
        check(job is not None, "Choose a detector analysis for plate evidence.")
        plate_evidence(events, rule, job, m)
    models = [
        sig.model
        for sig in signals
        if body.mode == "connected" and sig.source == "classifier"
    ]
    result = dict(
        id=uid(),
        project=p,
        scenario=key,
        source=body.source,
        source_file=m["file"],
        analysis=body.analysis,
        detector=job["run"] if job else None,
        models=models,
        mode=body.mode,
        created=now(),
        revision=s["revision"],
        rule=s["rule"],
        marks=marks,
        boxes=notes["boxes"],
        events=events,
        near=near,
        notes_version=notes["version"],
    )
    with db() as con:
        model_versions = {}
        for model in dict.fromkeys(([job["run"]] if job else []) + models):
            checkpoint = get(con, "runs", model)
            model_versions[model] = {
                field: checkpoint[field]
                for field in (
                    "architecture",
                    "architecture_revision",
                    "best",
                    "dataset_version",
                    "version",
                    "classes",
                )
                if field in checkpoint
            }
        result["model_versions"] = model_versions
        result["detector_threshold"] = job.get("threshold") if job else None
        con.execute(
            "insert into event_results values(?,?,?,?,?)",
            (result["id"], p, key, body.source, dump(result)),
        )
    return result


@router.get("/event-results/{key}")
def result(key: str):
    with db() as con:
        data = get(con, "event_results", key)
        reviews = {
            r[0]: json.loads(r[1])
            for r in con.execute(
                "select event,data from event_reviews where result=?", (key,)
            )
        }
    for e in data["events"]:
        e["review"] = reviews.get(e["id"])
    return data


class Review(Input):
    status: Literal["confirmed", "rejected"]
    plate: str = Field("", max_length=48)


@router.put("/event-results/{key}/events/{event}/review")
def review(key: str, event: str, body: Review):
    with db() as con:
        check(
            any(e["id"] == event for e in get(con, "event_results", key)["events"]),
            "Choose a saved event.",
        )
        item = dict(**body.model_dump(), time=now())
        con.execute(
            "insert or replace into event_reviews values(?,?,?)",
            (key, event, dump(item)),
        )
    return item


@router.get("/event-results/{key}/events/{event}/export")
def export_record(key: str, event: str, request: Request):
    data = result(key)
    e = next((e for e in data["events"] if e["id"] == event), None)
    check(e is not None, "Choose a saved event.")
    times = clock(data["source_file"])["times"]
    evidence_times = {step["time"] for step in e["trace"]}
    for step in e["trace"]:
        evidence_times.update(m["start"] for m in step["conditions"])
    evidence_times.update(c["time"] for c in (e["plate"] or {}).get("crops", []))
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        evidence = []
        written = set()
        for t in sorted(evidence_times):
            n = max(0, bisect_right(times, t) - 1)
            path = f"frames/{n:08}.png"
            if n not in written:
                archive.writestr(path, png_frame(data["source_file"], n))
                written.add(n)
            evidence.append(
                dict(
                    time=t,
                    frame=n,
                    frame_time=times[n],
                    file=path,
                    url=f"{str(request.base_url).rstrip('/')}/#{data['project']}/5/{key}~{n}",
                )
            )
        for i, c in enumerate((e["plate"] or {}).get("crops", [])):
            c["file"] = f"plates/{i}.png"
            archive.writestr(c["file"], base64.b64decode(c.pop("image")))
        record = {
            k: data[k]
            for k in (
                "id",
                "project",
                "scenario",
                "revision",
                "source",
                "source_file",
                "analysis",
                "detector",
                "models",
                "rule",
                "mode",
                "created",
            )
        }
        record.update(
            model_versions=data.get("model_versions", {}),
            detector_threshold=data.get("detector_threshold"),
        )
        archive.writestr("event.json", dump(dict(**record, event=e, evidence=evidence)))
    return Response(
        out.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="event-{event}.zip"'},
    )


@router.get("/event-results/{key}/compare")
def comparison(key: str, tolerance: float = Query(1, ge=0, allow_inf_nan=False)):
    with db() as con:
        r = get(con, "event_results", key)
        notes = notes_for(con, r["scenario"], r["source"], r["analysis"])
    return compare(r["events"], notes["references"], tolerance)


@router.get("/scenarios/{key}/held-out")
def held_out(key: str, tolerance: float = Query(1, ge=0, allow_inf_nan=False)):
    with db() as con:
        scenario = get(con, "scenarios", key)
        reports = []
        seen = set()
        cache = {}
        excluded = []
        for row in con.execute(
            "select data from event_results where scenario=? and json_extract(data,'$.revision')=? and json_extract(data,'$.mode')='connected' order by rowid desc",
            (key, scenario["revision"]),
        ):
            r = json.loads(row[0])
            media = get(con, "media", r["source"])
            group = recording_for(con, scenario["project"], media)
            if group["split"] != "test" or media["file"] in seen:
                continue
            seen.add(media["file"])
            notes = notes_for(con, key, r["source"], r["analysis"])
            if notes["reference_complete"]:
                models = [v for v in [r["detector"], *r["models"]] if v]
                if any(
                    group["recording"]
                    in training_recordings(con, scenario["project"], m, cache)
                    for m in models
                ):
                    excluded.append(media["name"])
                    continue
                reports.append(
                    dict(
                        result=r["id"],
                        name=media["name"],
                        **group,
                        **compare(r["events"], notes["references"], tolerance),
                    )
                )
    hits = [pair for report in reports for pair in report["matches"]]
    tp = len(hits)
    fp = sum(len(r["false"]) for r in reports)
    fn = sum(len(r["missed"]) for r in reports)
    return dict(
        clips=reports,
        overlap=excluded,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=tp / (tp + fp) if tp + fp else None,
        recall=tp / (tp + fn) if tp + fn else None,
        timing=sum(m["error"] for m in hits) / tp if tp else None,
        readable=sum(r["readable"] for r in reports),
        exact=sum(r["exact"] for r in reports),
    )

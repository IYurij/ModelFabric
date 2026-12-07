import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(os.environ.get("MODELFABRIC_DATA", "workspace")).resolve()
MEDIA = ROOT / "media"
RUNS = ROOT / "runs"
WEIGHTS = ROOT / "weights"
CLASSIFIERS = ("resnet18", "mobilenet_v3_small")
DETECTORS = ("fasterrcnn_resnet50_fpn", "fasterrcnn_mobilenet_v3_large_fpn")
CUSTOM_ARCHITECTURES = ("custom_cnn", "custom_detector")
DETECTOR_PREPROCESSING = {
    "resize": "letterbox",
    "interpolation": "PIL bilinear",
    "scale": "1/255",
    "fill": 0,
    "dimensions": "w=round(W*640/max(W,H)), h=round(H*640/max(W,H)), each >=1",
    "padding": "dx=(640-w)//2, dy=(640-h)//2",
    "inverse": "clip x=(x-dx)*W/w, y=(y-dy)*H/h to original image bounds",
}
CLASSIFIER_PREPROCESSING = {
    "resize": [224, 224],
    "interpolation": "PIL bilinear",
    "scale": "1/255",
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
}
BUILTIN_ARCHITECTURES = {
    "classification": "resnet18",
    "detection": "fasterrcnn_resnet50_fpn",
}
for folder in (MEDIA, RUNS):
    folder.mkdir(parents=True, exist_ok=True)


@contextmanager
def db():
    con = sqlite3.connect(ROOT / "fabric.sqlite", timeout=30)
    con.row_factory = sqlite3.Row
    con.execute("pragma foreign_keys=on")
    try:
        with con:
            yield con
    finally:
        con.close()


def init():
    with db() as con:
        con.execute("pragma journal_mode=WAL")
        con.executescript("""
        create table if not exists projects(
            id text primary key, data text not null, created text not null);
        create table if not exists tabular_datasets(
            project text primary key references projects(id), data text not null);
        create table if not exists wsp_sessions(
            id text primary key, project text not null references projects(id), data text not null);
        create table if not exists media(
            id text primary key, project text not null references projects(id),
            data text not null);
        create index if not exists project_media on media(project);
        create table if not exists runs(
            id text primary key, project text not null references projects(id),
            data text not null);
        create table if not exists imported_weights(
            project text not null references projects(id), sha256 text not null,
            filename text not null, primary key(project, sha256));
        create table if not exists bundles(
            id text primary key, project text not null references projects(id), data text not null);
        create table if not exists video_analyses(
            id text primary key, run text not null references runs(id),
            source text not null references media(id), data text not null);
        create index if not exists analysis_run on video_analyses(run);
        create table if not exists video_frames(
            analysis text not null references video_analyses(id), number integer not null,
            time real not null, data text not null, offset integer not null, length integer not null,
            primary key(analysis, number));
        create index if not exists analysis_time on video_frames(analysis,time);
        create table if not exists scenarios(id text primary key, project text not null references projects(id), data text not null);
        create table if not exists event_notes(scenario text not null references scenarios(id), source text not null references media(id), analysis text not null, version integer not null, data text not null, primary key(scenario,source,analysis));
        create table if not exists event_results(id text primary key, project text not null references projects(id), scenario text not null references scenarios(id), source text not null references media(id), data text not null);
        create index if not exists results_scenario on event_results(scenario,source);
        create table if not exists event_reviews(result text not null references event_results(id), event text not null, data text not null, primary key(result,event));
        create table if not exists event_recordings(project text not null references projects(id), file text not null, recording text not null, primary key(project,file));
        create table if not exists recording_splits(project text not null references projects(id), recording text not null, split text not null, primary key(project,recording));
        """)
        con.execute("begin immediate")
        if "architecture" not in {
            r["name"] for r in con.execute("pragma table_info(imported_weights)")
        }:
            con.execute(
                "alter table imported_weights add column architecture text not null default 'resnet18'"
            )


def uid():
    return uuid.uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False)


def records(con, table, project):
    return [
        json.loads(row[0])
        for row in con.execute(
            f"select data from {table} where project=? order by rowid", (project,)
        )
    ]


def get(con, table, key):
    row = con.execute(f"select data from {table} where id=?", (key,)).fetchone()
    if not row:
        raise KeyError(key)
    return json.loads(row[0])


def save(con, table, item):
    con.execute(f"update {table} set data=? where id=?", (dump(item), item["id"]))


def update_run(key, **changes):
    with db() as con:
        con.execute("begin immediate")
        item = get(con, "runs", key)
        item.update(changes)
        save(con, "runs", item)
    return item


def read_file(path):
    return json.loads(path.read_text(encoding="utf8"))


def write_file(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(dump(value), encoding="utf8")
    tmp.replace(path)


def split_data(project, media):
    images = [m for m in media if m["kind"] == "image"]
    pending = [m for m in images if not m["done"]]
    # Group links are transitive. Importing the same pixels from another source
    # must not place duplicates (or their neighbouring video frames) in two splits.
    parents = {}

    def root(group):
        parents.setdefault(group, group)
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    by_file = {}
    for m in images:
        group = root(m["group"])
        other = root(by_file.setdefault(m["file"], group))
        parents[max(group, other)] = min(group, other)
    groups = {}
    for m in images:
        if m["done"]:
            groups.setdefault(root(m["group"]), []).append(m)
    names = ["train", "val", "test"]
    parts = {name: [] for name in names}
    class_counts = {name: [0] * len(project["classes"]) for name in names}

    def labels(m):
        return (
            [m["label"]]
            if project["mode"] == "classification"
            else {b["label"] for b in m["boxes"]}
        )

    def counts(items):
        out = [0] * len(project["classes"])
        for image in items:
            for label in labels(image):
                out[label] += 1
        return out

    totals = counts([m for group in groups.values() for m in group])
    fractions = dict(zip(names, [0.7, 0.15, 0.15]))
    size = sum(map(len, groups.values()))
    ordered = sorted(
        groups, key=lambda k: (-len(groups[k]), hashlib.sha256(k.encode()).digest())
    )
    for index, group in enumerate(ordered):
        items = groups[group]
        cc = counts(items)
        empty = [n for n in names if not parts[n]]
        candidates = empty if len(ordered) - index == len(empty) else names

        def cost(n):
            target = max(1, size * fractions[n])
            delta = (
                (len(parts[n]) + len(items) - target) ** 2
                - (len(parts[n]) - target) ** 2
            ) / target
            for i, c in enumerate(cc):
                if c:
                    goal = max(1, totals[i] * fractions[n])
                    prev = class_counts[n][i]
                    delta += ((prev + c - goal) ** 2 - (prev - goal) ** 2) / goal
                    if prev == 0:
                        delta -= 3
            return delta

        chosen = min(candidates, key=cost)
        parts[chosen].extend(m["id"] for m in items)
        class_counts[chosen] = [a + b for a, b in zip(class_counts[chosen], cc)]
    blockers = []
    if pending:
        blockers.append(
            dict(
                code="pending",
                step=2,
                count=len(pending),
                message=f"Label or exclude {len(pending)} remaining {'image' if len(pending) == 1 else 'images'}.",
                action="Continue labeling",
            )
        )
    available_groups = len({root(m["group"]) for m in images})
    if available_groups < 3:
        needed = 3 - available_groups
        videos = {m["source"] for m in images}
        reason = (
            "All frames come from one video."
            if len(videos) == 1 and None not in videos
            else f"Independent sources: {available_groups} of 3."
        )
        blockers.append(
            dict(
                code="sources",
                step=1,
                count=needed,
                message=f"{reason} Add and label images from {needed} more independent {'source' if needed == 1 else 'sources'}.",
                action="Add images",
            )
        )
    missing = [
        label
        for label, count in zip(project["classes"], class_counts["train"])
        if count == 0
    ]
    if missing:
        blockers.append(
            dict(
                code="classes",
                step=2,
                classes=missing,
                message="The training set needs labeled examples of: "
                + ", ".join(missing)
                + ".",
                action="Review images",
            )
        )
    return dict(
        parts=parts,
        counts=class_counts,
        pending=len(pending),
        blockers=blockers,
        errors=[b["message"] for b in blockers],
        groups=len(groups),
    )

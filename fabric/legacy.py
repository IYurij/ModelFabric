"""Display the original built-in example in English, preserving experiment snapshots."""

import hashlib
import json
from functools import lru_cache

from .sample import bearing
from .store import db, records, save


@lru_cache(maxsize=1)
def original_images():
    generated = {}
    for seed in range(30):
        image = bearing(seed, seed % 2)
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        number = f"{seed + 1:03}"
        generated[(f"Деталь-{number}.png", digest + ".png")] = f"Bearing-{number}.png"
    return generated


def translate_defaults(project):
    for key, previous, english in (
        ("name", "Контроль подшипников", "Bearing inspection"),
        (
            "description",
            "Распознать трещину на кольце подшипника по изображению детали.",
            "Identify cracked bearing rings in inspection images.",
        ),
        (
            "decision",
            "Отправить деталь с трещиной на повторный осмотр.",
            "Send cracked bearings for a second inspection.",
        ),
    ):
        if project[key] == previous:
            project[key] = english
    if project["classes"][:2] == ["Годен", "Трещина"]:
        project["classes"] = ["Pass", "Crack", *project["classes"][2:]]


def migrate_examples():
    with db() as con:
        con.execute("begin immediate")
        candidates = con.execute(
            """
            select data from projects p where json_extract(data,'$.template') is null
            and exists (select 1 from media where project=p.id and json_extract(data,'$.name')=?)
        """,
            ("Деталь-001.png",),
        ).fetchall()
        for row in candidates:
            project = json.loads(row[0])
            media = records(con, "media", project["id"])
            # The original example inserted all 30 generated images in one transaction.
            seeded = media[:30]
            keys = {(m["name"], m["file"]) for m in seeded}
            if project["mode"] != "classification" or keys != original_images().keys():
                continue
            project["template"] = "legacy-bearing"
            translate_defaults(project)
            save(con, "projects", project)
            for item in seeded:
                item["name"] = original_images()[item["name"], item["file"]]
                save(con, "media", item)


def translate_snapshot(snapshot, result=None):
    translate_defaults(snapshot["project"])
    names = {}
    for item in snapshot["media"]:
        english = original_images().get((item["name"], item["file"]))
        if english:
            item["name"] = names[item["id"]] = english
    if result is not None:
        result["classes"] = snapshot["project"]["classes"]
        for row in result["rows"]:
            if row["id"] in names:
                row["name"] = names[row["id"]]

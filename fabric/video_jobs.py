import base64
import io
import json
import subprocess
import sys
from contextlib import closing

import psutil
from PIL import Image

from .media import check
from .store import (
    BUILTIN_ARCHITECTURES,
    MEDIA,
    ROOT,
    RUNS,
    db,
    dump,
    get,
    now,
    read_file,
    save,
    uid,
)

ACTIVE = ("running", "cancelling")


def preview_path(key):
    return ROOT / "video-analyses" / (key + ".mjpeg")


def live(con, job):
    if job["status"] in ACTIVE:
        try:
            worker = psutil.Process(job["pid"])
            alive = (
                worker.is_running() and abs(worker.create_time() - job["birth"]) < 0.01
            )
        except psutil.NoSuchProcess:
            alive = False
        if not alive:
            job.update(
                status="failed",
                error="The worker stopped. Its saved frames are available below.",
            )
            save(con, "video_analyses", job)
    return job


def ensure_idle(con):
    for row in con.execute(
        "select data from video_analyses where json_extract(data,'$.status') in ('running','cancelling')"
    ):
        check(
            live(con, json.loads(row[0]))["status"] not in ACTIVE,
            "Wait for video analysis to finish or cancel it first.",
        )


def start(con, run_id, source_id):
    run = get(con, "runs", run_id)
    check(
        run["best"] is not None and (RUNS / run_id / "best.pt").is_file(),
        "Choose a trained model.",
    )
    source = get(con, "media", source_id)
    owner = con.execute(
        "select project from media where id=?", (source_id,)
    ).fetchone()[0]
    check(
        owner == run["project"] and source["kind"] == "video",
        "Choose a video from this project.",
    )
    snapshot = read_file(RUNS / run_id / "snapshot.json")
    if get(con, "projects", run["project"]).get("template") == "legacy-bearing":
        from .legacy import translate_snapshot

        translate_snapshot(snapshot)
    project = snapshot["project"]
    job = dict(
        id=uid(),
        created=now(),
        run=run_id,
        source=source_id,
        name=source["name"],
        mode=project["mode"],
        classes=project["classes"],
        total_frames=int(source["nb_frames"])
        if str(source.get("nb_frames", "")).isdigit()
        else None,
        threshold=read_file(RUNS / run_id / "val.json")["threshold"],
        frames=0,
        last_time=0,
        status="running",
        error=None,
        device=None,
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "fabric.video_jobs", job["id"]],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    job.update(pid=proc.pid, birth=psutil.Process(proc.pid).create_time())
    con.execute(
        "insert into video_analyses values(?,?,?,?)",
        (job["id"], run_id, source_id, dump(job)),
    )
    return job


def history(run_id):
    with db() as con:
        con.execute("begin immediate")
        get(con, "runs", run_id)
        return [
            live(con, json.loads(row[0]))
            for row in con.execute(
                "select data from video_analyses where run=? order by rowid desc",
                (run_id,),
            )
        ]


def cancel(key):
    with db() as con:
        con.execute("begin immediate")
        job = live(con, get(con, "video_analyses", key))
        if job["status"] == "running":
            job["status"] = "cancelling"
            save(con, "video_analyses", job)
        return job


def frame_page(key, start, count, at=None):
    with db() as con:
        get(con, "video_analyses", key)
        if at is not None:
            row = con.execute(
                "select number from video_frames where analysis=? and time<=? order by time desc, number desc limit 1",
                (key, at),
            ).fetchone()
            start = row[0] if row else 0
        rows = con.execute(
            "select number,data,offset,length from video_frames where analysis=? and number>=? order by number limit ?",
            (key, start, count),
        ).fetchall()
    frames = []
    if rows:
        with preview_path(key).open("rb") as previews:
            for row in rows:
                previews.seek(row["offset"])
                jpeg = previews.read(row["length"])
                check(
                    len(jpeg) == row["length"], "The saved frame preview is incomplete."
                )
                frames.append(
                    dict(
                        number=row["number"],
                        **json.loads(row["data"]),
                        image="data:image/jpeg;base64,"
                        + base64.b64encode(jpeg).decode("ascii"),
                    )
                )
    return frames


def finish(key, status, error=None):
    with db() as con:
        con.execute("begin immediate")
        job = get(con, "video_analyses", key)
        job.update(
            status="cancelled" if job["status"] == "cancelling" else status, error=error
        )
        save(con, "video_analyses", job)


def analyze(key):
    # Wait for the creating transaction before reading the job in this process.
    with db() as con:
        con.execute("begin immediate")
        job = get(con, "video_analyses", key)
        run = get(con, "runs", job["run"])
        source = get(con, "media", job["source"])
    if job["status"] == "cancelling":
        return
    import torch
    from .learning import restore_model, predict_image
    from .video import decode_frames, ShotTracker

    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = torch.device(
        "cuda"
        if run["config"]["device"] != "cpu" and torch.cuda.is_available()
        else "cpu"
    )
    folder = RUNS / job["run"]
    mode = job["mode"]
    net = restore_model(
        run.get("architecture", BUILTIN_ARCHITECTURES[mode]),
        len(job["classes"]),
        folder / "best.pt",
        read_file(folder / "snapshot.json").get("definition"),
    ).to(device)
    tracker = ShotTracker()
    path = preview_path(key)
    path.parent.mkdir(exist_ok=True)
    with (
        torch.inference_mode(),
        path.open("wb") as previews,
        closing(decode_frames(MEDIA / source["file"])) as frames,
    ):
        for number, (frame, image) in enumerate(frames):
            prediction = predict_image(net, image, mode, job["threshold"], device)
            frame.update(prediction, width=image.width, height=image.height)
            if mode == "detection":
                frame["shot"] = tracker.update(image, frame["pred"], frame["time"])
            image.thumbnail((800, 600), Image.Resampling.BILINEAR)
            jpeg = io.BytesIO()
            image.save(jpeg, "JPEG", quality=80)
            with db() as con:
                con.execute("begin immediate")
                job = get(con, "video_analyses", key)
                if job["status"] == "cancelling":
                    return
                offset = previews.tell()
                length = previews.write(jpeg.getbuffer())
                previews.flush()
                con.execute(
                    "insert into video_frames values(?,?,?,?,?,?)",
                    (key, number, frame["time"], dump(frame), offset, length),
                )
                job.update(
                    frames=number + 1,
                    last_time=frame["time"],
                    device=torch.cuda.get_device_name(device)
                    if device.type == "cuda"
                    else "CPU",
                )
                save(con, "video_analyses", job)


if __name__ == "__main__":
    try:
        analyze(sys.argv[1])
        finish(sys.argv[1], "completed")
    except Exception as exc:
        finish(sys.argv[1], "failed", str(exc))
        raise

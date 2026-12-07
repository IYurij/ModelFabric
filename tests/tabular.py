"""Exercise the CSV workflow in isolated storage, including portable raw-row predictions."""

import io
import json
import subprocess
import sys
import zipfile
from pathlib import Path

from acceptance import api, UploadFile, wait_for_worker
from fabric import tabular as table
from fabric.store import ROOT


def upload(csv):
    return UploadFile(io.BytesIO(csv.encode("utf-8-sig")), filename="measurements.csv")


def rejected(call, message):
    try:
        call()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError("Expected: " + message)


def configure(project, csv, columns):
    current = api.detail(project)["table"]
    dataset = table.import_csv(
        project, current["revision"] if current else 0, upload(csv)
    )
    configured = table.choose_columns(
        project, table.Setup(revision=dataset["revision"], columns=columns)
    )
    assert api.detail(project)["table"] == configured
    return configured


def train(project, algorithm, definition=None):
    revision = api.detail(project)["table"]["revision"]
    run = api.train_table(
        project,
        table.TrainTable(revision=revision, algorithm=algorithm, definition=definition),
    )
    assert wait_for_worker(project, run["id"])["status"] == "ready"
    return run["id"]


def portable(run, row):
    folder = ROOT / run
    folder.mkdir()
    with zipfile.ZipFile(io.BytesIO(table.export_table(run).body)) as archive:
        archive.extractall(folder)
    result = subprocess.run(
        [sys.executable, str(folder / "predict.py")],
        cwd=folder,
        input=json.dumps(row),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == table.try_row(run, row)["prediction"]
    return json.loads((folder / "model.json").read_text(encoding="utf8"))


def exercise():
    project = api.create(api.Project(name="Measurements", mode="tabular"))["id"]
    rejected(lambda: table.preview_csv(project, upload("x,y\n1,A\n2\n")), "row 3")
    rejected(
        lambda: table.import_csv(project, 0, upload('x,y\n1,"unfinished')), "row 2"
    )
    assert api.detail(project)["table"] is None
    sample = table.preview_csv(project, upload('x,note,label\n3,"two, fields",A\n'))
    assert sample["sample"] == [
        dict(line=2, values=["3", "two, fields", "A"])
    ] and sample["headers"] == ["x", "note", "label"]
    # Train rows 3,4,5,7,8,9,11 contain four low and three high labels.
    # Validation rows 2 and 10 contain one each; held-out row 6 is low.
    csv = "x,spare,label\n" + "".join(
        f"{i},42,{'low' if i <= 5 else 'high'}\n" for i in range(10)
    )
    c = table.Columns(features=["spare", "x"], target="label")
    data = configure(project, csv, c)
    rejected(
        lambda: table.choose_columns(
            project,
            table.Setup(
                revision=data["revision"],
                columns=table.Columns(features=["label"], target="label"),
            ),
        ),
        "target cannot",
    )
    base = train(project, "majority")
    portable(base, {"x": 0, "spare": 42})
    assert table.results(base, "val")["metrics"] == {"correct": 1, "baseline": 1}
    assert table.results(base, "test")["metrics"] == {"correct": 1, "baseline": 1}
    log = train(project, "logistic")
    result = table.results(log, "val", base)
    assert (
        result["metrics"] == {"correct": 2, "baseline": 1}
        and len([r for r in result["rows"] if r["other"] != r["predicted"]]) == 1
    )
    row = {"x": 9, "spare": 42}
    model = portable(log, row)
    assert (
        model["features"] == ["spare", "x"]
        and model["scale"][0] == 1
        and table.try_row(log, row)["prediction"] == "high"
    )
    rejected(lambda: table.try_row(log, {"x": 1}), "exactly")
    changed = configure(project, csv.replace("4,42,low", "100000,42,low"), c)
    assert changed["split"] == data["split"] and table.results(log, "test")["rows"][0][
        "values"
    ] == [42, 4]
    rejected(lambda: table.import_csv(project, 0, upload(csv)), "changed")
    reg = configure(
        project,
        "x,batch,y\n" + "".join(f"{i},{i // 2},{2 * i + 3}\n" for i in range(24)),
        table.Columns(
            features=["x"], target="y", group="batch", task="regression", unit="mm"
        ),
    )
    _, _, _, parts, _ = table.prepare(reg, table.Columns(**reg["columns"]))
    sets = [{i // 2 for i in part} for part in parts.values()]
    assert all(not a & b for i, a in enumerate(sets) for b in sets[i + 1 :])
    linear = train(project, "linear")
    report = table.results(linear, "test")
    assert report["unit"] == "mm" and report["metrics"]["mae"] < 1e-10
    assert abs(table.try_row(linear, {"x": 30})["prediction"] - 63) < 1e-10
    portable(linear, {"x": 30})
    rejected(lambda: table.results(linear, "test", log), "same data")
    xor = Path("public/examples/tabular-xor.csv").read_text(encoding="utf8")
    configure(
        project,
        xor,
        table.Columns(features=["left", "right"], group="batch", target="label"),
    )
    api.save_architecture(project, table.DENSE_TEMPLATE)
    rejected(
        lambda: api.check_architecture(
            project, {"version": 1, "blocks": [{"type": "Flatten"}]}
        ),
        "expected",
    )
    logistic = train(project, "logistic")
    dense = train(project, "dense")
    score = table.results(dense, "val", logistic)
    assert score["metrics"]["correct"] == len(score["rows"])
    assert score["comparison"]["correct"] < score["metrics"]["correct"]
    assert any(r["predicted"] != r["other"] for r in score["rows"])
    assert all(
        table.try_row(dense, {"right": b, "left": a})["prediction"]
        == ("same" if a == b else "different")
        for a in range(2)
        for b in range(2)
    )
    portable(dense, {"left": 1, "right": 0})
    assert table.results(log, "val")["metrics"]["correct"] == 2
    print(
        "CSV, leakage checks, baseline, logistic, linear, XOR and exported pipelines passed.",
        ROOT,
        project,
        flush=True,
    )


if __name__ == "__main__":
    exercise()

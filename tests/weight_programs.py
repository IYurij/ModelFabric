"""Weight programming acceptance checks with isolated projects and real ONNX Runtime."""

import copy
import io
import json
import zipfile
from unittest.mock import patch

from acceptance import api, wait_for_worker
from tabular import rejected
from fabric import programs, stripes, tabular, wsp
from fabric.store import ROOT
import numpy as np
import onnxruntime as ort


def run(project, algorithm="wsp", **options):
    if algorithm == "wsp" and not options:
        options["definition"] = wsp.template(project, 1)
    r = api.train_table(
        project, tabular.TrainTable(revision=1, algorithm=algorithm, **options)
    )
    return wait_for_worker(project, r["id"])


def exported(key, x):
    with zipfile.ZipFile(io.BytesIO(tabular.export_table(key).body)) as z:
        assert "method" in json.loads(z.read("origin.json"))
        session = ort.InferenceSession(
            z.read("model.onnx"), providers=["CPUExecutionProvider"]
        )
        return session.run(None, {"input": np.array(x, np.float64)})[0]


def exercise():
    p = api.program_example("affine")["id"]
    a = run(p)
    assert a["optimizer_steps"] == 0 and exported(a["id"], [[8], [-2]]).tolist() == [
        [19],
        [-1],
    ]
    assert tabular.try_row(a["id"], {"x": 3})["prediction"] == 9
    xor = api.program_example("xor")["id"]
    spec = wsp.template(xor, 1)
    for change, message in [
        ({"type": "Other"}, "Layer 1"),
        (programs.dense([[1]], [0]), "Layer 1"),
        (programs.dense([[1] * 1600] * 2, [0] * 1600), "4096"),
    ]:
        bad = copy.deepcopy(spec)
        bad["layers"][0] = change
        rejected(lambda: run(xor, definition=bad), message)
    programmed = run(xor)
    rows = [[0, 0], [0, 1], [1, 0], [1, 1]]
    assert exported(programmed["id"], rows).argmax(1).tolist() == [1, 0, 0, 1]
    n = run(xor, "dense")
    assert (
        tabular.results(programmed["id"], "val", n["id"])["comparison"]["correct"] == 8
    )
    stripe = api.program_example("stripes")["id"]
    sr = run(stripe)["id"]
    landscape = {p: tabular.results(sr, p) for p in ("val", "test")}
    assert landscape["val"]["metrics"]["correct"] == len(landscape["val"]["rows"])
    assert landscape["test"]["metrics"]["correct"] < len(landscape["test"]["rows"])
    for part in landscape.values():
        for r in part["rows"]:
            s = wsp.stripe(sr, r["line"], "Vertical edge response")
            assert s["original"]["prediction"] == r["predicted"]
            assert np.allclose(
                exported(sr, stripes.pixels(r["line"] - 2)[None, None]),
                [s["original"]["scores"]],
            )
    row = next(r for r in landscape["val"]["rows"] if r["truth"] == "Vertical")
    assert (
        wsp.stripe(sr, row["line"], "Vertical edge response")["modified"]["prediction"]
        == "Horizontal"
    )
    assert wsp.stripe(sr, row["line"])["original"]["prediction"] == "Vertical"
    print(
        "Stripe validation / rotated and noisy test:",
        [(d["metrics"]["correct"], len(d["rows"])) for d in landscape.values()],
        flush=True,
    )

    session = wsp.start(xor, wsp.Start(revision=1, model="fixture", budget=3))
    poor = {"layers": [programs.dense([[0, 0], [0, 0]], [0, 1])]}
    prompts = []

    def proposal(_, prompt):
        prompts.append(prompt)
        return [poor, spec, poor][len(prompts) - 1]

    with patch.object(wsp, "propose", proposal):
        for _ in range(3):
            session = wsp.next_candidate(session["id"])
    a, b, c = session["candidates"]
    assert all(v["status"] == "ready" for v in (a, b, c))
    assert (
        b["changes"]
        and b["resolved"]
        and c["appeared"] == b["resolved"]
        and b["quality"]["correct"] == 8
    )
    assert prompts[1]["validation_errors"] == a["examples"]
    data = api.detail(p)["table"]
    x, y, _, parts, _ = tabular.prepare(data, tabular.Columns(**data["columns"]))
    sentinel = "Held-out label"
    for i in parts["test"]:
        y[i] = sentinel
    assert sentinel not in json.dumps(wsp.prompt_for(data, x, y, parts, None))
    assert set(prompts[0]) == {
        "input_order",
        "task",
        "output_order",
        "target",
        "training",
        "shape_example",
    }
    rejected(lambda: wsp.next_candidate(session["id"]), "exhausted")
    with patch.object(wsp, "local_request", side_effect=AssertionError("offline")):
        chosen = run(xor, candidate=session["id"] + ":2")
        assert exported(chosen["id"], rows).argmax(1).tolist() == [1, 0, 0, 1]
    iris = api.program_example("iris")["id"]
    runs = [run(iris, kind) for kind in ("logistic", "dense", "wsp")]
    parent = runs[-1]["id"]
    runs += [
        run(iris, k, source_run=parent, epochs=20)
        for k in ("wsp_tuned", "random_tuned")
    ]
    assert runs[-1]["optimizer_steps"] == runs[-2]["optimizer_steps"] == 20
    original, _ = tabular.loaded(parent)
    assert original["layers"] == wsp.template(iris, 1)["layers"]
    intervention = wsp.inspect(
        parent, {"petal_length": 6, "petal_width": 2}, "Petal length in cm"
    )
    assert (
        intervention["original"]["prediction"] == "Iris-virginica"
        and intervention["modified"]["prediction"] == "Iris-setosa"
    )
    for r in runs:
        results = [tabular.results(r["id"], p, parent) for p in ("val", "test")]
        errors = [q["line"] for q in results[1]["rows"] if q["truth"] != q["predicted"]]
        print(
            r["architecture"],
            r["optimizer_steps"],
            round(r["elapsed_seconds"], 3),
            [(v["metrics"]["correct"], len(v["rows"])) for v in results],
            errors,
            flush=True,
        )
    report = tabular.benchmark(parent, "test")
    assert report["rows"] == 22 and len(report["entries"]) == 5
    for entry in report["entries"]:
        detail = tabular.results(entry["id"], "test")
        assert entry["metrics"] == detail["metrics"]
        for e in entry["errors"]:
            saved = next(row for row in detail["rows"] if row["line"] == e["line"])
            assert (
                saved["truth"] == e["actual"] and saved["predicted"] == e["prediction"]
            )
    print("Passed. Isolated workspace:", ROOT, flush=True)


if __name__ == "__main__":
    exercise()

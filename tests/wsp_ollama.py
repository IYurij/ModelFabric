"""Optional local Ollama integration check on affine examples or Iris measurements."""

import sys
from acceptance import api, wait_for_worker
from fabric import wsp, tabular


def exercise(model, kind="affine"):
    assert kind in ("affine", "iris")
    project = api.program_example(kind)["id"]
    session = wsp.start(project, wsp.Start(revision=1, model=model, budget=3))
    for _ in range(3):
        session = wsp.next_candidate(session["id"])
        candidate = session["candidates"][-1]
        print(
            candidate["number"],
            candidate["status"],
            candidate.get("quality", candidate.get("error")),
            flush=True,
        )
    valid = [c for c in session["candidates"] if c["status"] == "ready"]
    assert valid, "No valid candidate in the session budget."
    best = min(
        valid,
        key=lambda c: c["quality"]["mae"]
        if kind == "affine"
        else -c["quality"]["correct"],
    )
    run = api.train_table(
        project,
        tabular.TrainTable(
            revision=1, algorithm="wsp", candidate=f"{session['id']}:{best['number']}"
        ),
    )
    assert wait_for_worker(project, run["id"])["status"] == "ready"

    def offline(*args):
        raise AssertionError("Replaying a saved proposal contacted Ollama.")

    wsp.local_request = offline
    print(
        "Selected",
        best["number"],
        "offline prediction",
        tabular.try_row(
            run["id"],
            {"x": 5} if kind == "affine" else {"petal_length": 6, "petal_width": 2},
        ),
        flush=True,
    )
    report = tabular.results(run["id"], "test")
    print("Held-out", len(report["rows"]), report["metrics"], flush=True)


if __name__ == "__main__":
    exercise(*sys.argv[1:])

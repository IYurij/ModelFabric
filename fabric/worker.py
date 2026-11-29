import sys
import traceback

from .store import RUNS, db, get, read_file, update_run, write_file


def run(key, action):
    import torch
    from .learning import evaluate, model_for, train_epoch

    folder = RUNS / key
    snap = read_file(folder / "snapshot.json")
    with db() as con:
        r = get(con, "runs", key)
        if get(con, "projects", r["project"]).get("template") == "legacy-bearing":
            from .legacy import translate_snapshot

            translate_snapshot(snap)
    cfg = r["config"]
    device = torch.device(
        "cuda" if cfg["device"] != "cpu" and torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(min(6, torch.get_num_threads()))
    generator = torch.Generator().manual_seed(cfg["seed"])
    p = snap["project"]
    mode = p["mode"]
    net = model_for(mode, len(p["classes"]), True).to(device)
    best = folder / "best.pt"
    if action == "train":
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0001)
        train_ids = set(snap["parts"]["train"])
        items = [m for m in snap["media"] if m["id"] in train_ids]
        history = []
        best_rank = ()
        selected_epoch = None
        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_epoch(
                net, items, mode, device, optimizer, generator, folder / "stop"
            )
            if (folder / "stop").exists():
                raise InterruptedError()
            val = evaluate(net, snap, "val", r["threshold"], device)
            score = val["summary"]["accuracy" if mode == "classification" else "map"]
            score = score if score is not None else 0
            entry = dict(epoch=epoch, loss=loss, score=score)
            rank = (score,)
            if mode == "classification":
                entry["validation_loss"] = val["validation_loss"]
                rank = (score, -val["validation_loss"])
            history.append(entry)
            if rank > best_rank:
                best_rank = rank
                selected_epoch = epoch
                tmp = folder / "weights.tmp"
                torch.save(net.state_dict(), tmp)
                tmp.replace(best)
                write_file(folder / "val.json", val)
            update_run(
                key,
                history=history,
                best=best_rank[0],
                selected_epoch=selected_epoch,
                device=val["device"],
            )
        update_run(key, status="ready")
        return
    net.load_state_dict(torch.load(best, map_location=device, weights_only=True))
    part = "val" if action == "validate" else "test"
    result = evaluate(net, snap, part, r["threshold"], device)
    if action == "validate":
        previous = read_file(folder / "val.json")
        if previous["threshold"] != result["threshold"]:
            result["comparison"] = dict(
                threshold=previous["threshold"],
                fn=sum(row["fn"] for row in previous["rows"])
                if mode == "detection"
                else 0,
                fp=sum(row["fp"] for row in previous["rows"])
                if mode == "detection"
                else 0,
            )
        elif "comparison" in previous:
            result["comparison"] = previous["comparison"]
    write_file(folder / (part + ".json"), result)
    if action == "validate":
        update_run(key, status="ready")
    else:
        from .export import export_model

        parity = export_model(net, folder, snap, result)
        update_run(key, status="exported", parity=parity)


if __name__ == "__main__":
    key, action = sys.argv[1:]
    try:
        run(key, action)
    except InterruptedError:
        update_run(key, status="stopped")
    except Exception as exc:
        traceback.print_exc()
        update_run(key, status="failed", error=f"{type(exc).__name__}: {exc}")
        sys.exit(1)

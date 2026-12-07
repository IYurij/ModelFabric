import hashlib
import sys
import traceback
import time

from .store import (
    BUILTIN_ARCHITECTURES,
    CUSTOM_ARCHITECTURES,
    RUNS,
    WEIGHTS,
    db,
    get,
    read_file,
    update_run,
    write_file,
)


def run(key, action):
    if action == "table":
        from .tabular import fit_table

        fit_table(key)
        return
    import torch
    from .learning import (
        evaluate,
        model_for,
        output_layer,
        replace_output,
        restore_model,
        train_epoch,
    )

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
    architecture = r.get("architecture", BUILTIN_ARCHITECTURES[mode])
    count = len(p["classes"])
    best = folder / "best.pt"
    if action == "train":
        started = time.perf_counter()
        source = r.get("source_weights")
        if cfg.get("parent_run") or cfg.get("bundle_id"):
            path = (
                RUNS / cfg["parent_run"] / "best.pt"
                if cfg.get("parent_run")
                else WEIGHTS / r["project"] / (cfg["bundle_id"] + ".pt")
            )
            net = restore_model(
                architecture, len(snap["source_classes"]), path, snap.get("definition")
            )
            if cfg["replace_head"] and snap["source_classes"] != p["classes"]:
                replace_output(net, count)
        elif source is None:
            net = model_for(
                architecture,
                count,
                pretrained=not cfg.get("random_init", False)
                and architecture not in CUSTOM_ARCHITECTURES,
                definition=snap.get("definition"),
            )
        else:
            with (WEIGHTS / r["project"] / (source["sha256"] + ".pth")).open(
                "rb"
            ) as stream:
                if (
                    hashlib.file_digest(stream, "sha256").hexdigest()
                    != source["sha256"]
                ):
                    raise ValueError(
                        "The project weights copy has changed. Import the file again."
                    )
                stream.seek(0)
                net = model_for(architecture, count, imported=stream)
        net = net.to(device)
        head_only = cfg.get("layers") == "output"
        if head_only:
            net.requires_grad_(False)
            output_layer(net).requires_grad_(True)
        elif mode == "detection":
            net.requires_grad_(True)
        optimizer = torch.optim.AdamW(
            (p for p in net.parameters() if p.requires_grad), lr=0.0001
        )
        train_ids = set(snap["parts"]["train"])
        items = [m for m in snap["media"] if m["id"] in train_ids]
        history = []
        best_rank = ()
        selected_epoch = None
        for epoch in range(1, cfg["epochs"] + 1):
            loss = train_epoch(
                net,
                items,
                mode,
                device,
                optimizer,
                generator,
                folder / "stop",
                head_only,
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
                training_seconds=time.perf_counter() - started,
            )
        update_run(key, status="ready")
        return
    net = restore_model(architecture, count, best, snap.get("definition")).to(device)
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

        parity = export_model(net, folder, snap, result, architecture)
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

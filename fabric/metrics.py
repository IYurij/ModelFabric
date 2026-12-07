import numpy as np


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def rates(tp, fp, fn):
    def ratio(a, b):
        return a / b if b else None

    return dict(
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
        support=tp + fn,
        tp=tp,
        fp=fp,
        fn=fn,
    )


def detection_scores(rows, label, threshold, overlap):
    truths = {
        r["id"]: [b["xyxy"] for b in r["truth"] if b["label"] == label] for r in rows
    }
    used = {k: set() for k in truths}
    predictions = sorted(
        (
            (b["score"], r["id"], b["xyxy"])
            for r in rows
            for b in r["pred"]
            if b["label"] == label and b["score"] >= threshold
        ),
        key=lambda item: -item[0],
    )
    hits = []
    for _, key, rect in predictions:
        pairs = [
            (iou(rect, gt), i) for i, gt in enumerate(truths[key]) if i not in used[key]
        ]
        best, index = max(pairs, default=(0, -1))
        hit = best >= overlap
        if hit:
            used[key].add(index)
        hits.append(int(hit))
    total = sum(map(len, truths.values()))
    good = sum(hits)
    ap = None
    if total:
        cumulative = np.cumsum(hits)
        recall = cumulative / total
        precision = cumulative / np.arange(1, len(hits) + 1)
        ap = float(
            np.mean(
                [max(precision[recall >= p], default=0) for p in np.linspace(0, 1, 101)]
            )
        )
    return rates(good, len(hits) - good, total - good), ap


def threshold_detection_rows(rows, classes, threshold):
    for row in rows:
        stats = [
            detection_scores([row], i, threshold, 0.5)[0] for i in range(len(classes))
        ]
        row["fp"] = sum(s["fp"] for s in stats)
        row["fn"] = sum(s["fn"] for s in stats)
        row["pred"] = [b for b in row["pred"] if b["score"] >= threshold]


def summarize(rows, classes, mode, threshold):
    n = len(classes)
    per = []
    summary = {}
    matrix = None
    if mode == "classification":
        matrix = [[0] * n for _ in classes]
        for r in rows:
            matrix[r["truth"]][r["pred"]] += 1
        for i in range(n):
            tp = matrix[i][i]
            per.append(
                rates(tp, sum(row[i] for row in matrix) - tp, sum(matrix[i]) - tp)
            )
        summary["accuracy"] = sum(v["tp"] for v in per) / len(rows)
    else:
        aps = []
        for i in range(n):
            score, _ = detection_scores(rows, i, threshold, 0.5)
            ap = [
                detection_scores(rows, i, 0, t)[1] for t in np.linspace(0.5, 0.95, 10)
            ]
            score["map"] = float(np.mean(ap)) if ap[0] is not None else None
            if score["map"] is not None:
                aps.append(score["map"])
            per.append(score)
        summary["map"] = sum(aps) / len(aps) if aps else None
        threshold_detection_rows(rows, classes, threshold)
    for metric in ("precision", "recall", "f1"):
        values = [
            c[metric] if c[metric] is not None else 0
            for c in per
            if c["support"] or c["fp"]
        ]
        summary[metric] = sum(values) / len(values) if values else None
    return dict(
        rows=rows,
        classes=classes,
        per=per,
        summary=summary,
        matrix=matrix,
        threshold=threshold,
    )


def correct_frames(result):
    rows = result["rows"]
    if result["mode"] == "classification":
        correct = sum(row["truth"] == row["pred"] for row in rows)
    else:
        correct = sum(row["fn"] == 0 and row["fp"] == 0 for row in rows)
    return dict(correct=correct, total=len(rows))


def explain(result):
    rows = result["rows"]
    classes = result["classes"]
    per = result["per"]
    links = []
    if result["mode"] == "classification":
        correct = correct_frames(result)["correct"]
        headline = f"Correctly labeled {correct} of {len(rows)} images."
        for i, counts in enumerate(result["matrix"]):
            for j, count in enumerate(counts):
                if i != j and count:
                    links.append(
                        dict(
                            kind="confusion",
                            actual=i,
                            predicted=j,
                            count=count,
                            text=f"{classes[i]} predicted as {classes[j]}: {count}",
                        )
                    )
    else:
        total = sum(c["support"] for c in per)
        hits = sum(c["tp"] for c in per)
        what = f'objects labeled "{classes[0]}"' if len(classes) == 1 else "objects"
        headline = f"Found {hits} of {total} {what}."
        for kind, phrase in (("fn", "Missed objects"), ("fp", "False alarms")):
            count = sum(row[kind] for row in rows)
            links.append(dict(kind=kind, count=count, text=f"{phrase}: {count}"))
    absent = [
        f'This set has no examples labeled "{label}". It cannot show how reliably the model finds that class.'
        for label, counts in zip(classes, per)
        if not counts["support"]
    ]
    return dict(headline=headline, links=links, absent=absent)

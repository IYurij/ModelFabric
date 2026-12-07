import base64
import html
import io
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw
from torch import nn
from .learning import load_image
from .metrics import explain, iou
from .store import CLASSIFIER_PREPROCESSING, MEDIA, dump, read_file


class Portable(nn.Module):
    def __init__(self, net, mode):
        super().__init__()
        self.net = net
        self.mode = mode

    def forward(self, image):
        if self.mode == "classification":
            return self.net(image).softmax(dim=1)
        out = self.net([image[0]])[0]
        return out["boxes"], out["labels"], out["scores"]


def compare(a, b, threshold):
    def filtered(out):
        boxes, labels, scores = out
        return [
            (rect, int(label), float(score))
            for rect, label, score in zip(boxes, labels, scores)
            if score >= threshold
        ]

    left, right = filtered(a), filtered(b)
    if len(left) != len(right):
        raise ValueError(
            f"Detection counts differ at confidence threshold {threshold:g} "
            f"(PyTorch {len(left)}, ONNX Runtime {len(right)})."
        )
    for rect, label, score in sorted(left, key=lambda b: -b[2]):
        options = [
            (iou(rect, candidate), i)
            for i, (candidate, candidate_label, candidate_score) in enumerate(right)
            if label == candidate_label and abs(score - candidate_score) <= 0.002
        ]
        overlap, index = max(options, default=(0, -1))
        if overlap < 0.98 and (
            index < 0 or not np.allclose(rect, right[index][0], atol=0.15)
        ):
            raise ValueError(
                f"At confidence threshold {threshold:g}, ONNX Runtime could not match a PyTorch "
                f"box with class ID {label} and score {score:.4f} within the export tolerances."
            )
        right.pop(index)
    return len(left)


def metric_value(value, key):
    if value is None:
        return "—"
    return f"{value:.2f} ms" if key == "latency" else f"{value * 100:.2f}%"


def report(folder, snap, result, parity):
    def esc(value):
        return html.escape(str(value))

    p = snap["project"]
    metrics = {
        "precision": "Precision",
        "recall": "Recall",
        "f1": "F1",
        "map": "mAP",
        "accuracy": "Accuracy",
        "latency": "Inference time",
    }
    explanation = explain(result)
    parts = [
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>ModelFabric — evaluation report</title>",
        "<style>body{font:16px system-ui;max-width:1000px;margin:48px auto;color:#202d34;padding:20px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:9px}figure{display:inline-block;max-width:300px;margin:8px}img{max-width:280px}</style>",
        f"<h1>{esc(p['name'])}</h1><p>{esc(p['description'])}</p><p>{esc(p['decision'])}</p>",
        f"<p>Test images: {len(result['rows'])}. Device: {esc(result['device'])}. Input size: {result['size']} px. Threshold: {result['threshold']}.</p>",
        f"<h2>Test results on {len(result['rows'])} images</h2><p>{esc(explanation['headline'])}</p>",
        *[f"<p>{esc(link['text'])}</p>" for link in explanation["links"]],
        *[f"<p>{esc(note)}</p>" for note in explanation["absent"]],
        "<h2>Test metrics</h2><ul>",
    ]
    for k, v in result["summary"].items():
        parts.append(f"<li>{metrics[k]} — {metric_value(v, k)}</li>")
    parts += ["</ul><h2>Success criteria</h2>"]
    for g in result["goals"]:
        k = g["metric"]
        label = "All classes" if g["label"] is None else p["classes"][g["label"]]
        status = {
            True: "Met",
            False: "Unmet",
            None: "Insufficient data",
        }[g["passed"]]
        parts.append(
            f"<p>{esc(label)} · {metrics[k]} · target {metric_value(g['target'], k)}, actual {metric_value(g['actual'], k)} · {status}</p>"
        )
    if source := snap.get("source_weights"):
        parts.append(
            f"<p>Starting weights: {esc(source['filename'])} · SHA-256: <code>{esc(source['sha256'])}</code></p>"
        )
    parts.append(
        "<h2>Classes</h2><table><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Examples</th></tr>"
    )
    for cls, stats in zip(p["classes"], result["per"]):
        cells = [
            esc(cls),
            *[metric_value(stats[k], k) for k in ("precision", "recall", "f1")],
            str(stats["support"]),
        ]
        parts.append("<tr>" + "".join("<td>" + s + "</td>" for s in cells) + "</tr>")
    parts.append("</table><h2>Example errors</h2>")
    images = {m["id"]: m for m in snap["media"]}
    errors = [
        r
        for r in result["rows"]
        if (
            r["truth"] != r["pred"]
            if p["mode"] == "classification"
            else r["fp"] + r["fn"] > 0
        )
    ]
    if not errors:
        parts.append("<p>No errors were found on the test set.</p>")
    for row in errors[:24]:
        with Image.open(MEDIA / images[row["id"]]["file"]) as src:
            im = src.convert("RGB")
        caption = row["name"]
        if p["mode"] == "detection":
            d = ImageDraw.Draw(im)
            for boxes, color in ((row["truth"], "#2bd585"), (row["pred"], "#ff9040")):
                for box in boxes:
                    d.rectangle(tuple(box["xyxy"]), outline=color, width=3)
            caption += f" · missed detections {row['fn']}, false positives {row['fp']} (green: ground truth, orange: prediction)"
        else:
            caption += f" · {p['classes'][row['truth']]} → {p['classes'][row['pred']]}"
        im.thumbnail((360, 280))
        buf = io.BytesIO()
        im.save(buf, "JPEG")
        parts.append(
            f"<figure><img src='data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}'><figcaption>{esc(caption)}</figcaption></figure>"
        )
    parts.append(
        f"<h2>ONNX Runtime verification</h2><p>Frames checked: {parity['frames']}. Verification passed.</p></html>"
    )
    (folder / "report.html").write_text("".join(parts), encoding="utf8")


def english_archive(folder, parity, legacy_example):
    """Repackage historical results without changing the verified model or its saved run."""
    out = folder / "model-en.zip"
    if out.exists():
        return out
    from .legacy import translate_snapshot

    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        stage = Path(tmp)
        snap = read_file(folder / "snapshot.json")
        for part in ("val", "test"):
            data = read_file(folder / (part + ".json"))
            if legacy_example:
                translate_snapshot(
                    snap if part == "test" else read_file(folder / "snapshot.json"),
                    data,
                )
            (stage / (part + ".json")).write_text(dump(data), encoding="utf8")
            if part == "test":
                report(stage, snap, data, parity)
        (stage / "classes.json").write_text(
            dump(snap["project"]["classes"]), encoding="utf8"
        )
        with (
            zipfile.ZipFile(folder / "model.zip") as old,
            zipfile.ZipFile(stage / out.name, "w") as new,
        ):
            for name in old.namelist():
                if name in {"val.json", "test.json", "classes.json", "report.html"}:
                    new.write(stage / name, name)
                else:
                    with old.open(name) as source, new.open(name, "w") as dest:
                        shutil.copyfileobj(source, dest)
        # Concurrent downloads can both finish rendering. Publish just the first complete file.
        try:
            (stage / out.name).rename(out)
        except FileExistsError:
            pass
    return out


def export_model(net, folder, snap, result, architecture):
    mode = snap["project"]["mode"]
    detector = mode == "detection"
    size = 640 if detector else 224
    wrap = Portable(net.cpu().eval(), mode).eval()
    sample = torch.zeros((1, 3, size, size))
    names = ["boxes", "labels", "scores"] if detector else ["probabilities"]
    path = folder / "model.onnx"
    torch.onnx.export(
        wrap,
        (sample,),
        str(path),
        dynamo=False,
        input_names=["image"],
        output_names=names,
        dynamic_axes={k: {0: "detections"} for k in names} if detector else None,
        opset_version=17,
    )
    onnx.checker.check_model(str(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ids = snap["parts"]["test"][:5]
    images = {m["id"]: m for m in snap["media"]}
    tensors = [load_image(images[key], mode)[0][None] for key in ids]
    if detector:
        tensors.append(sample)
    empty = False
    with torch.inference_mode():
        for x in tensors:
            out = wrap(x)
            runtime = session.run(None, {"image": x.numpy()})
            if detector:
                left = [v.numpy() for v in out]
                empty |= compare(left, runtime, result["threshold"]) == 0
                # Check low-score predictions even if the project threshold hides every box.
                compare(left, runtime, max(0.01, min(0.1, result["threshold"])))
            else:
                predicted = out.numpy()
                if predicted.argmax() != runtime[0].argmax() or not np.allclose(
                    predicted, runtime[0], rtol=1e-4, atol=1e-5
                ):
                    raise ValueError("ONNX class or probabilities differ from PyTorch.")
    empty_method = None
    if detector:
        empty_method = "project_threshold" if empty else "blank_frame_at_threshold_1"
        if not empty:
            # The last control input is a real inference on a blank frame.
            # Exercise the empty branch using a threshold supported by the UI.
            if compare(left, runtime, 1.0) != 0:
                raise ValueError(
                    "The detector returned objects on the blank frame at threshold 1. ONNX empty-result verification failed."
                )
    parity = dict(
        frames=len(tensors), provider="CPUExecutionProvider", empty_case=empty_method
    )
    meta = dict(
        architecture=architecture,
        mode=mode,
        input={
            "name": "image",
            "shape": [1, 3, size, size],
            "dtype": "float32",
            "channels": "RGB",
        },
        preprocessing={
            "resize": "letterbox",
            "interpolation": "PIL bilinear",
            "scale": "1/255",
            "fill": 0,
            "dimensions": "w=round(W*640/max(W,H)), h=round(H*640/max(W,H)), each >=1",
            "padding": "dx=(640-w)//2, dy=(640-h)//2",
            "inverse": "clip x=(x-dx)*W/w, y=(y-dy)*H/h to original image bounds",
        }
        if detector
        else CLASSIFIER_PREPROCESSING,
        outputs=names,
        semantics="xyxy in padded input pixels; label 1..K; keep score >= threshold"
        if detector
        else "probabilities in classes.json order",
        threshold=result["threshold"],
        verification=parity,
    )
    report(folder, snap, result, parity)
    if "source_weights" in snap:
        meta["source_weights"] = snap["source_weights"]
    if architecture == "custom_cnn":
        meta.update(
            definition=snap["definition"],
            architecture_revision=snap["architecture_revision"],
        )
    tmp = folder / "bundle.tmp"
    with zipfile.ZipFile(tmp, "w") as archive:
        for name in ("best.pt", "model.onnx", "report.html", "test.json", "val.json"):
            archive.write(folder / name, name)
        archive.writestr("classes.json", dump(snap["project"]["classes"]))
        archive.writestr("model.json", dump(meta))
    tmp.replace(folder / "model.zip")
    return parity

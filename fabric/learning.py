import base64
import io
import math
import pickle
import threading
import os
import time

from .store import (
    DETECTORS,
    CLASSIFIER_PREPROCESSING,
    CLASSIFIERS,
    MEDIA,
    ROOT,
)

os.environ.setdefault("TORCH_HOME", str(ROOT / "cache"))

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    ResNet18_Weights,
    mobilenet_v3_small,
    resnet18,
)
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.rpn import RegionProposalNetwork
from torchvision.transforms.functional import normalize, pil_to_tensor
from .metrics import summarize


def classifier(architecture, pretrained=False):
    if architecture == "resnet18":
        return resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
    if architecture == "mobilenet_v3_small":
        return mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
    raise ValueError(f"Unsupported classifier: {architecture}")


def output_layer(net):
    if hasattr(net, "roi_heads"):
        return net.roi_heads.box_predictor
    return net.fc if hasattr(net, "fc") else net.classifier[-1]


def replace_output(net, count):
    if hasattr(net, "roi_heads"):
        predictor = output_layer(net)
        net.roi_heads.box_predictor = FastRCNNPredictor(
            predictor.cls_score.in_features, count + 1
        )
        return
    layer = nn.Linear(output_layer(net).in_features, count)
    if hasattr(net, "fc"):
        net.fc = layer
    else:
        net.classifier[-1] = layer


def load_tensors(stream):
    try:
        state = torch.load(stream, map_location="cpu", weights_only=True)
    except (
        RuntimeError,
        ValueError,
        EOFError,
        OSError,
        pickle.UnpicklingError,
        IndexError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        raise ValueError(
            "Cannot read this weights file. Choose a PyTorch tensor state dictionary."
        ) from exc
    if not isinstance(state, dict) or not all(
        isinstance(v, torch.Tensor) for v in state.values()
    ):
        raise ValueError("Choose a plain tensor state dictionary.")
    return state


def imported_classifier(stream, architecture):
    state = load_tensors(stream)
    net = classifier(architecture)
    try:
        net.load_state_dict(state, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"These weights do not match the selected 1,000-class Torchvision architecture ({architecture})."
        ) from exc
    return net


class StableInferenceRPN(RegionProposalNetwork):
    def _get_top_n_idx(self, objectness, num_anchors_per_level):
        # ONNX TopK chooses the lower anchor index on ties. Eager torch.topk
        # may otherwise select different regions on uniform backgrounds.
        if self.training or torch.onnx.is_in_onnx_export():
            return super()._get_top_n_idx(objectness, num_anchors_per_level)
        indices = []
        offset = 0
        for scores in objectness.split(num_anchors_per_level, dim=1):
            ordered = scores.argsort(dim=1, descending=True, stable=True)
            indices.append(ordered[:, : self.pre_nms_top_n()] + offset)
            offset += scores.shape[1]
        return torch.cat(indices, dim=1)


def align_detector_topk(net):
    rpn = net.rpn
    net.rpn = StableInferenceRPN(
        rpn.anchor_generator,
        rpn.head,
        fg_iou_thresh=rpn.proposal_matcher.high_threshold,
        bg_iou_thresh=rpn.proposal_matcher.low_threshold,
        batch_size_per_image=rpn.fg_bg_sampler.batch_size_per_image,
        positive_fraction=rpn.fg_bg_sampler.positive_fraction,
        pre_nms_top_n=rpn._pre_nms_top_n,
        post_nms_top_n=rpn._post_nms_top_n,
        nms_thresh=rpn.nms_thresh,
        score_thresh=rpn.score_thresh,
    )
    return net


DETECTOR_FACTORIES = {
    "fasterrcnn_resnet50_fpn": (
        fasterrcnn_resnet50_fpn,
        FasterRCNN_ResNet50_FPN_Weights.DEFAULT,
    ),
    "fasterrcnn_mobilenet_v3_large_fpn": (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT,
    ),
}


def detector(classes_with_background, *, frozen_norm, architecture=DETECTORS[0]):
    options = dict(min_size=640, max_size=640, box_score_thresh=0.001)
    if architecture == "fasterrcnn_mobilenet_v3_large_fpn":
        from torchvision.ops.misc import FrozenBatchNorm2d

        net = fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=classes_with_background,
            **options,
        )
        if frozen_norm:
            body = net.backbone.body
            for name, layer in list(body.named_modules()):
                if isinstance(layer, nn.BatchNorm2d):
                    body.set_submodule(name, FrozenBatchNorm2d(layer.num_features))
        return align_detector_topk(net)
    if not frozen_norm:
        return align_detector_topk(
            fasterrcnn_resnet50_fpn(
                weights=None,
                weights_backbone=None,
                num_classes=classes_with_background,
                **options,
            )
        )
    # COCO and historical ModelFabric checkpoints use FrozenBatchNorm with eps=0.
    from torchvision.models.detection import FasterRCNN
    from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
    from torchvision.ops.misc import FrozenBatchNorm2d

    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None)
    for layer in backbone.modules():
        if isinstance(layer, FrozenBatchNorm2d):
            layer.eps = 0.0
    return align_detector_topk(FasterRCNN(backbone, classes_with_background, **options))


def detector_from_weights(stream, expected_classes=None, architecture=DETECTORS[0]):
    state = load_tensors(stream)
    scores = state.get("roi_heads.box_predictor.cls_score.weight")
    if (
        scores is None
        or scores.ndim != 2
        or scores.shape[1] != 1024
        or scores.shape[0] < 2
    ):
        raise ValueError(
            "Choose a Faster R-CNN detector state dictionary with a box predictor."
        )
    count = scores.shape[0]
    if expected_classes is not None and count != expected_classes + 1:
        raise ValueError(
            "The detector checkpoint does not match the saved project classes."
        )
    net = detector(
        count,
        architecture=architecture,
        frozen_norm=not any(
            key.startswith("backbone.body.") and key.endswith(".num_batches_tracked")
            for key in state
        ),
    )
    try:
        net.load_state_dict(state, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(
            f"These weights do not match the selected Faster R-CNN architecture ({architecture})."
        ) from exc
    return net


def model_for(architecture, count, pretrained=False, imported=None, definition=None):
    if architecture == "custom_cnn":
        from .architectures import build_network

        return build_network(definition, count)
    if architecture in CLASSIFIERS:
        net = (
            imported_classifier(imported, architecture)
            if imported is not None
            else classifier(architecture, pretrained)
        )
        replace_output(net, count)
        return net
    if architecture == "custom_detector":
        from .architectures import build_detector

        return align_detector_topk(build_detector(definition, count))
    if architecture not in DETECTORS:
        raise ValueError(f"Unsupported model architecture: {architecture}")
    if imported is not None:
        net = detector_from_weights(imported, architecture=architecture)
    elif pretrained:
        factory, weights = DETECTOR_FACTORIES[architecture]
        net = align_detector_topk(
            factory(
                weights=weights,
                weights_backbone=None,
                min_size=640,
                max_size=640,
                box_score_thresh=0.001,
            )
        )
    else:
        return detector(count + 1, frozen_norm=False, architecture=architecture)
    replace_output(net, count)
    return net


def restore_model(architecture, count, weights, definition=None):
    if architecture in DETECTORS:
        return detector_from_weights(
            weights, expected_classes=count, architecture=architecture
        ).eval()
    net = model_for(architecture, count, definition=definition)
    net.load_state_dict(load_tensors(weights))
    return net.eval()


def prepare(im, mode):
    if mode == "classification":
        image = im.resize(
            tuple(CLASSIFIER_PREPROCESSING["resize"]), Image.Resampling.BILINEAR
        )
        geometry = (1, 1, 0, 0)
    else:
        ratio = 640 / max(im.size)
        w, h = max(1, round(im.width * ratio)), max(1, round(im.height * ratio))
        dx, dy = (640 - w) // 2, (640 - h) // 2
        image = Image.new("RGB", (640, 640), (0, 0, 0))
        image.paste(im.resize((w, h), Image.Resampling.BILINEAR), (dx, dy))
        geometry = (w / im.width, h / im.height, dx, dy)
    x = pil_to_tensor(image).float().div_(255)
    if mode == "classification":
        x = normalize(
            x, CLASSIFIER_PREPROCESSING["mean"], CLASSIFIER_PREPROCESSING["std"]
        )
    return x, geometry


def load_image(item, mode):
    with Image.open(MEDIA / item["file"]) as im:
        return prepare(im.convert("RGB"), mode)


def targets(item, geo, device):
    sx, sy, dx, dy = geo
    coords = [
        [x * sx + dx, y * sy + dy, x2 * sx + dx, y2 * sy + dy]
        for x, y, x2, y2 in [b["xyxy"] for b in item["boxes"]]
    ]
    return dict(
        boxes=torch.tensor(coords, dtype=torch.float32, device=device).reshape(-1, 4),
        labels=torch.tensor(
            [b["label"] + 1 for b in item["boxes"]], dtype=torch.int64, device=device
        ),
    )


def restore(box, item, geo):
    sx, sy, dx, dy = geo
    return [
        min(item["width"], max(0, (box[0] - dx) / sx)),
        min(item["height"], max(0, (box[1] - dy) / sy)),
        min(item["width"], max(0, (box[2] - dx) / sx)),
        min(item["height"], max(0, (box[3] - dy) / sy)),
    ]


def decode_prediction(out, mode, item, geometry):
    if mode == "classification":
        prob = out[0].softmax(0)
        return dict(pred=int(prob.argmax()), score=float(prob.max()))
    result = out[0]
    predictions = []
    for box, label, score in zip(
        result["boxes"].tolist(), result["labels"].tolist(), result["scores"].tolist()
    ):
        rect = restore(box, item, geometry)
        if rect[2] > rect[0] and rect[3] > rect[1]:
            predictions.append(dict(label=label - 1, score=score, xyxy=rect))
    return dict(pred=predictions)


_preview_lock = threading.Lock()


def predict_image(net, image, mode, threshold, device):
    batch, geometry = prepare(image, mode)
    item = dict(width=image.width, height=image.height)
    prediction = decode_prediction(net(batch[None].to(device)), mode, item, geometry)
    if mode == "detection":
        prediction["pred"] = [
            box for box in prediction["pred"] if box["score"] >= threshold
        ]
    return prediction


@torch.inference_mode()
def preview_image(weights, architecture, project, threshold, stream, definition=None):
    with _preview_lock:
        try:
            with Image.open(stream) as src:
                image = ImageOps.exif_transpose(src).convert("RGB")
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Choose a readable image file.") from exc
        mode = project["mode"]
        net = restore_model(architecture, len(project["classes"]), weights, definition)
        item = dict(width=image.width, height=image.height)
        prediction = predict_image(net, image, mode, threshold, "cpu")
        image.thumbnail((1000, 800))
        buf = io.BytesIO()
        image.save(buf, "JPEG", quality=85)
        return dict(
            **item,
            **prediction,
            mode=mode,
            classes=project["classes"],
            threshold=threshold,
            image="data:image/jpeg;base64,"
            + base64.b64encode(buf.getvalue()).decode("ascii"),
        )


@torch.inference_mode()
def evaluate(net, snap, part, threshold, device):
    p = snap["project"]
    mode = p["mode"]
    net.eval()
    rows = []
    times = []
    validation_losses = []

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    images = {m["id"]: m for m in snap["media"]}
    for key in snap["parts"][part]:
        m = images[key]
        x, geo = load_image(m, mode)
        batch = x.to(device).unsqueeze(0)
        if not times:
            for _ in range(3):
                net(batch)
        sync()
        start = time.perf_counter()
        out = net(batch)
        sync()
        times.append((time.perf_counter() - start) * 1000)
        row = dict(id=key, name=m["name"], width=m["width"], height=m["height"])
        row.update(decode_prediction(out, mode, m, geo))
        row["truth"] = m["label"] if mode == "classification" else m["boxes"]
        if mode == "classification" and part == "val":
            target = torch.tensor([m["label"]], device=device)
            validation_losses.append(
                nn.functional.cross_entropy(out.double(), target).item()
            )
        rows.append(row)
    result = summarize(rows, p["classes"], mode, threshold)
    if validation_losses:
        loss = math.fsum(validation_losses) / len(validation_losses)
        if not math.isfinite(loss):
            raise ValueError("Validation loss is not finite.")
        result["validation_loss"] = loss
    result["summary"]["latency"] = float(np.mean(times))
    result.update(
        mode=mode,
        part=part,
        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        size=224 if mode == "classification" else 640,
    )
    goals = []
    for goal in p["goals"]:
        data = (
            result["summary"] if goal["label"] is None else result["per"][goal["label"]]
        )
        actual = data[goal["metric"]]
        passed = (
            None
            if actual is None
            else (
                actual <= goal["target"]
                if goal["metric"] == "latency"
                else actual >= goal["target"]
            )
        )
        goals.append(dict(**goal, actual=actual, passed=passed))
    result["goals"] = goals
    return result


def train_epoch(net, items, mode, device, optimizer, generator, stop, head_only=False):
    net.train(not head_only or mode == "detection")
    if head_only:
        if mode == "detection":
            # The detector needs training mode to compute losses. Keep backbone statistics fixed.
            net.backbone.eval()
        output_layer(net).train()
    order = torch.randperm(len(items), generator=generator).tolist()
    size = 8 if mode == "classification" else 2
    losses = []
    for start in range(0, len(items), size):
        if stop.exists():
            raise InterruptedError()
        batch = [items[i] for i in order[start : start + size]]
        data = [load_image(m, mode) for m in batch]
        tensors = [x.to(device) for x, _ in data]
        if mode == "classification":
            logits = net(torch.stack(tensors))
            loss = nn.functional.cross_entropy(
                logits, torch.tensor([m["label"] for m in batch], device=device)
            )
        else:
            labels = [targets(m, geo, device) for m, (_, geo) in zip(batch, data)]
            loss = sum(net(tensors, labels).values())
        if not torch.isfinite(loss):
            raise ValueError("Training stopped because the loss is not finite.")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return sum(losses) / len(losses)

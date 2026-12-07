"""Declarative CPU weight programs. All tensor shapes use input-by-output order."""

import copy
import math

import numpy as np

from .media import check

LIMIT = 4096
STRIPE_INPUTS = ["Horizontal edge response", "Vertical edge response"]


def dense(weights, bias, names=None):
    layer = dict(type="Dense", weights=weights, bias=bias)
    if names:
        layer["names"] = names
    return layer


def template(data):
    cols, classes = data["columns"], data["split"]["classes"]
    n, m = len(cols["features"]), len(classes) or 1
    check(n * m + m <= LIMIT, "Choose fewer input features for a weight program.")
    if cols["features"] == ["left", "right"] and classes == ["different", "same"]:
        layers = [
            dense([[1, -1], [-1, 1]], [0, 0], ["Left minus right", "Right minus left"]),
            {"type": "ReLU"},
            dense([[1, -1], [1, -1]], [0, 1]),
        ]
    elif cols["features"] == ["petal_length", "petal_width"] and classes == [
        "Iris-setosa",
        "Iris-versicolor",
        "Iris-virginica",
    ]:
        layers = [
            dense([[1], [0]], [0], ["Petal length in cm"]),
            dense([[0, 1, 2]], [0, -2.5, -7.4]),
        ]
    elif m == 1 and n == 1:
        layers = [dense([[2]], [3])]
    else:
        layers = [dense([[int(i == j) for j in range(m)] for i in range(n)], [0] * m)]
    return {"layers": layers}


def validate(spec, data):
    names = set(data["columns"]["features"])
    width = len(names)
    outputs = len(data["split"]["classes"]) or 1
    check(
        isinstance(spec, dict) and set(spec) == {"layers"},
        "A program must contain only layers.",
    )
    layers = spec["layers"]
    check(
        isinstance(layers, list) and 1 <= len(layers) <= 12,
        "Use between 1 and 12 layers.",
    )
    count = 0
    for index, layer in enumerate(layers, 1):
        prefix = f"Layer {index}: "
        check(isinstance(layer, dict), prefix + "expected an operation.")
        if layer.get("type") == "ReLU":
            check(set(layer) == {"type"}, prefix + "ReLU takes no parameters.")
            continue
        check(
            layer.get("type") == "Dense",
            prefix + "supported operations are Dense and ReLU.",
        )
        check(
            set(layer) <= {"type", "weights", "bias", "names"},
            prefix + "unknown Dense field.",
        )
        w, b = layer.get("weights"), layer.get("bias")
        check(
            isinstance(b, list)
            and b
            and isinstance(w, list)
            and len(w) == width
            and all(isinstance(r, list) and len(r) == len(b) for r in w),
            prefix + f"expected {width} input rows and one column per bias.",
        )
        count += (width + 1) * len(b)
        check(count <= LIMIT, prefix + f"program exceeds {LIMIT} parameters.")
        check(
            all(
                type(v) in (int, float) and abs(v) <= 1e6
                for row in [*w, b]
                for v in row
            ),
            prefix + "weights and biases must be finite numbers within ±1,000,000.",
        )
        width = len(b)
        if "names" in layer:
            ns = layer["names"]
            check(
                isinstance(ns, list)
                and len(ns) == width
                and all(
                    isinstance(s, str) and s.strip() == s and 0 < len(s) <= 80
                    for s in ns
                ),
                prefix + "name each output once.",
            )
            check(
                len(set(ns)) == width and names.isdisjoint(ns),
                prefix + "feature names must be unique.",
            )
            names.update(ns)
    check(
        count and width == outputs,
        f"Layer {len(layers)} must finish the program with {outputs} output(s) and at least one Dense operation.",
    )
    return count


def fit_program(model, spec, x, y, train, mode, folder, epochs):
    """Both initialization arms use identical raw inputs, minibatches and optimizer."""
    model.update(
        mean=[0.0] * x.shape[1],
        scale=[1.0] * x.shape[1],
        layers=copy.deepcopy(spec["layers"]),
    )
    if mode == "wsp":
        return 0
    import torch
    from torch import nn

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    modules = []
    for layer in model["layers"]:
        if layer["type"] == "ReLU":
            modules.append(nn.ReLU())
        else:
            weights = torch.tensor(layer["weights"], dtype=torch.float64)
            unit = nn.Linear(*weights.shape, dtype=torch.float64)
            if mode == "wsp_tuned":
                with torch.no_grad():
                    unit.weight.copy_(weights.T)
                    unit.bias.copy_(torch.tensor(layer["bias"], dtype=torch.float64))
            modules.append(unit)
    net = nn.Sequential(*modules)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.03)
    reg = model["task"] == "regression"
    values = torch.from_numpy(x[train])
    targets = torch.tensor(
        [y[i] if reg else model["classes"].index(y[i]) for i in train],
        dtype=torch.float64 if reg else torch.long,
    )
    order = torch.Generator().manual_seed(42)
    steps = 0
    for _ in range(epochs):
        for batch in torch.randperm(len(train), generator=order).split(256):
            if (folder / "stop").exists():
                raise InterruptedError()
            optimizer.zero_grad()
            out = net(values[batch])
            loss = (
                nn.functional.mse_loss(out[:, 0], targets[batch])
                if reg
                else nn.functional.cross_entropy(out, targets[batch])
            )
            check(
                math.isfinite(loss.item()),
                "Training exceeded the model's numeric range.",
            )
            loss.backward()
            optimizer.step()
            steps += 1
    for layer, unit in zip(model["layers"], net):
        if isinstance(unit, nn.Linear):
            layer.update(
                weights=unit.weight.detach().numpy().T.tolist(),
                bias=unit.bias.detach().numpy().tolist(),
            )
    return steps


def verify_onnx(model, rows):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper as h, numpy_helper
    from .table_predict import forward, stripe_values

    init = []
    nodes = []
    source = "input"
    shape = ["batch", len(model["features"])]

    def constant(name, values):
        init.append(numpy_helper.from_array(np.array(values, dtype=np.float64), name))
        return name

    if model.get("encoder") == "stripes-v1":
        shape = ["batch", 1, 32, 32]
        # Express the two first-difference filters with double-precision slices.
        for j, axis in enumerate([2, 3]):
            name = f"edge{j}"
            for tag, start, end in [("left", 0, 31), ("right", 1, 32)]:
                inputs = [source]
                for arg, val in [("start", start), ("end", end), ("axis", axis)]:
                    key = f"{name}_{tag}_{arg}"
                    init.append(numpy_helper.from_array(np.array([val], np.int64), key))
                    inputs.append(key)
                nodes.append(h.make_node("Slice", inputs, [name + tag]))
            nodes.extend(
                [
                    h.make_node(
                        "Sub", [name + "right", name + "left"], [name + "diff"]
                    ),
                    h.make_node("Abs", [name + "diff"], [name + "abs"]),
                    h.make_node(
                        "ReduceMean", [name + "abs"], [name], axes=[2, 3], keepdims=0
                    ),
                ]
            )
        nodes.append(h.make_node("Concat", ["edge0", "edge1"], ["features"], axis=1))
        source = "features"
    for i, layer in enumerate(model["layers"]):
        name = f"layer{i}"
        if layer["type"] == "Dense":
            nodes.append(
                h.make_node(
                    "MatMul",
                    [source, constant(name + "W", layer["weights"])],
                    [name + "m"],
                )
            )
            nodes.append(
                h.make_node(
                    "Add", [name + "m", constant(name + "b", layer["bias"])], [name]
                )
            )
        else:
            nodes.append(h.make_node("Relu", [source], [name]))
        source = name
    graph = h.make_graph(
        nodes,
        "ModelFabric WSP",
        [h.make_tensor_value_info("input", TensorProto.DOUBLE, shape)],
        [
            h.make_tensor_value_info(
                source, TensorProto.DOUBLE, ["batch", len(model["classes"]) or 1]
            )
        ],
        init,
    )
    net = h.make_model(graph, opset_imports=[h.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(net)
    blob = net.SerializeToString()
    rt = ort.InferenceSession(blob, providers=["CPUExecutionProvider"])
    if model.get("encoder") == "stripes-v1":
        from .stripes import pixels, PARTS

        batch = np.stack([pixels(i) for i in PARTS["val"]])[:, None, :, :]
        rows = np.array([stripe_values(a[0]) for a in batch])
    else:
        batch = np.asarray(rows, dtype=np.float64)
    expected = forward(model, rows)
    actual = rt.run(None, {"input": batch})[0]
    check(
        np.isfinite(actual).all()
        and np.allclose(expected, actual, rtol=1e-9, atol=1e-9)
        and (
            not model["classes"] or np.array_equal(expected.argmax(1), actual.argmax(1))
        ),
        "ONNX Runtime failed the saved model comparison.",
    )
    return blob

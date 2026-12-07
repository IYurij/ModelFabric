import { useEffect, useRef, useState } from "react";
import {
  Activity,
  BarChart3,
  CheckCircle2,
  Download,
  FlaskConical,
  Play,
  Square,
  Target,
} from "lucide-react";
import {
  active,
  api,
  architectureNames,
  Box,
  date,
  Definition,
  file,
  metricNames,
  ModelBundle,
  percent,
  Result,
  Row,
  Run,
  StageProps,
  status,
  value,
  WeightSource,
} from "./types";
import { TryImage } from "./try-image";
import { Split } from "./workspace";
import { CompareRuns } from "./compare-runs";
import { ArchitectureEditor, useInspection } from "./architecture-editor";

function History({ r }: { r: Run }) {
  const hasValidationLoss = r.history[0]?.validation_loss != null;
  return (
    <div>
      <div className="section-title">
        <h3>
          {r.status === "training"
            ? "Learning from your images · pass " +
              Math.min(r.history.length + 1, r.config.epochs) +
              " of " +
              r.config.epochs
            : "Training progress"}
        </h3>
        <span className="pill">{status[r.status]}</span>
      </div>
      <progress
        aria-label="Completed epochs"
        value={r.history.length}
        max={r.config.epochs}
      />
      <small>
        Epochs {r.history.length} / {r.config.epochs} ·{" "}
        {r.device ??
          (r.config.device === "auto" ? "Automatic device selection" : "CPU")}
      </small>
      {r.history.length > 0 && (
        <details className="optional">
          <summary>Training history</summary>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>Training loss</th>
                  <th>Validation score</th>
                  {hasValidationLoss && <th>Validation loss</th>}
                </tr>
              </thead>
              <tbody>
                {r.history.map((h) => (
                  <tr key={h.epoch}>
                    <td>{h.epoch}</td>
                    <td>{h.loss.toFixed(4)}</td>
                    <td>{percent(h.score)}</td>
                    {hasValidationLoss && <td>{h.validation_loss?.toPrecision(4)}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      {r.error && (
        <p role="alert" className="notice">
          {r.error}
        </p>
      )}
    </div>
  );
}
export function Training({ d, act, busy, go, runId }: StageProps) {
  const [epochs, setEpochs] = useState(5),
    [device, setDevice] = useState("auto"),
    [seed, setSeed] = useState(42),
    [architecture, setArchitecture] = useState(
      d.project.mode === "classification"
        ? "resnet18"
        : "fasterrcnn_resnet50_fpn",
    ),
    [layers, setLayers] = useState("full"),
    [replaceHead, setReplaceHead] = useState(false),
    [weights, setWeights] = useState(""),
    [weightStatus, setWeightStatus] = useState(""),
    [weightError, setWeightError] = useState(""),
    [id, setId] = useState(runId);
  const [draft, setDraft] = useState<Definition>(() => d.project.custom_architecture ?? d.small_cnn ?? {version:1,blocks:[]});
  const weightsPicker = useRef<HTMLInputElement>(null);
  const settings = useRef<HTMLDetailsElement>(null);
  const selectedWeights = d.imported_weights.find(
    (source) => source.sha256 === weights,
  );
  const parent = d.runs.find((x) => weights === "run-" + x.id);
  const bundle = d.bundles.find((x) => weights === "zip-" + x.id);
  const editing = architecture === "custom_cnn" && !weights;
  const inspection = useInspection(d.project.id, d.project.classes.length, editing ? draft : null);
  const sourceClasses = parent?.classes ?? bundle?.classes;
  const mismatch =
    sourceClasses &&
    JSON.stringify(sourceClasses) !== JSON.stringify(d.project.classes);
  const needsWeights =
    (editing && !inspection?.info) ||
    (!!weights && weights !== "random" && !selectedWeights && !parent && !bundle) ||
    (mismatch && !replaceHead);
  const changeSource = (value: string) => {
    setWeights(value);
    setReplaceHead(false);
    setWeightError("");
  };
  const importWeights = async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    setWeightError("");
    setWeightStatus("Checking " + file.name + "…");
    await act(async () => {
      try {
        if (weights === "import-zip") {
          const source = await api<ModelBundle>(
            "projects/" + d.project.id + "/bundles",
            "POST",
            form,
          );
          setArchitecture(source.architecture);
          changeSource("zip-" + source.id);
        } else {
          const source = await api<WeightSource>(
            "projects/" +
              d.project.id +
              "/weights?architecture=" +
              architecture,
            "POST",
            form,
          );
          changeSource(source.sha256);
        }
      } catch (error) {
        setWeightError(
          error instanceof Error ? error.message : "Could not import weights.",
        );
        throw error;
      }
    }, "Weights verified and saved to this project");
    setWeightStatus("");
  };
  const r = d.runs.find((x) => x.id === id) ?? d.runs[0],
    running = d.runs.some(active);
  return (
    <div className="stack">
      {r && (
        <section className="panel">
          <History r={r} />
          <div className="actions">
            {d.project.mode === "classification" &&
              r.best != null &&
              !active(r) && (
                <button
                  className="soft"
                  disabled={busy}
                  onClick={() => {
                    setArchitecture(r.architecture ?? "resnet18");
                    changeSource("run-" + r.id);
                    if (settings.current) {
                      settings.current.open = true;
                      settings.current.scrollIntoView({ block: "center" });
                    }
                  }}
                >
                  Start from this run
                </button>
              )}
            {r.status === "training" ? (
              <button
                className="soft"
                disabled={busy}
                onClick={() =>
                  act(
                    () => api("runs/" + r.id + "/stop", "POST", {}),
                    "Stop requested",
                  )
                }
              >
                <Square />
                Stop training
              </button>
            ) : (
              r.best !== null && (
                <button className="soft" onClick={() => go(4, r.id)}>
                  <BarChart3 />
                  Review results
                </button>
              )
            )}
          </div>
        </section>
      )}
      <section className="panel">
        <div className="section-title">
          <h2>
            <FlaskConical />
            New experiment
          </h2>
          <span className="pill">{architectureNames[architecture]}</span>
        </div>
        <form
          onSubmit={async (e) => {
            e.preventDefault();
            if (busy || needsWeights) return;
            setId("");
            await act(
              () =>
                api("projects/" + d.project.id + "/train", "POST", {
                  epochs,
                  device,
                  seed,
                  architecture,
                  random_init: weights === "random" || editing,
                  definition: editing ? draft : undefined,
                  layers,
                  parent_run: parent?.id,
                  bundle_id: bundle?.id,
                  replace_head: !!mismatch && replaceHead,
                  weights_sha256: selectedWeights?.sha256,
                }),
              "Training started",
            );
          }}
        >
          <details className="optional" ref={settings}>
            <summary>Training settings</summary>
            {d.project.mode === "classification" && (
              <label>
                Architecture
                <select
                  value={architecture}
                  disabled={busy}
                  onChange={(e) => {
                    setArchitecture(e.target.value);
                    changeSource("");
                  }}
                >
                  <option value="resnet18">ResNet-18</option>
                  <option value="mobilenet_v3_small">MobileNetV3 Small</option>
                  <option value="custom_cnn">Custom CNN</option>
                </select>
              </label>
            )}
            <label>
              Starting weights
              <select
                value={weights}
                disabled={busy}
                onChange={(e) => {
                  changeSource(e.target.value);
                }}
              >
                <option value="">
                  {architecture === "custom_cnn"
                    ? "Random initialization"
                    : "Torchvision pretrained weights"}
                </option>
                {(architecture === "resnet18" ||
                  d.project.mode === "detection") && (
                  <option value="random">Random initialization</option>
                )}
                {d.imported_weights
                  .filter(
                    (s) => (s.architecture ?? "resnet18") === architecture,
                  )
                  .map((source) => (
                    <option key={source.sha256} value={source.sha256}>
                      {source.filename} · {source.sha256.slice(0, 12)}
                    </option>
                  ))}
                {d.runs
                  .filter(
                    (x) =>
                      d.project.mode === "classification" &&
                      x.best != null &&
                      !active(x) &&
                      (x.architecture ?? "resnet18") === architecture,
                  )
                  .map((x) => (
                    <option key={x.id} value={"run-" + x.id}>
                      Run {x.id.slice(0, 8)} · {date(x.created)}
                    </option>
                  ))}
                {d.bundles
                  .filter((x) => x.architecture === architecture)
                  .map((x) => (
                    <option key={x.id} value={"zip-" + x.id}>
                      {x.filename} · {x.id.slice(0, 8)}
                    </option>
                  ))}
                {architecture !== "custom_cnn" && (
                  <option value="import">Import a local weights file…</option>
                )}
                {d.project.mode === "classification" && (
                  <option value="import-zip">Import a ModelFabric ZIP…</option>
                )}
              </select>
            </label>
            {editing && d.small_cnn && (
              <ArchitectureEditor
                project={d.project.id}
                draft={draft}
                template={d.small_cnn}
                update={setDraft}
                inspection={inspection}
                act={act}
                busy={busy}
              />
            )}
            {(weights === "import" || weights === "import-zip") && (
              <div className="actions">
                <input
                  ref={weightsPicker}
                  hidden
                  aria-label="Local weights file"
                  type="file"
                  accept={weights === "import-zip" ? ".zip" : ".pth,.pt"}
                  disabled={busy}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    e.target.value = "";
                    if (file) void importWeights(file);
                  }}
                />
                <button
                  type="button"
                  className="soft"
                  disabled={busy}
                  onClick={() => weightsPicker.current?.click()}
                >
                  {weights === "import-zip"
                    ? "Choose export ZIP"
                    : "Choose weights file"}
                </button>
              </div>
            )}
            {weightStatus && <p role="status">{weightStatus}</p>}
            {weightError && <p role="alert">{weightError}</p>}
            {selectedWeights && (
              <p>
                Project copy · SHA-256{" "}
                <code className="checksum">{selectedWeights.sha256}</code>
              </p>
            )}
            {sourceClasses &&
              (mismatch ? (
                <>
                  <p>
                    Class names or their order differ. Source:{" "}
                    {sourceClasses.join(", ")}. Project:{" "}
                    {d.project.classes.join(", ")}.
                  </p>
                  <label className="check">
                    <input
                      type="checkbox"
                      checked={replaceHead}
                      onChange={(e) => setReplaceHead(e.target.checked)}
                    />
                    Use a new output layer for the project classes
                  </label>
                </>
              ) : (
                <p>
                  Class names and order match. The trained output layer will be
                  reused.
                </p>
              ))}
            {d.project.mode === "detection" && selectedWeights && (
              <p>
                The detector will use a new box predictor for{" "}
                {d.project.classes.join(", ")} and background.
              </p>
            )}
            {d.project.mode === "detection" && weights === "random" && (
              <p>
                The detector and its ResNet-50 backbone will train from scratch.
              </p>
            )}
            {d.project.mode === "classification" && (
              <label>
                Layers to train
                <select
                  value={layers}
                  onChange={(e) => setLayers(e.target.value)}
                >
                  <option value="full">Full network</option>
                  <option value="output">Output layer only</option>
                </select>
              </label>
            )}
            <div className="line-fields">
              <label>
                Number of epochs
                <input
                  type="number"
                  required
                  min={1}
                  max={500}
                  value={epochs}
                  onChange={(e) => setEpochs(+e.target.value)}
                />
              </label>
              <label>
                Device
                <select
                  value={device}
                  onChange={(e) => setDevice(e.target.value)}
                >
                  <option value="auto">GPU when CUDA is available</option>
                  <option value="cpu">CPU</option>
                </select>
              </label>
              <label>
                Batch shuffle seed
                <input
                  type="number"
                  min="0"
                  max="2147483647"
                  value={seed}
                  onChange={(e) => setSeed(+e.target.value)}
                />
              </label>
            </div>
          </details>
          {d.split.blockers.map((b) => (
            <div className="next-action" key={b.code}>
              <p>{b.message}</p>
              <button
                type="button"
                className="soft"
                onClick={() => go(b.step, b.code === "classes" ? "browse" : "")}
              >
                {b.action}
              </button>
            </div>
          ))}
          <div className="actions">
            <button
              className="primary"
              disabled={
                busy || running || needsWeights || !!d.split.errors.length
              }
            >
              <Play />
              {d.runs.length ? "Start training" : "Train first model"}
            </button>
          </div>
        </form>
      </section>
      {bundle && (
        <TryImage
          key={bundle.id}
          endpoint={`projects/${d.project.id}/bundles/${bundle.id}/preview/image`}
          mode="classification"
          disabled={busy}
          bearingExample={false}
        />
      )}
      {d.project.mode === "classification" && <CompareRuns d={d} />}
      <Split d={d} />
      {r && (
        <>
          <section className="panel">
            <div className="section-title">
              <h2>Project experiments</h2>
            </div>
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Run</th>
                    <th>Architecture</th>
                    <th>Dataset version</th>
                    <th>Epochs</th>
                    <th>
                      {d.project.mode === "classification" ? "Accuracy" : "mAP"}
                    </th>
                    <th>Status</th>
                  </tr>
                </thead>
                <tbody>
                  {d.runs.map((x) => (
                    <tr
                      key={x.id}
                      className={x.id === r.id ? "selected-row" : ""}
                    >
                      <td>
                        <button
                          className="text-btn"
                          onClick={() => setId(x.id)}
                        >
                          {date(x.created)} · {x.id.slice(0, 4)}
                        </button>
                      </td>
                      <td>
                        {
                          architectureNames[
                            x.architecture ??
                              (d.project.mode === "classification"
                                ? "resnet18"
                                : "fasterrcnn_resnet50_fpn")
                          ]
                        }
                      </td>
                      <td>
                        <code>{x.version}</code>
                      </td>
                      <td>{x.history.length}</td>
                      <td>{percent(x.best)}</td>
                      <td>{status[x.status]}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}

function Overlay({ row, classes }: { row: Row; classes: string[] }) {
  const w = Math.max(row.width, row.height) / 150;
  return (
    <svg
      className="overlay"
      role="img"
      aria-label={row.name}
      viewBox={`0 0 ${row.width} ${row.height}`}
    >
      <image href={file(row.id)} width={row.width} height={row.height} />
      {[
        [row.truth, "#38dd9d"],
        [row.pred, "#ff914d"],
      ].map(
        ([list, color], k) =>
          Array.isArray(list) &&
          (list as Box[]).map((b, i) => (
            <g key={k + "-" + i}>
              <rect
                x={b.xyxy[0]}
                y={b.xyxy[1]}
                width={b.xyxy[2] - b.xyxy[0]}
                height={b.xyxy[3] - b.xyxy[1]}
                stroke={String(color)}
                strokeWidth={w}
                fill="none"
              />
              <text
                x={b.xyxy[0]}
                y={Math.max(w * 5, b.xyxy[1] + (k ? 5 : -1) * w)}
                fontSize={w * 5}
                fill={String(color)}
                stroke="black"
                strokeWidth={w * 0.7}
                paintOrder="stroke"
              >
                {classes[b.label]}
              </text>
            </g>
          )),
      )}
    </svg>
  );
}
function Results({
  data,
  history,
  edit,
  children,
}: {
  data: Result;
  history: Run["history"];
  edit: (id: string) => void;
  children: React.ReactNode;
}) {
  const [cell, setCell] = useState<number[] | null>(null),
    [onlyErrors, setOnlyErrors] = useState(true),
    [limit, setLimit] = useState(12);
  const [category, setCategory] = useState<"fn" | "fp" | null>(null);
  const examples = useRef<HTMLElement>(null);
  const training = data.training_summary;
  const selectedLoss = history.find((h) => h.epoch === training.selected_epoch)?.validation_loss;
  const counts = (set: typeof training.val) =>
    set ? `${set.correct} of ${set.total}` : "Not evaluated yet";
  const reveal = () =>
    requestAnimationFrame(() =>
      examples.current?.scrollIntoView({ block: "start" }),
    );
  const rows = data.rows.filter((r) =>
    category
      ? !!r[category]
      : cell
        ? r.truth === cell[0] && r.pred === cell[1]
        : !onlyErrors || (data.matrix ? r.truth !== r.pred : !!(r.fn || r.fp)),
  );
  return (
    <>
      <section className="panel">
        <div className="section-title">
          <h2>
            <BarChart3 />
            {data.part === "test" ? "Test evaluation" : "Validation results"}
          </h2>
          <small>{data.rows.length} images</small>
        </div>
        <h3>{data.explanation.headline}</h3>
        <p>Model architecture: {architectureNames[data.architecture] ?? data.architecture}</p>
        {data.definition && <details><summary>Saved architecture · {data.architecture_revision}</summary><pre>{JSON.stringify(data.definition,null,2)}</pre></details>}
        {data.source_weights && (
          <p>Starting weights: {data.source_weights.filename} · SHA-256 <code className="checksum">{data.source_weights.sha256}</code></p>
        )}
        <p>
          Trained for {training.completed_epochs}{" "}
          {training.completed_epochs === 1 ? "epoch" : "epochs"}
          {training.selected_epoch !== null && ` · Weights from epoch ${training.selected_epoch}`}
          {" · Validation: "}{counts(training.val)}{" · Test: "}{counts(training.test)}
          <br />
          {data.mode === "classification"
            ? "Counts show correctly labeled images in each set."
            : "Counts show images with no missed objects or false alarms."}
        </p>
        {selectedLoss != null && (
          <p>
            Among epochs with the best validation accuracy, this epoch had the
            lowest validation loss ({selectedLoss.toPrecision(4)}).
          </p>
        )}
        <div className="actions">
          {data.explanation.links.map((link, i) => (
            <button
              key={i}
              className="soft"
              disabled={!link.count}
              onClick={() => {
                setCell(
                  link.kind === "confusion"
                    ? [link.actual!, link.predicted!]
                    : null,
                );
                setCategory(link.kind === "confusion" ? null : link.kind);
                setLimit(12);
                reveal();
              }}
            >
              {link.text}
            </button>
          ))}
        </div>
        {data.explanation.absent.map((text) => (
          <p key={text}>{text}</p>
        ))}
        {data.comparison && (
          <p>
            On the same {data.rows.length} validation images, threshold{" "}
            {data.comparison.threshold} → {data.threshold}: missed objects{" "}
            {data.comparison.fn} →{" "}
            {data.rows.reduce((n, r) => n + (r.fn ?? 0), 0)}, false alarms{" "}
            {data.comparison.fp} →{" "}
            {data.rows.reduce((n, r) => n + (r.fp ?? 0), 0)}.
          </p>
        )}
      </section>
      {children}
      <details className="panel optional">
        <summary>Detailed metrics</summary>
        <div className="metrics">
          {Object.entries(data.summary).map(([k, v]) => (
            <div key={k}>
              <small>{metricNames[k]}</small>
              <b>{value(k, v)}</b>
            </div>
          ))}
        </div>
        <p>
          {data.device} · {data.size} × {data.size} · mean inference time after
          warm-up{!data.matrix ? " · threshold " + data.threshold : ""}
        </p>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>Class</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1</th>
                <th>Examples</th>
                {!data.matrix && (
                  <>
                    <th>Missed detections</th>
                    <th>False positives</th>
                    <th>mAP</th>
                  </>
                )}
              </tr>
            </thead>
            <tbody>
              {data.classes.map((c, i) => {
                const s = data.per[i];
                return (
                  <tr key={c}>
                    <td>{c}</td>
                    {["precision", "recall", "f1"].map((k) => (
                      <td key={k}>{percent(s[k])}</td>
                    ))}
                    <td>{s.support}</td>
                    {!data.matrix && (
                      <>
                        <td>{s.fn}</td>
                        <td>{s.fp}</td>
                        <td>{percent(s.map)}</td>
                      </>
                    )}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </details>
      {data.goals.length > 0 && (
        <section className="panel">
          <div className="section-title">
            <h2>
              <Target />
              Success criteria
            </h2>
          </div>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Criterion</th>
                  <th>Target</th>
                  <th>Result</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {data.goals.map((g, i) => (
                  <tr key={i}>
                    <td>
                      {metricNames[g.metric]} ·{" "}
                      {g.label === null ? "All classes" : data.classes[g.label]}
                    </td>
                    <td>
                      {g.metric === "latency" ? "≤" : "≥"}{" "}
                      {value(g.metric, g.target)}
                    </td>
                    <td>{value(g.metric, g.actual)}</td>
                    <td>
                      {g.passed === null
                        ? "Insufficient data"
                        : g.passed
                          ? "Met"
                          : "Unmet"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
      {data.matrix && (
        <details className="panel optional">
          <summary>Confusion matrix</summary>
          <p>
            Rows show actual labels and columns show predictions. Select a cell
            to see its images.
          </p>
          <div className="table-scroll">
            <table className="matrix">
              <thead>
                <tr>
                  <th>Actual / Predicted</th>
                  {data.classes.map((c) => (
                    <th key={c}>{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {data.matrix.map((r, i) => (
                  <tr key={i}>
                    <th>{data.classes[i]}</th>
                    {r.map((n, j) => (
                      <td key={j}>
                        <button
                          className={
                            (i === j ? "correct " : "") +
                            (cell?.[0] === i && cell[1] === j ? "picked" : "")
                          }
                          onClick={() => {
                            setCategory(null);
                            setCell([i, j]);
                            reveal();
                            setLimit(12);
                          }}
                        >
                          {n}
                        </button>
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
      <section className="panel" ref={examples}>
        <div className="section-title">
          <h2>
            Review images <em>{rows.length}</em>
          </h2>
          {cell || category ? (
            <button
              className="soft"
              onClick={() => {
                setCell(null);
                setCategory(null);
              }}
            >
              Clear selection
            </button>
          ) : (
            <label className="check">
              <input
                type="checkbox"
                checked={onlyErrors}
                onChange={(e) => setOnlyErrors(e.target.checked)}
              />
              Errors only
            </label>
          )}
        </div>
        {category && (
          <p>
            {category === "fn"
              ? "Images with missed objects"
              : "Images with false alarms"}
          </p>
        )}
        {cell && (
          <p>
            {data.classes[cell[0]]} → {data.classes[cell[1]]}
          </p>
        )}
        {!data.matrix && (
          <p>
            <span className="dot train" /> Ground truth　
            <span className="dot val" /> Prediction
          </p>
        )}
        <div className="examples">
          {rows.slice(0, limit).map((r) => (
            <figure key={r.id}>
              {data.matrix ? (
                <img src={file(r.id)} alt={r.name} />
              ) : (
                <Overlay row={r} classes={data.classes} />
              )}
              <figcaption>
                <b>{r.name}</b>
                <small>
                  {data.matrix
                    ? data.classes[r.truth as number] +
                      " → " +
                      data.classes[r.pred as number] +
                      " · " +
                      percent(r.score)
                    : "Missed detections " +
                      r.fn +
                      " · false positives " +
                      r.fp}
                </small>
                <button className="text-btn" onClick={() => edit(r.id)}>
                  Edit annotation
                </button>
              </figcaption>
            </figure>
          ))}
        </div>
        {!rows.length && <p>No matching images.</p>}
        {rows.length > limit && (
          <button className="soft" onClick={() => setLimit(limit + 12)}>
            Show more
          </button>
        )}
      </section>
    </>
  );
}
function RunEvaluation({ r, props }: { r: Run; props: StageProps }) {
  const { d, act, busy } = props,
    [threshold, setThreshold] = useState(r.threshold),
    [part, setPart] = useState(r.status === "exported" ? "test" : "val"),
    [data, setData] = useState<Result | null>(null),
    [error, setError] = useState("");
  useEffect(() => {
    if (r.status === "exported") setPart("test");
  }, [r.status]);
  useEffect(() => {
    let live = true;
    setData(null);
    setError("");
    api<Result>("runs/" + r.id + "/results/" + part)
      .then((x) => {
        if (live) setData(x);
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [r.id, r.status, part, r.history.length, r.threshold]);
  const op = (name: string) =>
    act(
      () => api("runs/" + r.id + "/" + name, "POST", { threshold }),
      name === "export"
        ? "Test evaluation and ONNX verification started"
        : "Validation started",
    );
  const controls = (
    <section className="panel">
      <div className="section-title">
        <h2>Model evaluation</h2>
        <span className="pill">{status[r.status]}</span>
      </div>
      {r.error && <p className="notice">{r.error}</p>}
      {d.project.mode === "detection" && (
        <p>
          A lower threshold shows more possible objects. Run validation to see
          how the number of misses and false alarms changes.
        </p>
      )}
      {d.project.mode === "detection" && (
        <div className="line-fields">
          <label>
            Confidence threshold
            <input
              type="number"
              min={0}
              max={1}
              step=".01"
              value={threshold}
              disabled={r.locked || active(r)}
              onChange={(e) => setThreshold(+e.target.value)}
            />
          </label>
          <button
            className="soft"
            disabled={
              busy || active(r) || r.locked || threshold < 0 || threshold > 1
            }
            onClick={() => op("validate")}
          >
            Run validation
          </button>
        </div>
      )}
      <div className="actions">
        {r.status === "exported" ? (
          <a className="primary" href={"/api/runs/" + r.id + "/download"}>
            <Download />
            Download model and report
          </a>
        ) : (
          <button
            className="primary"
            disabled={
              busy ||
              active(r) ||
              threshold !== r.threshold ||
              (!data && part === "val")
            }
            onClick={() => op("export")}
          >
            <CheckCircle2 />
            {r.locked
              ? "Retry export verification"
              : "Lock settings and evaluate on test set"}
          </button>
        )}
        {r.parity && (
          <small>ONNX Runtime · verified frames: {r.parity.frames}</small>
        )}
      </div>
      {!r.locked && (
        <p>
          The final check uses held-out images and locks these settings. The ZIP
          includes weights, the ONNX model, class names and an HTML report.
        </p>
      )}
    </section>
  );
  return (
    <>
      {d.version !== (r.dataset_version ?? r.version) && (
        <p className="notice">
          These results use the saved dataset from this experiment. Your current
          dataset has changed.
        </p>
      )}
      <div className="tabs">
        <button
          className={part === "val" ? "on" : ""}
          onClick={() => setPart("val")}
        >
          Validation
        </button>
        <button
          disabled={r.status !== "exported"}
          className={part === "test" ? "on" : ""}
          onClick={() => setPart("test")}
        >
          Test set
        </button>
      </div>
      {data ? (
        <Results
          key={r.id + part + data.threshold}
          data={data}
          history={r.history}
          edit={(id) => props.go(2, id)}
        >
          <TryImage
            key={r.id + "-" + data.threshold}
            endpoint={`runs/${r.id}/preview/image`}
            mode={data.mode}
            bearingExample={["bearing", "legacy-bearing"].includes(d.project.template ?? "")}
            disabled={active(r)}
          />
          {controls}
        </Results>
      ) : (
        <>
          {controls}
          <p>{error || "Loading results…"}</p>
        </>
      )}
    </>
  );
}
export function Evaluation(props: StageProps) {
  const { d, go } = props,
    [id, setId] = useState(props.runId),
    runs = d.runs.filter((r) => r.best !== null),
    r = runs.find((x) => x.id === id) ?? runs[0];
  return (
    <div className="stack">
      {r ? (
        <>
          <section className="panel">
            <label>
              Experiment
              <select value={r.id} onChange={(e) => setId(e.target.value)}>
                {runs.map((x) => (
                  <option key={x.id} value={x.id}>
                    {date(x.created)} · {x.id.slice(0, 6)} · {x.version}
                  </option>
                ))}
              </select>
            </label>
          </section>
          <RunEvaluation key={r.id} r={r} props={props} />
        </>
      ) : (
        <section className="panel empty">
          <Activity />
          <h2>Train a model first</h2>
          <p>
            Metrics and example errors appear after the first completed epoch.
          </p>
          <button className="soft" onClick={() => go(3)}>
            Go to training
          </button>
        </section>
      )}
    </div>
  );
}

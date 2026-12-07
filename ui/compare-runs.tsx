import { Overlay } from "./detection-overlay";
import { useEffect, useState } from "react";
import {
  active,
  api,
  architectureNames,
  Detail,
  file,
  percent,
  Result,
  Run,
} from "./types";

const version = (r: Run) => r.dataset_version ?? r.version;
const runLabel = (r: Run, detection: boolean) =>
  `${architectureNames[r.architecture ?? (detection ? "fasterrcnn_resnet50_fpn" : "resnet18")]} · ${r.id.slice(0, 8)}`;

function Comparison({ left, right, d }: { left: Run; right: Run; d: Detail }) {
  const detection = d.project.mode === "detection";
  type ComparisonResult = Pick<
    Result,
    "rows" | "summary" | "classes" | "device" | "threshold" | "size"
  > & { explanation?: Result["explanation"] };
  const [results, setResults] = useState<ComparisonResult[]>([]);
  const [error, setError] = useState("");
  const [image, setImage] = useState("");
  useEffect(() => {
    let live = true;
    const request = detection
      ? api<ComparisonResult[]>(
          `projects/${d.project.id}/compare-detections?left=${left.id}&right=${right.id}`,
        )
      : Promise.all(
          [left.id, right.id].map((id) =>
            api<Result>(`runs/${id}/results/val`),
          ),
        );
    request
      .then((data) => {
        if (live) setResults(data);
      })
      .catch((e) => {
        if (live) setError(e.message);
      });
    return () => {
      live = false;
    };
  }, [detection, d.project.id, left.id, right.id]);
  if (error) return <p role="alert">{error}</p>;
  if (!results.length) return <p role="status">Loading validation results…</p>;
  const [a, b] = results;
  const byId = new Map(b.rows.map((row) => [row.id, row]));
  if (
    a.rows.length !== b.rows.length ||
    a.rows.some((row) => !byId.has(row.id))
  ) {
    return <p role="alert">The saved validation images differ.</p>;
  }
  const different = a.rows.filter((row) =>
    detection
      ? JSON.stringify(row.pred) !== JSON.stringify(byId.get(row.id)?.pred)
      : row.pred !== byId.get(row.id)?.pred,
  );
  const differentIds = new Set(different.map((row) => row.id));
  const choices = detection
    ? [...different, ...a.rows.filter((row) => !differentIds.has(row.id))]
    : different;
  const selected = choices.find((row) => row.id === image);
  function source(r: Run) {
    if (r.config.parent_run) return "Run " + r.config.parent_run.slice(0, 8);
    if (r.config.bundle_id)
      return (
        d.bundles.find((m) => m.id === r.config.bundle_id)?.filename ??
        "Imported ZIP"
      );
    return (
      r.source_weights?.filename ??
      (r.config.random_init || r.architecture?.startsWith("custom_")
        ? "Random initialization"
        : "Torchvision pretrained weights")
    );
  }
  return (
    <>
      <p>
        Dataset {version(left)} · {a.rows.length} validation images
        {detection &&
          ` · Shared confidence threshold ${a.threshold} (higher saved threshold)`}
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Experiment</th>
              {[left, right].map((r) => (
                <th key={r.id}>{runLabel(r, detection)}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            <tr>
              <th>Starting weights</th>
              {[left, right].map((r) => (
                <td key={r.id}>{source(r)}</td>
              ))}
            </tr>
            <tr>
              <th>{detection ? "Validation mAP" : "Validation accuracy"}</th>
              {results.map((v, i) => (
                <td key={i}>
                  {detection
                    ? percent(v.summary.map)
                    : `${percent(v.summary.accuracy)} · ${v.explanation?.headline}`}
                </td>
              ))}
            </tr>
            {detection &&
              (["fn", "fp"] as const).map((metric) => (
                <tr key={metric}>
                  <th>
                    {metric === "fn" ? "Missed objects" : "False detections"}
                  </th>
                  {results.map((v, i) => (
                    <td key={i}>
                      {v.rows.reduce((n, row) => n + (row[metric] ?? 0), 0)}
                    </td>
                  ))}
                </tr>
              ))}
            <tr>
              <th>Inference time per image</th>
              {results.map((v, i) => (
                <td key={i}>
                  {v.summary.latency?.toFixed(1)} ms · {v.device} · {v.size} ×{" "}
                  {v.size}
                </td>
              ))}
            </tr>
            <tr>
              <th>Training time</th>
              {[left, right].map((r) => (
                <td key={r.id}>
                  {r.training_seconds == null
                    ? "Not recorded"
                    : r.training_seconds.toFixed(1) + " s"}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      {choices.length ? (
        <label>
          {detection
            ? `Inspect validation image (${different.length} with different predictions)`
            : `Different predictions (${different.length})`}
          <select value={image} onChange={(e) => setImage(e.target.value)}>
            <option value="">Choose an image</option>
            {choices.map((row) => (
              <option key={row.id} value={row.id}>
                {row.name}
                {detection && differentIds.has(row.id)
                  ? " · Predictions differ"
                  : ""}
              </option>
            ))}
          </select>
        </label>
      ) : (
        <p>All validation predictions agree.</p>
      )}
      {selected && detection && (
        <div>
          <p>Green boxes show annotations. Orange boxes show predictions.</p>
          <div className="detector-comparison">
            {[selected, byId.get(selected.id)!].map((row, i) => (
              <figure key={i}>
                <Overlay row={row} classes={a.classes} />
                <figcaption>
                  {runLabel([left, right][i], detection)} · {row.fn} missed ·{" "}
                  {row.fp} false
                </figcaption>
              </figure>
            ))}
          </div>
        </div>
      )}
      {selected && !detection && (
        <figure>
          <img
            className="trial-image"
            src={file(selected.id)}
            alt={selected.name}
          />
          <figcaption>
            {selected.name} · Actual: {a.classes[Number(selected.truth)]} ·{" "}
            {runLabel(left, detection)}: {a.classes[Number(selected.pred)]} ·{" "}
            {runLabel(right, detection)}:{" "}
            {b.classes[Number(byId.get(selected.id)?.pred)]}
          </figcaption>
        </figure>
      )}
    </>
  );
}

export function CompareRuns({ d }: { d: Detail }) {
  const detection = d.project.mode === "detection";
  const [first, setFirst] = useState(""),
    [second, setSecond] = useState("");
  const [open, setOpen] = useState(false);
  const finished = d.runs.filter((r) => r.best != null && !active(r));
  const counts = new Map<string, number>();
  for (const r of finished)
    counts.set(version(r), (counts.get(version(r)) ?? 0) + 1);
  const runs = finished.filter((r) => counts.get(version(r))! >= 2);
  const left = runs.find((r) => r.id === first) ?? runs[0];
  if (!left) return null;
  const others = runs.filter(
    (r) => r.id !== left.id && version(r) === version(left),
  );
  const right = others.find((r) => r.id === second) ?? others[0];
  return (
    <details
      className="panel optional"
      onToggle={(e) => setOpen(e.currentTarget.open)}
    >
      <summary>Compare experiments</summary>
      {open && (
        <>
          <div className="line-fields">
            <label>
              First experiment
              <select
                value={left.id}
                onChange={(e) => setFirst(e.target.value)}
              >
                {runs.map((r) => (
                  <option key={r.id} value={r.id}>
                    {runLabel(r, detection)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Second experiment
              <select
                value={right.id}
                onChange={(e) => setSecond(e.target.value)}
              >
                {others.map((r) => (
                  <option key={r.id} value={r.id}>
                    {runLabel(r, detection)}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <Comparison
            key={left.id + right.id}
            left={left}
            right={right}
            d={d}
          />
        </>
      )}
    </details>
  );
}

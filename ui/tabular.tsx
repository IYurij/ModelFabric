import { useEffect, useRef, useState } from "react";
import { Upload, Play, Download } from "lucide-react";
import {
  Act,
  Definition,
  StageProps as VisionProps,
  TableDetail,
  TableRun,
  api,
  date,
  status,
} from "./types";
import { ArchitectureEditor, useInspection } from "./architecture-editor";
import { ProgramEditor, InspectRow, TuneProgram } from "./weight-program";
type StageProps = Omit<VisionProps, "d"> & { d: TableDetail };

type Columns = {
  target: string;
  features: string[];
  task: "classification" | "regression";
  group: string | null;
  unit: string;
};
type Preview = {
  filename: string;
  sha256: string;
  headers: string[];
  count: number;
  sample: { line: number; values: string[] }[];
  numeric: string[];
};
export type Dataset = Preview & {
  revision: number;
  columns: Columns | null;
  split: null | {
    counts: Record<string, number>;
    groups: number;
    mean: number[];
    scale: number[];
    classes: string[];
  };
};
type Score = {
  encoder?: string;
  origin?: {
    method: string;
    parameters: number;
    model?: string;
    candidate?: number;
    budget?: number;
    proposal_seconds?: number;
    requests_used?: number;
    session_seconds?: number;
    source_run?: string;
  };
  program?: unknown;
  epochs?: number;
  filename: string;
  target: string;
  task: Columns["task"];
  unit: string;
  features: string[];
  metrics: { correct?: number; baseline?: number; mae?: number };
  comparison: { correct?: number; mae?: number } | null;
  rows: {
    line: number;
    values: number[];
    truth: string | number;
    predicted: string | number;
    other: string | number | null;
  }[];
};
const algorithms: Record<string, string> = {
  majority: "Majority class",
  logistic: "Logistic regression",
  linear: "Linear regression",
  dense: "Dense network",
  wsp: "Program weights (WSP / iWSP)",
  wsp_tuned: "Fine-tuned programmed weights",
  random_tuned: "Random initialization",
};
const template: Definition = {
  version: 1,
  blocks: [
    { type: "Dense", units: 16 },
    { type: "ReLU" },
    { type: "Dense", units: "classes" },
  ],
};
const number = (v: number) =>
  v.toLocaleString("en-US", { maximumSignificantDigits: 7 });
const runName = (r: TableRun) =>
  (algorithms[r.architecture ?? ""] ?? "Model") +
  " · " +
  date(r.created) +
  " · " +
  r.id.slice(0, 6);

function Sample({ data }: { data: Preview }) {
  return (
    <>
      <p>
        {data.filename} · {data.count.toLocaleString("en-US")} rows ·{" "}
        {data.headers.length} columns
      </p>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>CSV row</th>
              {data.headers.map((h) => (
                <th key={h}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.sample.map((r) => (
              <tr key={r.line}>
                <th>{r.line}</th>
                {r.values.map((v, i) => (
                  <td key={i}>{v}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
function ColumnForm({
  data,
  act,
  busy,
  url,
  go,
}: {
  data: Dataset;
  act: Act;
  busy: boolean;
  url: string;
  go: StageProps["go"];
}) {
  const [cfg, set] = useState<Columns>(
    data.columns ?? {
      features: [],
      target: "",
      task: "classification",
      group: null,
      unit: "",
    },
  );
  function change(v: Partial<Columns>) {
    set((current) => {
      const next = { ...current, ...v };
      next.features = next.features.filter(
        (h) => h !== next.target && h !== next.group,
      );
      return next;
    });
  }
  return (
    <form
      className="panel stack"
      onSubmit={async (e) => {
        e.preventDefault();
        if (
          await act(
            () =>
              api(url + "/columns", "PUT", {
                revision: data.revision,
                columns: cfg,
              }),
            "Columns and split saved",
          )
        )
          go(2);
      }}
    >
      <h2>Choose what to predict</h2>
      <div className="line-fields">
        <label>
          Prediction type
          <select
            aria-label="Prediction type"
            value={cfg.task}
            onChange={(e) =>
              change({
                task: e.target.value as Columns["task"],
                target: "",
                unit: "",
              })
            }
          >
            <option value="classification">Class label</option>
            <option value="regression">Numeric value</option>
          </select>
        </label>
        <label>
          Target column
          <select
            aria-label="Target column"
            required
            value={cfg.target}
            onChange={(e) => change({ target: e.target.value })}
          >
            <option value="">Choose target</option>
            {(cfg.task === "regression" ? data.numeric : data.headers)
              .filter((h) => h !== cfg.group)
              .map((h) => (
                <option key={h}>{h}</option>
              ))}
          </select>
        </label>
        {cfg.task === "regression" && (
          <label>
            Target unit (optional)
            <input
              value={cfg.unit}
              placeholder="e.g. mm"
              onChange={(e) => change({ unit: e.target.value })}
            />
          </label>
        )}
        <label>
          Group related rows by
          <select
            aria-label="Group related rows by"
            value={cfg.group ?? ""}
            onChange={(e) => change({ group: e.target.value || null })}
          >
            <option value="">Independent rows</option>
            {data.headers
              .filter((h) => h !== cfg.target)
              .map((h) => (
                <option key={h}>{h}</option>
              ))}
          </select>
        </label>
      </div>
      <fieldset>
        <legend>Numeric input features</legend>
        <div className="actions">
          {data.numeric
            .filter((h) => h !== cfg.target && h !== cfg.group)
            .map((h) => (
              <label className="check" key={h}>
                <input
                  type="checkbox"
                  checked={cfg.features.includes(h)}
                  onChange={(e) =>
                    change({
                      features: e.target.checked
                        ? [...cfg.features, h]
                        : cfg.features.filter((x) => x !== h),
                    })
                  }
                />
                {h}
              </label>
            ))}
        </div>
        {!data.numeric.some((h) => h !== cfg.target && h !== cfg.group) && (
          <p>
            Include a column with a number in every row to use it as an input.
          </p>
        )}
      </fieldset>
      {cfg.features.length > 0 && (
        <p>Model input order · {cfg.features.join(" → ")}</p>
      )}
      <div>
        <button
          className="primary"
          disabled={busy || !cfg.target || !cfg.features.length}
        >
          Save columns &amp; view split
        </button>
      </div>
    </form>
  );
}
function DataPage({ d, act, busy, go }: StageProps) {
  const data = d.table,
    url = "projects/" + d.project.id + "/table",
    input = useRef<HTMLInputElement>(null);
  const [pending, setPending] = useState<{
    file: File;
    preview: Preview;
  } | null>(null);
  async function choose(file: File) {
    setPending(null);
    await act(async () => {
      const form = new FormData();
      form.append("file", file);
      setPending({
        file,
        preview: await api<Preview>(url + "/preview", "POST", form),
      });
    });
  }
  return (
    <div className="stack">
      <section className="panel stack">
        <div className="section-title">
          <h2>CSV dataset</h2>
          <button
            className="soft"
            disabled={busy}
            onClick={() => input.current?.click()}
          >
            <Upload size={16} /> Choose CSV
          </button>
        </div>
        <input
          type="file"
          hidden
          aria-label="CSV file"
          ref={input}
          accept=".csv,text/csv"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f) void choose(f);
          }}
        />
        {pending ? (
          <>
            <h3>Preview before import</h3>
            <Sample data={pending.preview} />
            {data && (
              <p>
                Importing a different CSV replaces the project dataset. Previous
                runs keep their saved data.
              </p>
            )}
            <div className="actions">
              <button
                className="primary"
                disabled={busy}
                onClick={() =>
                  act(async () => {
                    const form = new FormData();
                    form.append("file", pending.file);
                    await api(
                      url + "/import?revision=" + (data?.revision ?? 0),
                      "POST",
                      form,
                    );
                    setPending(null);
                  }, "CSV imported")
                }
              >
                Import CSV
              </button>
              <button className="soft" onClick={() => setPending(null)}>
                Cancel
              </button>
            </div>
          </>
        ) : data ? (
          <Sample data={data} />
        ) : (
          <p>
            Choose a UTF-8 CSV with column names in the first row. You can also
            download the{" "}
            <a href="/examples/tabular-xor.csv" download>
              XOR example CSV
            </a>
            .
          </p>
        )}
      </section>
      {!pending && data && (
        <ColumnForm
          key={data.revision}
          data={data}
          {...{ url, act, busy, go }}
        />
      )}
    </div>
  );
}
function TrainPage({ d, go, busy, act }: StageProps) {
  const data = d.table,
    cols = data?.columns,
    split = data?.split,
    reg = cols?.task === "regression";
  const [algorithm, choose] = useState(
      d.project.weight_example ? "wsp" : reg ? "linear" : "logistic",
    ),
    [draft, edit] = useState<Definition>(
      d.project.custom_architecture ?? template,
    );
  const inspection = useInspection(
    d.project.id,
    split?.classes.length ?? 0,
    algorithm === "dense" ? draft : null,
  );
  if (!data || !cols || !split)
    return (
      <section className="panel">
        <h2>Prepare the data</h2>
        <p>Import a CSV and choose the target and input columns.</p>
        <button className="primary" onClick={() => go(1)}>
          Open CSV &amp; columns
        </button>
      </section>
    );
  const running = d.runs.find((r) => r.status === "training");
  return (
    <div className="stack">
      <section className="panel stack">
        <h2>Training data</h2>
        <p>
          {data.filename} · predicting {cols.target} from{" "}
          {cols.features.join(", ")}
        </p>
        <div className="actions">
          {Object.entries(split.counts).map(([k, v]) => (
            <span className="pill" key={k}>
              {
                (
                  {
                    train: "Training",
                    val: "Validation",
                    test: "Held-out test",
                  } as Record<string, string>
                )[k]
              }{" "}
              · {v} rows
            </span>
          ))}
        </div>
        <p>
          {cols.group
            ? split.groups + " groups kept together by " + cols.group + "."
            : "Rows are split independently."}{" "}
          Split seed 42. Normalization uses training rows.
        </p>
        <details>
          <summary>Feature normalization</summary>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th>Feature</th>
                  <th>Training mean</th>
                  <th>Scale</th>
                </tr>
              </thead>
              <tbody>
                {cols.features.map((h, i) => (
                  <tr key={h}>
                    <td>{h}</td>
                    <td>{number(split.mean[i])}</td>
                    <td>{number(split.scale[i])}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      </section>
      <section className="panel stack">
        <h2>Train a model</h2>
        <label>
          Algorithm
          <select
            aria-label="Algorithm"
            value={algorithm}
            onChange={(e) => choose(e.target.value)}
          >
            {(reg
              ? ["linear", "wsp"]
              : ["majority", "logistic", "dense", "wsp"]
            ).map((a) => (
              <option key={a} value={a}>
                {algorithms[a]}
              </option>
            ))}
          </select>
        </label>
        {algorithm === "majority" && (
          <p>Always predicts the most frequent class in the training rows.</p>
        )}
        {algorithm === "dense" && (
          <ArchitectureEditor
            features={cols.features.length}
            draft={draft}
            template={template}
            update={edit}
            inspection={inspection}
            project={d.project.id}
            busy={busy}
            act={act}
          />
        )}
        {running ? (
          <button className="soft" onClick={() => go(3, running.id)}>
            Open running experiment
          </button>
        ) : algorithm === "wsp" ? (
          <ProgramEditor
            key={data.revision}
            project={d.project.id}
            {...{ data, act, busy }}
            open={(id) => go(3, id)}
          />
        ) : (
          <div>
            <button
              className="primary"
              disabled={busy || (algorithm === "dense" && !inspection?.info)}
              onClick={async () => {
                let key = "";
                if (
                  await act(async () => {
                    key = (
                      await api<TableRun>(
                        "projects/" + d.project.id + "/table/train",
                        "POST",
                        {
                          algorithm,
                          revision: data.revision,
                          definition: algorithm === "dense" ? draft : null,
                        },
                      )
                    ).id;
                  })
                )
                  go(3, key);
              }}
            >
              <Play size={16} /> Train model
            </button>
          </div>
        )}
      </section>
    </div>
  );
}

function RowForm({
  id,
  result,
  act,
  busy,
}: {
  id: string;
  result: Score;
  act: Act;
  busy: boolean;
}) {
  const [values, set] = useState<string[]>(result.features.map(() => "")),
    [prediction, show] = useState<string | number | null>(null);
  return (
    <form
      className="panel stack"
      onSubmit={(e) => {
        e.preventDefault();
        void act(async () => {
          const row = Object.fromEntries(
            result.features.map((h, i) => [h, values[i]]),
          );
          show(
            (
              await api<{ prediction: string | number }>(
                "table-runs/" + id + "/predict",
                "POST",
                row,
              )
            ).prediction,
          );
        });
      }}
    >
      <h2>Try a row</h2>
      <div className="line-fields">
        {result.features.map((h, i) => (
          <label key={h}>
            {h}
            <input
              required
              type="number"
              step="any"
              value={values[i]}
              onChange={(e) => {
                set(values.map((v, j) => (i === j ? e.target.value : v)));
                show(null);
              }}
            />
          </label>
        ))}
      </div>
      <div>
        <button className="primary" disabled={busy}>
          Predict row
        </button>
      </div>
      {prediction !== null && (
        <output>
          {result.target} ·{" "}
          {typeof prediction === "number" ? number(prediction) : prediction}{" "}
          {result.unit}
        </output>
      )}
    </form>
  );
}
type Benchmark = {
  rows: number;
  entries: {
    id: string;
    algorithm: string;
    metrics: Score["metrics"];
    steps: number | null;
    seconds: number | null;
    origin: Score["origin"];
    errors: {
      line: number;
      actual: string | number;
      prediction: string | number;
    }[];
  }[];
};

function ComparisonTable({ run, part }: { run: string; part: string }) {
  const [opened, open] = useState(false),
    [report, set] = useState<Benchmark | null>(null),
    [error, fail] = useState("");
  useEffect(() => {
    if (!opened) return;
    let live = true;
    api<Benchmark>("table-runs/" + run + "/benchmark?part=" + part)
      .then((r) => {
        if (live) set(r);
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [run, part, opened]);
  return (
    <details onToggle={(e) => open(e.currentTarget.open)}>
      <summary>Compare all methods on this split</summary>
      {error && <p role="alert">{error}</p>}
      {report && (
        <>
          <p>
            {report.rows} {part === "val" ? "validation" : "held-out test"}{" "}
            rows. Times cover the local build and any export verification.
            Proposal generation is timed separately.
          </p>
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  {[
                    "Experiment",
                    "Quality",
                    "Optimizer steps",
                    "Seconds",
                    "Proposal",
                    "Example errors (actual → predicted)",
                  ].map((s) => (
                    <th key={s}>{s}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {report.entries.map((e) => (
                  <tr key={e.id}>
                    <th>
                      {algorithms[e.algorithm]} · {e.id.slice(0, 6)}
                    </th>
                    <td>
                      {e.metrics.correct === undefined
                        ? "MAE " + number(e.metrics.mae!)
                        : e.metrics.correct + " / " + report.rows}
                    </td>
                    <td>{e.steps ?? "Unrecorded"}</td>
                    <td>{e.seconds?.toFixed(3) ?? "Unrecorded"}</td>
                    <td>
                      {e.origin?.candidate
                        ? (e.origin.requests_used ?? e.origin.candidate) +
                          " requests of " +
                          e.origin.budget +
                          " · " +
                          (e.origin.session_seconds ??
                            e.origin.proposal_seconds) +
                          " s"
                        : "—"}
                    </td>
                    <td>
                      {e.errors
                        .map(
                          (r) =>
                            "Row " +
                            r.line +
                            " · " +
                            r.actual +
                            " → " +
                            r.prediction,
                        )
                        .join(", ") || "None"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </details>
  );
}

function ScoredRun({
  run,
  otherRuns,
  act,
  busy,
  project,
  currentRevision,
  open,
}: {
  run: TableRun;
  otherRuns: TableRun[];
  act: Act;
  busy: boolean;
  project: string;
  currentRevision?: number;
  open: (id: string) => void;
}) {
  const [part, select] = useState("val"),
    [other, compare] = useState(""),
    [changed, filter] = useState(false),
    [page, jump] = useState(0);
  const [answer, set] = useState<Score | null>(null),
    [error, fail] = useState("");
  const [inspected, inspect] = useState<{
    line: number;
    row: Record<string, number>;
  } | null>(null);
  useEffect(() => {
    let live = true;
    set(null);
    inspect(null);
    fail("");
    jump(0);
    api<Score>(
      "table-runs/" + run.id + "/results?part=" + part + "&compare=" + other,
    )
      .then((r) => {
        if (live) set(r);
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [run.id, part, other]);
  const comparisonRun = otherRuns.find((r) => r.id === other);
  const rows =
    answer?.rows.filter((r) => !other || !changed || r.predicted !== r.other) ??
    [];
  return (
    <>
      <section className="panel stack">
        <div className="section-title">
          <h2>
            {part === "val" ? "Validation results" : "Held-out test results"}
          </h2>
          <a
            className="soft"
            href={"/api/table-runs/" + run.id + "/export"}
            download
          >
            <Download size={16} /> Export pipeline ZIP
          </a>
        </div>
        <div className="actions">
          <button
            className="soft"
            disabled={part === "val"}
            onClick={() => select("val")}
          >
            View validation
          </button>
          <button
            className="soft"
            disabled={part === "test"}
            onClick={() => select("test")}
          >
            Evaluate held-out test
          </button>
        </div>
        <label>
          Compare on the same rows
          <select
            aria-label="Compare on the same rows"
            value={other}
            onChange={(e) => {
              compare(e.target.value);
              filter(!!e.target.value);
            }}
          >
            <option value="">Choose another run</option>
            {otherRuns
              .filter(
                (r) =>
                  r.id !== run.id &&
                  r.status === "ready" &&
                  r.version === run.version,
              )
              .map((r) => (
                <option value={r.id} key={r.id}>
                  {runName(r)}
                </option>
              ))}
          </select>
        </label>
        {error && <p role="alert">{error}</p>}
        {!answer && !error && <p>Reading saved results…</p>}
        {answer && (
          <>
            <p>
              {answer.filename} · {answer.rows.length}{" "}
              {part === "val" ? "validation" : "test"} rows
            </p>
            <h3>
              {answer.task === "classification"
                ? answer.metrics.correct +
                  " of " +
                  answer.rows.length +
                  " correct"
                : "Mean absolute error · " +
                  number(answer.metrics.mae!) +
                  " " +
                  answer.unit}
            </h3>
            {run.optimizer_steps !== undefined && (
              <p>
                {run.optimizer_steps} optimizer steps ·{" "}
                {run.elapsed_seconds?.toFixed(3)} s to build
                {answer.origin ? " and verify" : ""}
                {answer.epochs ? " · " + answer.epochs + " epochs" : ""}
              </p>
            )}
            {answer.origin && (
              <>
                <p>
                  {answer.origin.method} · {answer.origin.parameters} parameters
                  {answer.origin.model &&
                    " · " +
                      answer.origin.model +
                      " · candidate " +
                      answer.origin.candidate +
                      " of " +
                      answer.origin.budget +
                      " · " +
                      answer.origin.proposal_seconds +
                      " s to propose"}
                  . ONNX Runtime verification passed.
                </p>
                <details>
                  <summary>
                    {answer.epochs
                      ? "Starting program and initialization"
                      : "Saved weight program and origin"}
                  </summary>
                  <pre>
                    {JSON.stringify(
                      { origin: answer.origin, program: answer.program },
                      null,
                      2,
                    )}
                  </pre>
                </details>
                {run.architecture === "wsp" &&
                  run.table_revision === currentRevision && (
                    <TuneProgram
                      {...{ act, busy, project, open }}
                      id={run.id}
                      revision={run.table_revision}
                    />
                  )}
              </>
            )}
            {answer.task === "classification" && (
              <p>
                Majority-class baseline · {answer.metrics.baseline} of{" "}
                {answer.rows.length} correct
              </p>
            )}
            {answer.comparison && (
              <p>
                Comparison run ·{" "}
                {answer.task === "regression"
                  ? "Mean absolute error " +
                    number(answer.comparison.mae!) +
                    " " +
                    answer.unit
                  : answer.comparison.correct +
                    " of " +
                    answer.rows.length +
                    " correct"}
                {comparisonRun?.optimizer_steps !== undefined &&
                  " · " +
                    comparisonRun.optimizer_steps +
                    " optimizer steps · " +
                    comparisonRun.elapsed_seconds?.toFixed(3) +
                    " s"}
              </p>
            )}
            <ComparisonTable key={part} run={run.id} part={part} />
            {other && (
              <label className="check">
                <input
                  type="checkbox"
                  checked={changed}
                  onChange={(e) => {
                    filter(e.target.checked);
                    jump(0);
                  }}
                />
                Show only changed predictions (
                {answer.rows.filter((r) => r.predicted !== r.other).length})
              </label>
            )}
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "CSV row",
                      ...answer.features,
                      "Actual",
                      "Prediction",
                      ...(other ? ["Comparison"] : []),
                    ].map((h, i) => (
                      <th key={i}>{h}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {rows.slice(page * 25, page * 25 + 25).map((r) => (
                    <tr key={r.line}>
                      <th>
                        {answer.origin ? (
                          <button
                            className="soft"
                            onClick={() =>
                              inspect({
                                line: r.line,
                                row: Object.fromEntries(
                                  answer.features.map((h, i) => [
                                    h,
                                    r.values[i],
                                  ]),
                                ),
                              })
                            }
                          >
                            Inspect row {r.line}
                          </button>
                        ) : (
                          r.line
                        )}
                      </th>
                      {r.values.map((v, i) => (
                        <td key={i}>{number(v)}</td>
                      ))}
                      {[r.truth, r.predicted, ...(other ? [r.other] : [])].map(
                        (v, i) => (
                          <td key={i}>
                            {typeof v === "number" ? number(v) : v}
                          </td>
                        ),
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            {rows.length > 25 && (
              <div className="actions">
                <button
                  className="soft"
                  disabled={!page}
                  onClick={() => jump(page - 1)}
                >
                  Previous
                </button>
                <span>
                  Page {page + 1} of {Math.ceil(rows.length / 25)}
                </span>
                <button
                  className="soft"
                  disabled={(page + 1) * 25 >= rows.length}
                  onClick={() => jump(page + 1)}
                >
                  Next
                </button>
              </div>
            )}
          </>
        )}
      </section>
      {answer && inspected && (
        <InspectRow
          key={inspected.line}
          id={run.id}
          {...inspected}
          stripes={!!answer.encoder}
        />
      )}
      {answer && <RowForm id={run.id} result={answer} act={act} busy={busy} />}
    </>
  );
}
function ResultsPage({ d, go, runId, act, busy }: StageProps) {
  const run = d.runs.find((r) => r.id === runId) ?? d.runs[0];
  if (!run)
    return (
      <section className="panel">
        <h2>No trained models yet</h2>
        <button className="primary" onClick={() => go(2)}>
          Go to training
        </button>
      </section>
    );
  return (
    <div className="stack">
      <section className="panel stack">
        <label>
          Saved experiment
          <select
            aria-label="Saved experiment"
            value={run.id}
            onChange={(e) => go(3, e.target.value)}
          >
            {d.runs.map((r) => (
              <option key={r.id} value={r.id}>
                {runName(r)}
              </option>
            ))}
          </select>
        </label>
        <p>
          Dataset revision {run.table_revision}.{" "}
          {run.table_revision !== d.table?.revision
            ? "This run uses the data and column choices saved at training time."
            : ""}
        </p>
        {run.status !== "ready" && (
          <p role="status">
            {status[run.status] ?? run.status} ·{" "}
            {run.error ?? algorithms[run.architecture ?? ""]}
          </p>
        )}
        {run.status === "training" && (
          <button
            className="soft"
            onClick={() =>
              act(() => api("runs/" + run.id + "/stop", "POST", {}))
            }
          >
            Stop training
          </button>
        )}
      </section>
      {run.status === "ready" && (
        <ScoredRun
          key={run.id}
          run={run}
          otherRuns={d.runs}
          project={d.project.id}
          currentRevision={d.table?.revision}
          open={(id) => go(3, id)}
          act={act}
          busy={busy}
        />
      )}
    </div>
  );
}
export function Tabular(props: StageProps & { step: number }) {
  return props.step === 1 ? (
    <DataPage {...props} />
  ) : props.step === 2 ? (
    <TrainPage {...props} />
  ) : (
    <ResultsPage {...props} />
  );
}

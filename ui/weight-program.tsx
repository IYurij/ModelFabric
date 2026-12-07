import { useState, useEffect, useRef } from "react";
import { Act, api, TableRun } from "./types";
import type { Dataset } from "./tabular";

type Controls = { act: Act; busy: boolean };
type Layer = {
  type: "ReLU" | "Dense";
  weights?: number[][];
  bias?: number[];
  names?: string[];
};
type Program = { layers: Layer[] };
type Candidate = {
  number: number;
  status: string;
  error?: string;
  program: Program;
  quality: { mae?: number; correct?: number; rows: number };
  parent?: number;
  appeared: number[];
  resolved: number[];
  changes: { path: string; before: unknown; after: unknown }[];
  seconds: number;
};
type Session = {
  id: string;
  model: string;
  budget: number;
  candidates: Candidate[];
};
const pretty = (x: unknown) => JSON.stringify(x, null, 2);
const examples = {
  affine: "One weight and a bias",
  xor: "XOR with two layers",
  stripes: "Directional stripe filters",
  iris: "Iris species comparison",
};

export function WeightExamples({
  act,
  busy,
  open,
}: Controls & { open: (id: string) => void }) {
  const [kind, set] = useState("affine");
  return (
    <details className="panel">
      <summary>Weight programming examples</summary>
      <p>Start a separate project with data and editable weights.</p>
      <div className="actions">
        <label>
          Example
          <select
            aria-label="Example"
            value={kind}
            onChange={(e) => set(e.target.value)}
          >
            {Object.entries(examples).map(([k, v]) => (
              <option key={k} value={k}>
                {v}
              </option>
            ))}
          </select>
        </label>
        <button
          disabled={busy}
          className="soft"
          onClick={async () => {
            let id = "";
            if (
              await act(async () => {
                id = (await api<{ id: string }>("wsp/examples/" + kind, "POST"))
                  .id;
              })
            )
              open(id);
          }}
        >
          Open example
        </button>
      </div>
    </details>
  );
}

function Candidates({
  base,
  revision,
  act,
  busy,
  accept,
}: Controls & { base: string; revision: number; accept: (s: string) => void }) {
  const [models, setModels] = useState<string[]>([]),
    [model, choose] = useState(""),
    [budget, limit] = useState(3),
    [all, history] = useState<Session[]>([]),
    [id, select] = useState(""),
    [error, fail] = useState("");
  const session = all.find((s) => s.id === id);
  const [requesting, setRequesting] = useState(false);
  const pending = session?.candidates.some((c) => c.status === "generating");
  function remember(s: Session) {
    history((old) => [s, ...old.filter((o) => o.id !== s.id)]);
    select(s.id);
  }
  useEffect(() => {
    let live = true;
    api<Session[]>(base + "/sessions?revision=" + revision)
      .then((s) => {
        if (live) {
          history(s);
          select(s[0]?.id ?? "");
        }
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [base, revision]);
  useEffect(() => {
    if (!pending) return;
    let active = true;
    const timer = window.setInterval(
      () =>
        api<Session[]>(base + "/sessions?revision=" + revision)
          .then((s) => {
            if (active) history(s);
          })
          .catch((e) => {
            if (active) fail(e.message);
          }),
      2500,
    );
    return () => {
      active = false;
      window.clearInterval(timer);
    };
  }, [pending, base, revision]);
  const generate = (loop: boolean) =>
    act(async () => {
      if (!session) return;
      let s = session;
      setRequesting(true);
      try {
        do {
          s = await api<Session>("wsp/sessions/" + s.id + "/next", "POST");
          remember(s);
        } while (
          loop &&
          s.candidates.length < s.budget &&
          s.candidates.at(-1)?.status === "ready"
        );
      } finally {
        setRequesting(false);
      }
    });
  return (
    <details>
      <summary>Local model proposals</summary>
      <div className="stack">
        {(pending || requesting) && (
          <p role="status">Waiting for local Ollama to finish this proposal…</p>
        )}
        <p>
          Ollama receives examples from training and feedback from validation.
          Review a candidate before saving its weights. Each request uses one
          place in the session budget.
        </p>
        <button
          className="soft"
          disabled={busy}
          onClick={() =>
            act(async () => {
              const m = await api<string[]>("wsp/local-models");
              setModels(m);
              choose(m[0] ?? "");
              if (!m.length)
                throw Error("Install a local model in Ollama first.");
            })
          }
        >
          Find local models
        </button>
        {models.length > 0 && (
          <div className="actions">
            <label>
              Local model
              <select
                aria-label="Local model"
                value={model}
                onChange={(e) => choose(e.target.value)}
              >
                {models.map((m) => (
                  <option key={m}>{m}</option>
                ))}
              </select>
            </label>
            <label>
              Candidate budget
              <select
                aria-label="Candidate budget"
                value={budget}
                onChange={(e) => limit(+e.target.value)}
              >
                {[1, 2, 3].map((n) => (
                  <option key={n}>{n}</option>
                ))}
              </select>
            </label>
            <button
              className="soft"
              disabled={busy}
              onClick={() =>
                act(async () =>
                  remember(
                    await api<Session>(base + "/sessions", "POST", {
                      revision,
                      model,
                      budget,
                    }),
                  ),
                )
              }
            >
              Start session
            </button>
          </div>
        )}
        {error && <p role="alert">{error}</p>}
        {all.length > 0 && (
          <label>
            Saved session
            <select
              aria-label="Saved session"
              value={id}
              onChange={(e) => select(e.target.value)}
            >
              {all.map((s) => (
                <option value={s.id} key={s.id}>
                  {s.model} · {s.id.slice(0, 6)}
                </option>
              ))}
            </select>
          </label>
        )}
        {session && (
          <>
            <p>
              {session.candidates.length} of {session.budget} requests used.
            </p>
            {session.candidates.map((c) => (
              <details key={c.number}>
                <summary>
                  Candidate {c.number} ·{" "}
                  {c.status === "ready"
                    ? c.quality.correct === undefined
                      ? "Validation MAE " + c.quality.mae?.toPrecision(4)
                      : c.quality.correct + " / " + c.quality.rows + " correct"
                    : c.status}
                </summary>
                {c.error && <p role="alert">{c.error}</p>}
                {c.status === "ready" && (
                  <>
                    <p>
                      Validated on {c.quality.rows} rows · {c.seconds} s
                    </p>
                    <pre>{pretty(c.program)}</pre>
                    {c.parent && (
                      <>
                        <p>
                          Compared with candidate {c.parent}. Newly incorrect
                          CSV rows · {c.appeared.join(", ") || "none"}.
                          Corrected rows · {c.resolved.join(", ") || "none"}.
                        </p>
                        <details>
                          <summary>
                            Changed weights and features ({c.changes.length})
                          </summary>
                          <pre>
                            {c.changes
                              .map(
                                (v) =>
                                  v.path +
                                  "  " +
                                  JSON.stringify(v.before) +
                                  " → " +
                                  JSON.stringify(v.after),
                              )
                              .join("\n") || "No changes."}
                          </pre>
                        </details>
                      </>
                    )}
                    <button
                      className="primary"
                      disabled={busy}
                      onClick={() => accept(session.id + ":" + c.number)}
                    >
                      Accept candidate {c.number}
                    </button>
                  </>
                )}
              </details>
            ))}
            {session.candidates.length < session.budget && (
              <div className="actions">
                <button
                  disabled={busy}
                  className="soft"
                  onClick={() => generate(false)}
                >
                  {session.candidates.length
                    ? "Request one revision"
                    : "Request proposal"}
                </button>
                {session.budget - session.candidates.length > 1 && (
                  <button
                    className="soft"
                    disabled={busy}
                    onClick={() => generate(true)}
                  >
                    Run remaining budget
                  </button>
                )}
              </div>
            )}
          </>
        )}
      </div>
    </details>
  );
}

export function ProgramEditor({
  project,
  data,
  act,
  busy,
  open,
}: Controls & { project: string; data: Dataset; open: (id: string) => void }) {
  const [draft, edit] = useState(""),
    [error, fail] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const base = "projects/" + project + "/wsp";
  useEffect(() => {
    let live = true;
    api<Program>(base + "/template?revision=" + data.revision)
      .then((p) => {
        if (live) edit(pretty(p));
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [base, data.revision]);
  async function save(candidate?: string) {
    let id = "";
    if (
      await act(async () => {
        id = (
          await api<TableRun>("projects/" + project + "/table/train", "POST", {
            revision: data.revision,
            algorithm: "wsp",
            ...(candidate ? { candidate } : { definition: JSON.parse(draft) }),
          })
        ).id;
      })
    )
      open(id);
  }
  let affine: Layer | undefined;
  try {
    const p = JSON.parse(draft);
    const layer = p?.layers?.[0];
    if (
      p?.layers?.length === 1 &&
      layer?.type === "Dense" &&
      layer.weights?.length === 1 &&
      Array.isArray(layer.weights[0]) &&
      layer.weights[0].length === 1 &&
      typeof layer.weights[0][0] === "number" &&
      layer.bias?.length === 1 &&
      typeof layer.bias[0] === "number"
    )
      affine = layer;
  } catch {}
  return (
    <div className="stack">
      <p>
        Enter weights in raw input units. Rows follow{" "}
        {data.columns!.features.join(", ")}.{" "}
        {data.split!.classes.length
          ? "Output scores follow " + data.split!.classes.join(", ") + "."
          : "The single output predicts " + data.columns!.target + "."}
      </p>
      {affine && (
        <div className="line-fields">
          {(["Weight", "Bias"] as const).map((label) => (
            <label key={label}>
              {label}
              <input
                type="number"
                step="any"
                key={
                  label === "Weight" ? affine!.weights![0][0] : affine!.bias![0]
                }
                defaultValue={
                  label === "Weight" ? affine!.weights![0][0] : affine!.bias![0]
                }
                onBlur={(e) => {
                  if (e.target.value === "") {
                    e.target.value = e.target.defaultValue;
                    return;
                  }
                  const p = JSON.parse(draft);
                  if (label === "Weight")
                    p.layers[0].weights[0][0] = +e.target.value;
                  else p.layers[0].bias[0] = +e.target.value;
                  edit(pretty(p));
                }}
              />
            </label>
          ))}
        </div>
      )}
      <label>
        Weight program (JSON)
        <textarea
          spellCheck={false}
          rows={10}
          value={draft}
          onChange={(e) => edit(e.target.value)}
        />
      </label>
      <div className="actions">
        <button
          type="button"
          className="soft"
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          Import program JSON
        </button>
        <input
          ref={input}
          type="file"
          hidden
          aria-label="Weight program file"
          accept=".json"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (f)
              void act(async () => {
                if (f.size > 250000)
                  throw Error("Choose a JSON file under 250 KB.");
                edit(await f.text());
              });
          }}
        />
        <button
          className="primary"
          disabled={busy || !draft}
          onClick={() => save()}
        >
          Save programmed model
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      <Candidates
        {...{ base, revision: data.revision, act, busy }}
        accept={(s) => void save(s)}
      />
    </div>
  );
}

type Output = { prediction: number | string; scores: number[] };
type Inspection = {
  outputs: string[];
  original: Output;
  modified: Output | null;
  responses: Record<string, number>;
  image?: string;
  label?: string;
  rotation?: number;
  noise?: number;
};
export function InspectRow({
  id,
  row,
  line,
  stripes,
}: {
  id: string;
  row: Record<string, number>;
  line: number;
  stripes: boolean;
}) {
  const [item, show] = useState<Inspection | null>(null),
    [disabled, disable] = useState(""),
    [error, fail] = useState("");
  const [file, choose] = useState<File | null>(null),
    [url, setUrl] = useState("");
  const upload = useRef<HTMLInputElement>(null);
  useEffect(() => {
    const src = file ? URL.createObjectURL(file) : "";
    setUrl(src);
    return () => {
      if (src) URL.revokeObjectURL(src);
    };
  }, [file]);
  const base = "table-runs/" + id;
  useEffect(() => {
    let live = true;
    show(null);
    fail("");
    const q = "?disabled=" + encodeURIComponent(disabled);
    const form = new FormData();
    if (file) form.append("file", file);
    (file
      ? api<Inspection>(base + "/stripe" + q, "POST", form)
      : stripes
        ? api<Inspection>(base + "/stripe" + q + "&line=" + line)
        : api<Inspection>(base + "/inspect" + q, "POST", row)
    )
      .then((r) => {
        if (live) show(r);
      })
      .catch((e) => {
        if (live) fail(e.message);
      });
    return () => {
      live = false;
    };
  }, [base, line, disabled, stripes, row, file]);
  return (
    <section className="panel stack">
      <h2>{file ? "Inspect " + file.name : "Inspect CSV row " + line}</h2>
      {stripes && (
        <div className="actions">
          <button className="soft" onClick={() => upload.current?.click()}>
            Try a stripe image
          </button>
          <input
            type="file"
            hidden
            ref={upload}
            accept="image/*"
            aria-label="Stripe image"
            onChange={(e) => {
              choose(e.target.files?.[0] ?? null);
              e.target.value = "";
            }}
          />
          {file && (
            <button className="soft" onClick={() => choose(null)}>
              Return to saved image
            </button>
          )}
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {item && (
        <>
          {url && <img src={url} alt={file?.name} width={128} />}{" "}
          {item.image && (
            <div>
              <img
                src={item.image}
                alt={item.label + " stripe fixture"}
                width={128}
                height={128}
              />
              <p>
                {item.label} source · rotation {item.rotation}° · noise{" "}
                {item.noise}
              </p>
            </div>
          )}
          <div className="actions">
            {Object.entries(item.responses).map(([k, v]) => (
              <span className="pill" key={k}>
                {k} · {v.toPrecision(4)}
              </span>
            ))}
          </div>
          <label>
            Disable a feature for this prediction
            <select
              aria-label="Disable a feature for this prediction"
              value={disabled}
              onChange={(e) => disable(e.target.value)}
            >
              <option value="">All features enabled</option>
              {Object.keys(item.responses).map((s) => (
                <option key={s}>{s}</option>
              ))}
            </select>
          </label>
          <p>
            Original · {item.original.prediction} · scores [
            {item.original.scores
              .map((n, i) => item.outputs[i] + " " + n.toPrecision(4))
              .join(", ")}
            ]
          </p>
          {item.modified && (
            <p>
              With {disabled} disabled · {item.modified.prediction} · scores [
              {item.modified.scores
                .map((n, i) => item.outputs[i] + " " + n.toPrecision(4))
                .join(", ")}
              ]
            </p>
          )}
        </>
      )}
    </section>
  );
}

export function TuneProgram({
  project,
  revision,
  id,
  act,
  busy,
  open,
}: Controls & {
  project: string;
  revision: number;
  id: string;
  open: (id: string) => void;
}) {
  const [epochs, set] = useState(20);
  async function launch(algorithm: string) {
    let key = "";
    if (
      await act(async () => {
        key = (
          await api<TableRun>("projects/" + project + "/table/train", "POST", {
            revision,
            algorithm,
            source_run: id,
            epochs,
          })
        ).id;
      })
    )
      open(key);
  }
  return (
    <details>
      <summary>Compare starting weights</summary>
      <p>
        Run both initializations with the same epoch count. Both use these
        layers, raw inputs, split, Adam optimizer and minibatch order (seed 42).
      </p>
      <label>
        Epochs
        <input
          type="number"
          min={1}
          max={500}
          value={epochs}
          onChange={(e) => set(+e.target.value)}
        />
      </label>
      <div className="actions">
        {[
          ["wsp_tuned", "Fine-tune programmed weights"],
          ["random_tuned", "Train from random weights"],
        ].map(([k, v]) => (
          <button
            key={k}
            className="soft"
            disabled={busy || epochs < 1 || epochs > 500}
            onClick={() => launch(k)}
          >
            {v}
          </button>
        ))}
      </div>
    </details>
  );
}

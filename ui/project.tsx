import { useState } from "react";
import { Plus, X, Save, Target, Trash2 } from "lucide-react";
import { Act, api, Goal, metricNames, Mode, modes, StudioProject } from "./types";

function goalDescription(goal: Goal, labels: string[]) {
  if (!Number.isFinite(goal.target))
    return "Enter the target you want this model to meet.";
  const target = Number((goal.target * 100).toFixed(2)) + "%";
  const name =
    goal.label === null ? "" : (labels[goal.label] ?? "selected class");
  switch (goal.metric) {
    case "recall":
      return name
        ? "Find at least " +
            target +
            " of actual examples labeled “" +
            name +
            "”."
        : "Find at least " +
            target +
            " of actual examples, averaged across classes.";
    case "precision":
      return name
        ? "At least " +
            target +
            " of predictions labeled “" +
            name +
            "” should be correct."
        : "Aim for at least " +
            target +
            " correct predictions, averaged across classes.";
    case "accuracy":
      return "Correctly label at least " + target + " of the images.";
    case "latency":
      return "Process one image in " + goal.target + " ms or less.";
    default:
      return (
        "Reach at least " +
        target +
        " on " +
        metricNames[goal.metric] +
        (name ? " for " + name : "") +
        "."
      );
  }
}
export function ProjectForm({
  initial,
  act,
  busy,
  onDone,
  close,
}: {
  initial?: StudioProject;
  act: Act;
  busy: boolean;
  onDone: (p: StudioProject) => void;
  close?: () => void;
}) {
  const [name, setName] = useState(initial?.name ?? ""),
    [mode, setMode] = useState<StudioProject["mode"]>(initial?.mode ?? "classification"),
    [classes, setClasses] = useState(initial?.classes.join("\n") ?? "");
  const [description, setDescription] = useState(initial?.description ?? ""),
    [decision, setDecision] = useState(initial?.decision ?? ""),
    [goals, setGoals] = useState<Goal[]>(initial?.goals ?? []);
  const labels = classes
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const update = (i: number, change: Partial<Goal>) =>
    setGoals(goals.map((g, k) => (k === i ? { ...g, ...change } : g)));
  return (
    <form
      className="panel project-form"
      onSubmit={async (e) => {
        e.preventDefault();
        let p: StudioProject | undefined;
        const ok = await act(
          async () => {
            p = await api<StudioProject>(
              initial ? "projects/" + initial.id : "projects",
              initial ? "PUT" : "POST",
              {
                name,
                mode,
                classes: mode === "tabular" ? [] : labels,
                description,
                decision,
                goals: mode === "tabular" ? [] : goals,
              },
            );
          },
          initial ? "Changes saved" : "Project created",
        );
        if (ok && p) onDone(p);
      }}
    >
      <div className="section-title">
        <h2>{initial ? "Problem definition" : "New project"}</h2>
        {close && (
          <button
            type="button"
            className="icon"
            aria-label="Close"
            onClick={close}
          >
            <X />
          </button>
        )}
      </div>
      <fieldset>
        <legend>What should the model tell you?</legend>
        <div className="mode-picker">
          {(["classification", "detection"] as Mode[]).map((m) => (
            <button
              type="button"
              disabled={initial?.mode === "tabular"}
              aria-pressed={mode === m}
              className={mode === m ? "chosen" : ""}
              key={m}
              onClick={() => {
                setMode(m);
                setGoals(
                  goals.filter(
                    (g) =>
                      g.metric !==
                      (m === "classification" ? "map" : "accuracy"),
                  ),
                );
              }}
            >
              <span className="task-illustration">
                <img
                  alt={
                    m === "classification"
                      ? "Cracked bearing with one image label"
                      : "The same bearing with a box around its crack"
                  }
                  src={
                    "/api/preview.png" +
                    (m === "detection" ? "?boxed=true" : "")
                  }
                />
                {m === "classification" && <span>Crack</span>}
              </span>
              <strong>
                {m === "classification"
                  ? "Give the whole image a label"
                  : "Show where the defect is"}
              </strong>
              <small>{modes[m]}</small>
            </button>
          ))}
          {(!initial || initial.mode === "tabular") && (
            <button
              type="button"
              aria-pressed={mode === "tabular"}
              className={mode === "tabular" ? "chosen" : ""}
              onClick={() => setMode("tabular")}
            >
              <span className="table-illustration" aria-hidden="true">
                <b>Length</b>
                <b>Mass</b>
                <b>Grade</b>
                <i>12.4</i>
                <i>3.8</i>
                <i>A</i>
                <i>10.1</i>
                <i>2.6</i>
                <i>B</i>
              </span>
              <strong>Predict a value from a row</strong>
              <small>Tabular data · CSV</small>
            </button>
          )}
        </div>
      </fieldset>
      <label>
        Project name
        <input
          autoFocus={!initial}
          required
          maxLength={160}
          value={name}
          onChange={(e) => setName(e.target.value)}
          placeholder="e.g. Surface inspection"
        />
      </label>

      {mode !== "tabular" && (
        <>
          <label>
            Classes (one per line)
            <textarea
              required
              rows={3}
              value={classes}
              onChange={(e) => setClasses(e.target.value)}
              placeholder={"Pass\nDefect"}
            />
          </label>
          <details className="optional">
            <summary>Decision and success criteria (optional)</summary>
            <div className="stack">
              <div className="two">
                <label>
                  What should the model recognize?
                  <textarea
                    value={description}
                    onChange={(e) => setDescription(e.target.value)}
                    rows={2}
                  />
                </label>
                <label>
                  What decision will the model support?
                  <textarea
                    value={decision}
                    onChange={(e) => setDecision(e.target.value)}
                    rows={2}
                  />
                </label>
              </div>
              <div className="section-title">
                <h3>
                  <Target size={17} /> Success criteria
                </h3>
                <button
                  type="button"
                  className="soft small"
                  onClick={() =>
                    setGoals([
                      ...goals,
                      {
                        metric: "recall",
                        label: labels.length ? 0 : null,
                        target: NaN,
                      },
                    ])
                  }
                >
                  <Plus /> Criterion
                </button>
              </div>
              {goals.map((g, i) => (
                <div className="goal-line" key={i}>
                  <select
                    aria-label="Metric"
                    value={g.metric}
                    onChange={(e) =>
                      update(i, {
                        metric: e.target.value,
                        label: null,
                        target: NaN,
                      })
                    }
                  >
                    {Object.entries(metricNames)
                      .filter(
                        ([k]) =>
                          k !==
                          (mode === "classification" ? "map" : "accuracy"),
                      )
                      .map(([k, n]) => (
                        <option key={k} value={k}>
                          {(
                            {
                              recall: "Find actual examples",
                              precision: "Avoid false alarms",
                              accuracy: "Label images correctly",
                              latency: "Respond within a time limit",
                            } as Record<string, string>
                          )[k] ?? n}
                        </option>
                      ))}
                  </select>
                  <select
                    aria-label="Criterion class"
                    disabled={!["recall", "f1", "precision"].includes(g.metric)}
                    value={g.label ?? ""}
                    onChange={(e) =>
                      update(i, {
                        label: e.target.value === "" ? null : +e.target.value,
                      })
                    }
                  >
                    <option value="">All classes</option>
                    {labels.map((l, j) => (
                      <option key={j} value={j}>
                        {l}
                      </option>
                    ))}
                  </select>
                  <label>
                    {g.metric === "latency" ? "≤ ms" : "≥ %"}
                    <input
                      type="number"
                      required
                      min={0}
                      max={g.metric === "latency" ? undefined : 100}
                      step=".01"
                      value={
                        Number.isFinite(g.target)
                          ? +(
                              g.target * (g.metric === "latency" ? 1 : 100)
                            ).toFixed(4)
                          : ""
                      }
                      onChange={(e) =>
                        update(i, {
                          target:
                            e.target.value === ""
                              ? NaN
                              : +e.target.value /
                                (g.metric === "latency" ? 1 : 100),
                        })
                      }
                    />
                  </label>
                  <p className="criterion-description">
                    {goalDescription(g, labels)}
                  </p>
                  <button
                    type="button"
                    className="icon"
                    aria-label="Remove criterion"
                    onClick={() => setGoals(goals.filter((_, j) => i !== j))}
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
              ))}
            </div>
          </details>
        </>
      )}
      <footer>
        <button className="primary" disabled={busy}>
          {initial ? <Save /> : <Plus />}
          {initial ? "Save task" : "Create project"}
        </button>
      </footer>
    </form>
  );
}

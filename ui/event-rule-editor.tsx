import {
  Condition,
  Model,
  Rect,
  Role,
  Rule,
  Signal,
  Step,
  id,
  signal,
} from "./event-types";

type Pick = { id: string; name: string };
export function Choice({
  label,
  value,
  items,
  onChange,
  placeholder,
}: {
  label: string;
  value: string;
  items: Pick[];
  onChange: (s: string) => void;
  placeholder?: string;
}) {
  return (
    <label>
      {label}
      <select
        aria-label={label}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      >
        {placeholder && <option value="">{placeholder}</option>}
        {items.map((i) => (
          <option value={i.id} key={i.id}>
            {i.name}
          </option>
        ))}
      </select>
    </label>
  );
}
export const options = (ss: string[]) => ss.map((s) => ({ id: s, name: s }));
export function Num({
  label,
  value,
  onChange,
  max,
  step,
}: {
  label: string;
  value: number;
  onChange: (v: number) => void;
  max?: number;
  step?: number;
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        min="0"
        max={max}
        step={step ?? "any"}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
      />
    </label>
  );
}
function replace<T>(array: T[], index: number, value: T) {
  return array.map((s, i) => (i === index ? value : s));
}
export function RuleEditor({
  rule: r,
  update,
  classes,
  models,
  draw,
}: {
  rule: Rule;
  update: (r: Rule) => void;
  classes: string[];
  models: Model[];
  draw: (s: string) => void;
}) {
  const set = (v: Partial<Rule>) => update({ ...r, ...v });
  const role = (i: number, v: Partial<Role>) =>
    set({ roles: replace(r.roles, i, { ...r.roles[i], ...v }) });
  const observation = (i: number, v: Partial<Signal>) =>
    set({ signals: replace(r.signals, i, { ...r.signals[i], ...v }) });
  const step = (i: number, v: Partial<Step>) =>
    set({ steps: replace(r.steps, i, { ...r.steps[i], ...v }) });
  const actions = r.signals.filter((s) => s.kind === "action"),
    states = r.signals.filter((s) => s.kind === "state");
  function move(i: number, dir: number) {
    const steps = [...r.steps];
    [steps[i], steps[i + dir]] = [steps[i + dir], steps[i]];
    set({ steps });
  }
  return (
    <div className="event-editor">
      <label>
        Scenario name
        <input value={r.name} onChange={(e) => set({ name: e.target.value })} />
      </label>
      <h3>Participants</h3>
      {r.roles.map((s, i) => (
        <div className="line-fields" key={s.id}>
          <label>
            Role name
            <input
              value={s.name}
              onChange={(e) => role(i, { name: e.target.value })}
            />
          </label>
          <Choice
            label="Detector class"
            value={s.label}
            items={options(classes)}
            onChange={(label) => role(i, { label })}
          />
          <button
            disabled={
              r.signals.some((o) => o.role === s.id) || r.plate_role === s.id
            }
            onClick={() => set({ roles: r.roles.filter((v) => v.id !== s.id) })}
          >
            Remove role
          </button>
        </div>
      ))}
      <button
        onClick={() =>
          set({
            roles: [
              ...r.roles,
              {
                id: id(),
                name: "Participant " + (r.roles.length + 1),
                label: classes[0],
              },
            ],
          })
        }
      >
        Add role
      </button>
      <h3>States and actions</h3>
      {r.signals.map((s, i) => {
        const labels = models.find((m) => m.id === s.model)?.classes ?? [];
        return (
          <fieldset key={s.id}>
            <legend>
              {s.kind === "state" ? "State interval" : "Action instant"}
            </legend>
            <div className="line-fields">
              <label>
                Observation name
                <input
                  value={s.name}
                  onChange={(e) => observation(i, { name: e.target.value })}
                />
              </label>
              <Choice
                label="Participant role"
                items={r.roles}
                value={s.role}
                onChange={(role) => observation(i, { role })}
              />
              <Choice
                label="Observation source"
                placeholder="Choose a source"
                value={s.source}
                onChange={(v) =>
                  observation(i, { source: v as Signal["source"] })
                }
                items={[
                  { id: "manual", name: "Timeline marks" },
                  ...(s.kind === "state"
                    ? [
                        { id: "motion", name: "Fixed-camera motion" },
                        { id: "classifier", name: "Crop classifier" },
                      ]
                    : [{ id: "line", name: "Directed line crossing" }]),
                ]}
              />
            </div>
            {s.source === "motion" && (
              <div className="line-fields">
                <Num
                  label="Motion tolerance (pixels)"
                  value={s.tolerance}
                  onChange={(tolerance) => observation(i, { tolerance })}
                />
                <Num
                  label="Stationary for (seconds)"
                  value={s.minimum}
                  onChange={(minimum) => observation(i, { minimum })}
                />
              </div>
            )}
            {s.source === "line" && (
              <>
                <div className="line-fields">
                  {["Start X", "Start Y", "End X", "End Y"].map((l, j) => (
                    <Num
                      key={l}
                      label={l}
                      value={s.line[j]}
                      max={1}
                      onChange={(v) =>
                        observation(i, { line: replace(s.line, j, v) as Rect })
                      }
                    />
                  ))}
                  <Choice
                    label="Crossing direction"
                    value={String(s.direction)}
                    items={[
                      { id: "1", name: "Left side to right side" },
                      { id: "-1", name: "Right side to left side" },
                    ]}
                    onChange={(v) =>
                      observation(i, { direction: Number(v) as 1 | -1 })
                    }
                  />
                </div>
                <button onClick={() => draw(s.id)}>Draw line on video</button>
              </>
            )}
            {s.source === "classifier" && (
              <div className="line-fields">
                <Choice
                  label="Trained classifier"
                  placeholder="Choose a run"
                  items={models.map((m) => ({
                    ...m,
                    name: m.name + " · " + m.id.slice(0, 8),
                  }))}
                  value={s.model}
                  onChange={(model) =>
                    observation(i, { model, positive: "", obscured: "" })
                  }
                />
                <Choice
                  label="Active label"
                  placeholder="Choose label"
                  value={s.positive}
                  items={options(labels)}
                  onChange={(positive) => observation(i, { positive })}
                />
                <Choice
                  label="Obscured label"
                  placeholder="Choose label"
                  value={s.obscured}
                  items={options(labels)}
                  onChange={(obscured) => observation(i, { obscured })}
                />
                <Num
                  label="Minimum confidence"
                  value={s.confidence}
                  max={1}
                  onChange={(confidence) => observation(i, { confidence })}
                />
              </div>
            )}
            <button
              disabled={r.steps.some(
                (t) =>
                  t.action === s.id ||
                  t.conditions.some((c) => c.signal === s.id),
              )}
              onClick={() =>
                set({ signals: r.signals.filter((v) => v.id !== s.id) })
              }
            >
              Remove observation
            </button>
          </fieldset>
        );
      })}
      <div className="line-fields">
        {(["state", "action"] as const).map((k) => (
          <button
            key={k}
            disabled={!r.roles.length}
            onClick={() =>
              set({
                signals: [...r.signals, signal("New " + k, r.roles[0].id, k)],
              })
            }
          >
            Add {k}
          </button>
        ))}
      </div>
      <h3>Sequence</h3>
      {r.steps.map((t, i) => (
        <fieldset key={i}>
          <legend>{i ? "Then" : "When"}</legend>
          <div className="line-fields">
            <Choice
              label="Action"
              items={actions}
              value={t.action}
              onChange={(action) => step(i, { action })}
            />
            {i > 0 && (
              <label>
                Maximum delay (seconds)
                <input
                  type="number"
                  min="0"
                  step="any"
                  placeholder="Unlimited"
                  value={t.delay ?? ""}
                  onChange={(e) =>
                    step(i, {
                      delay:
                        e.target.value === "" ? null : Number(e.target.value),
                    })
                  }
                />
              </label>
            )}
            <button disabled={!i} onClick={() => move(i, -1)}>
              Move up
            </button>
            <button
              disabled={i === r.steps.length - 1}
              onClick={() => move(i, 1)}
            >
              Move down
            </button>
            <button
              onClick={() => set({ steps: r.steps.filter((_, j) => i !== j) })}
            >
              Remove step
            </button>
          </div>
          {t.conditions.map((c, j) => {
            const change = (v: Partial<Condition>) =>
              step(i, { conditions: replace(t.conditions, j, { ...c, ...v }) });
            return (
              <div className="line-fields" key={j}>
                <Choice
                  label="While"
                  value={c.signal}
                  items={states}
                  onChange={(signal) => change({ signal })}
                />
                <Num
                  label="Active for at least (seconds)"
                  value={c.seconds}
                  onChange={(seconds) => change({ seconds })}
                />
                <button
                  onClick={() =>
                    step(i, {
                      conditions: t.conditions.filter((_, n) => j !== n),
                    })
                  }
                >
                  Remove condition
                </button>
              </div>
            );
          })}
          <button
            disabled={!states.length}
            onClick={() =>
              step(i, {
                conditions: [
                  ...t.conditions,
                  { signal: states[0].id, seconds: 0 },
                ],
              })
            }
          >
            Add While condition
          </button>
        </fieldset>
      ))}
      <button
        disabled={!actions.length}
        onClick={() =>
          set({
            steps: [
              ...r.steps,
              { action: actions[0].id, conditions: [], delay: null },
            ],
          })
        }
      >
        Add action step
      </button>
      <details>
        <summary>Plate evidence (optional)</summary>
        <div className="line-fields">
          <Choice
            label="Vehicle role"
            placeholder="Off"
            value={r.plate_role}
            items={r.roles}
            onChange={(plate_role) => set({ plate_role })}
          />
          <Choice
            label="Plate class"
            placeholder="Off"
            value={r.plate_label}
            items={options(classes)}
            onChange={(plate_label) => set({ plate_label })}
          />
        </div>
      </details>
    </div>
  );
}

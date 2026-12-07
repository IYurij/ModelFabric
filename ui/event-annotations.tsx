import { useState } from "react";
import { Box, Model, Notes, Rule, id, sec } from "./event-types";
import { Choice, Num, options } from "./event-rule-editor";
import { Act, api } from "./types";

export function Annotations({
  rule,
  notes,
  update,
  track,
  time,
  end,
  seek,
  choose,
  bound,
  projects,
  project,
  source,
  frame,
  act,
  refresh,
  held,
}: {
  rule: Rule;
  notes: Notes;
  update: (n: Notes) => void;
  track: string;
  time: number;
  end: number;
  seek: (t: number) => void;
  choose: (t: string) => void;
  bound: Box | undefined;
  projects: Model[];
  project: string;
  source: string;
  frame: number;
  act: Act;
  refresh: () => Promise<void>;
  held: boolean;
}) {
  const [signalId, selectSignal] = useState(""),
    [start, setStart] = useState(0),
    [finish, setFinish] = useState(0),
    [value, setValue] = useState<"active" | "inactive" | "unknown">("active"),
    [plate, setPlate] = useState(""),
    [model, setModel] = useState(""),
    [label, setLabel] = useState(""),
    [edit, setEdit] = useState<number | null>(null);
  const signal = rule.signals.find((s) => s.id === signalId) ?? rule.signals[0],
    target = projects.find((m) => m.id === model),
    labelName = label || target?.classes[0] || "";
  const patch = (u: Partial<Notes>) => update({ ...notes, ...u });
  function interval() {
    return (
      <div className="line-fields">
        <Num
          label="Start (seconds)"
          value={start}
          max={end}
          onChange={setStart}
        />
        <button onClick={() => setStart(time)}>Start here</button>
        <Num
          label="End (seconds)"
          value={finish}
          max={end}
          onChange={setFinish}
        />
        <button onClick={() => setFinish(time)}>End here</button>
        <button onClick={() => setFinish(end)}>End of clip</button>
      </div>
    );
  }
  function addMark() {
    if (!signal) return;
    const mark = {
      signal: signal.id,
      track: track.trim(),
      start: signal.kind === "action" ? time : start,
      end: signal.kind === "action" ? time : finish,
      value: signal.kind === "action" ? ("active" as const) : value,
    };
    patch({
      marks:
        edit === null
          ? [...notes.marks, mark]
          : notes.marks.map((m, i) => (i === edit ? mark : m)),
    });
    setEdit(null);
  }
  return (
    <>
      <details open>
        <summary>Timeline observations · {notes.marks.length}</summary>
        <div className="line-fields">
          <Choice
            label="Observation to mark"
            items={rule.signals}
            value={signal?.id ?? ""}
            onChange={selectSignal}
          />
          {signal?.kind === "state" && (
            <Choice
              label="Observed state"
              value={value}
              items={options(["active", "inactive", "unknown"])}
              onChange={(s) => setValue(s as typeof value)}
            />
          )}
        </div>
        {signal?.kind === "state" && interval()}
        <button
          disabled={
            !signal ||
            !track.trim() ||
            (signal.kind === "state" && (finish <= start || finish > end))
          }
          onClick={addMark}
        >
          {edit !== null
            ? "Apply edit"
            : signal?.kind === "state"
              ? "Mark state interval"
              : "Mark action here"}
        </button>
        {edit !== null && (
          <button onClick={() => setEdit(null)}>Cancel edit</button>
        )}
        <ul className="event-list">
          {notes.marks.map((m, i) => (
            <li key={i}>
              <button
                onClick={() => {
                  choose(m.track);
                  seek(m.start);
                }}
              >
                {rule.signals.find((s) => s.id === m.signal)?.name ??
                  "Removed observation"}{" "}
                · {m.track} · {sec(m.start)}
              </button>
              {m.end > m.start && (
                <>
                  {" "}
                  – <button onClick={() => seek(m.end)}>
                    {sec(m.end)}
                  </button> · {m.value}
                  {m.start <= time && time < m.end ? " at playhead" : ""}
                </>
              )}
              <button
                onClick={() => {
                  choose(m.track);
                  seek(m.start);
                  selectSignal(m.signal);
                  setStart(m.start);
                  setFinish(m.end);
                  setValue(m.value);
                  setEdit(i);
                }}
              >
                Edit
              </button>
              <button
                onClick={() => {
                  patch({ marks: notes.marks.filter((_, j) => i !== j) });
                  setEdit(null);
                }}
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
      </details>
      <details>
        <summary>Reference events · {notes.references.length}</summary>
        <p>
          Mark expected events independently. Use the track that performs the
          final action and leave the plate blank when unreadable.
        </p>
        {interval()}
        <label>
          Readable reference plate (optional)
          <input value={plate} onChange={(e) => setPlate(e.target.value)} />
        </label>
        <button
          disabled={!track.trim() || start > finish || finish > end}
          onClick={() =>
            patch({
              references: [
                ...notes.references,
                {
                  id: id(),
                  track: track.trim(),
                  start,
                  end: finish,
                  plate: plate.trim().toUpperCase(),
                },
              ],
              reference_complete: false,
            })
          }
        >
          Add expected event
        </button>
        <ul className="event-list">
          {notes.references.map((r) => (
            <li key={r.id}>
              <button
                onClick={() => {
                  choose(r.track);
                  seek(r.end);
                }}
              >
                {r.track} · {sec(r.start)} – {sec(r.end)} {r.plate}
              </button>
              <button
                onClick={() =>
                  patch({
                    references: notes.references.filter((v) => v.id !== r.id),
                    reference_complete: false,
                  })
                }
              >
                Remove
              </button>
            </li>
          ))}
        </ul>
        <label className="check">
          <input
            type="checkbox"
            checked={notes.reference_complete}
            onChange={(e) => patch({ reference_complete: e.target.checked })}
          />{" "}
          All expected events on this clip have been marked
        </label>
      </details>
      <details>
        <summary>Train a state classifier from crops</summary>
        <p>
          Select a participant box on a development recording, then send its
          labeled crop to a classification project.
        </p>
        <div className="line-fields">
          <Choice
            label="Crop project"
            items={projects}
            placeholder="Choose a project"
            value={model}
            onChange={(s) => {
              setModel(s);
              setLabel("");
            }}
          />
          <Choice
            label="Crop label"
            items={options(target?.classes ?? [])}
            value={labelName}
            onChange={setLabel}
          />
        </div>
        <div className="line-fields">
          <button
            disabled={!bound || !target || held}
            onClick={() =>
              act(
                () =>
                  api(
                    "projects/" + project + "/event-clips/" + source + "/crop",
                    "POST",
                    {
                      project: model,
                      label: labelName,
                      box: bound?.rect,
                      frame,
                      track,
                    },
                  ),
                "Labeled crop added",
              )
            }
          >
            Save labeled crop
          </button>
          <button
            onClick={() =>
              act(async () => {
                const p = await api<Model>("projects", "POST", {
                  name: "Stop-arm states",
                  mode: "classification",
                  classes: ["Retracted", "Extended", "Obscured"],
                });
                await refresh();
                setModel(p.id);
                setLabel("");
              })
            }
          >
            Create stop-arm crop project
          </button>
          {target && (
            <a href={"#" + model + "/3"} target="_blank" rel="noreferrer">
              Open classifier training
            </a>
          )}
        </div>
      </details>
    </>
  );
}

import { useState } from "react";
import { Act, api, date, percent } from "./types";
import {
  Comparison,
  Event,
  Mark,
  Report,
  Rule,
  Trial,
  sec,
} from "./event-types";
import { Num } from "./event-rule-editor";
export type Inspect = (time: number, tracks: string[], end?: number) => void;
function observation(rule: Rule, m: Mark) {
  const name = rule.signals.find((s) => s.id === m.signal)?.name ?? m.signal;
  return (
    name +
    " · " +
    m.track +
    " · " +
    sec(m.start) +
    (m.end === m.start ? "" : " – " + sec(m.end) + " · " + m.value)
  );
}
function Candidate({
  e,
  trial,
  inspect,
  act,
  reload,
}: {
  e: Event;
  trial: Trial;
  inspect: Inspect;
  act: Act;
  reload: () => Promise<void>;
}) {
  const [plate, setPlate] = useState(e.review?.plate ?? e.plate?.text ?? "");
  const url = "event-results/" + trial.id + "/events/" + e.id;
  return (
    <article className="event-card" id={"candidate-" + e.id}>
      <h4>
        Track {e.track} · {sec(e.start)} – {sec(e.end)}
      </h4>
      <p>
        {e.uncertain ? "Uncertain state · needs review" : "Matched all steps"}
        {e.review && " · Reviewed: " + e.review.status}
      </p>
      <button
        onClick={() =>
          inspect(Math.max(0, e.start - 1), Object.values(e.actors), e.end + 1)
        }
      >
        Play event with context
      </button>
      <ol>
        {e.trace.map((s) => (
          <li key={s.step}>
            <button onClick={() => inspect(s.time, Object.values(e.actors))}>
              {s.action} · {s.track} · {sec(s.time)}
            </button>
            {s.conditions.map((m, i) => (
              <div key={i}>
                <button onClick={() => inspect(m.start, [m.track])}>
                  {observation(trial.rule, m)}
                </button>
              </div>
            ))}
          </li>
        ))}
      </ol>
      {e.plate && (
        <>
          <p>
            Original plate reading · {e.plate.text ?? "Needs review"}{" "}
            {e.plate.error}
          </p>
          <div className="plate-crops">
            {e.plate.crops.map((c, i) => (
              <button key={i} onClick={() => inspect(c.time, [c.track])}>
                <img
                  alt={"Plate of track " + c.track}
                  src={"data:image/png;base64," + c.image}
                />
                {sec(c.time)} · {c.reading || "Unreadable"}
              </button>
            ))}
          </div>
          <label>
            Reviewed plate
            <input value={plate} onChange={(ev) => setPlate(ev.target.value)} />
          </label>
        </>
      )}
      <div className="line-fields">
        {(["confirmed", "rejected"] as const).map((status) => (
          <button
            key={status}
            onClick={() =>
              act(async () => {
                await api(url + "/review", "PUT", { status, plate });
                await reload();
              })
            }
          >
            {status === "confirmed" ? "Confirm candidate" : "Reject candidate"}
          </button>
        ))}
        <a href={"/api/" + url + "/export"} download>
          Download event record
        </a>
      </div>
    </article>
  );
}
export function Results({
  trial,
  revision,
  inspect,
  act,
  reload,
  compare,
  scenario,
  open,
}: {
  trial: Trial;
  revision: number;
  inspect: Inspect;
  act: Act;
  reload: () => Promise<void>;
  compare: () => Promise<void>;
  scenario: string;
  open: (key: string, focus?: number, track?: string) => Promise<void>;
}) {
  const [tol, tolerance] = useState(1),
    [comparison, setComparison] = useState<Comparison | null>(null),
    [report, setReport] = useState<Report | null>(null),
    [miss, setMiss] = useState("");
  function focus(id: string) {
    const e = trial.events.find((e) => e.id === id);
    if (e) {
      inspect(e.end, Object.values(e.actors));
      setMiss(
        e.trace
          .map((s) => s.action + " · " + s.track + " · " + sec(s.time))
          .join(" → "),
      );
    }
  }
  function missed(track: string, t: number) {
    inspect(t, [track]);
    const near = trial.near
      .filter((n) => Object.values(n.actors).includes(track))
      .sort((a, b) => Math.abs(a.time - t) - Math.abs(b.time - t))[0];
    setMiss(near ? near.reason : "No matching action trace on this track.");
  }
  return (
    <section className="panel event-results">
      <h2>Scenario results</h2>
      <p>
        {trial.rule.name} · revision {trial.revision} · {trial.mode} ·{" "}
        {date(trial.created)}
        {revision !== trial.revision && " · Earlier saved rule"}
      </p>
      <details>
        <summary>Rule and observations used for this trial</summary>
        <ol>
          {trial.rule.steps.map((s, i) => (
            <li key={i}>
              {trial.rule.signals.find((o) => o.id === s.action)?.name}
              {s.conditions.map((c, j) => (
                <span key={j}>
                  {" "}
                  while{" "}
                  {
                    trial.rule.signals.find((o) => o.id === c.signal)?.name
                  } for {c.seconds} s
                </span>
              ))}
              {s.delay !== null && " within " + s.delay + " s"}
            </li>
          ))}
        </ol>
        <ul className="event-list">
          {trial.marks.map((m, i) => (
            <li key={i}>
              <button onClick={() => inspect(m.start, [m.track])}>
                {observation(trial.rule, m)}
              </button>
            </li>
          ))}
        </ul>
      </details>
      <h3>
        {trial.events.length}{" "}
        {trial.events.length === 1 ? "candidate" : "candidates"}
      </h3>
      {trial.events.map((e) => (
        <Candidate key={e.id} {...{ e, trial, inspect, act, reload }} />
      ))}
      {trial.near.length > 0 && (
        <details>
          <summary>Incomplete sequences · {trial.near.length}</summary>
          <ul>
            {trial.near.map((n, i) => (
              <li key={i}>
                {n.reason}{" "}
                <button
                  onClick={() =>
                    inspect(
                      n.trace.at(-1)?.time ?? n.time,
                      Object.values(n.actors),
                    )
                  }
                >
                  {n.trace.length ? "Open last satisfied step" : "Open frame"} ·{" "}
                  {sec(n.trace.at(-1)?.time ?? n.time)}
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
      <h3>Compare with reference events</h3>
      <div className="line-fields">
        <Num
          label="Time tolerance (seconds)"
          value={tol}
          onChange={(v) => {
            tolerance(v);
            setReport(null);
            setComparison(null);
            setMiss("");
          }}
        />
        <button
          onClick={() =>
            act(async () => {
              await compare();
              setComparison(
                await api<Comparison>(
                  "event-results/" + trial.id + "/compare?tolerance=" + tol,
                ),
              );
              setMiss("");
            })
          }
        >
          Compare this clip
        </button>
        <button
          onClick={() =>
            act(async () => {
              await compare();
              setReport(
                await api<Report>(
                  "scenarios/" + scenario + "/held-out?tolerance=" + tol,
                ),
              );
            })
          }
        >
          Evaluate held-out recordings
        </button>
      </div>
      {comparison && (
        <>
          <p>
            {comparison.matches.length} matched · {comparison.missed.length}{" "}
            missed · {comparison.false.length} false alarms
          </p>
          {comparison.matches.map((m) => (
            <button key={m.event} onClick={() => focus(m.event)}>
              Matched · timing error {sec(m.error)}
            </button>
          ))}
          {comparison.missed.map((r) => (
            <button key={r.id} onClick={() => missed(r.track, r.end)}>
              Missed track {r.track} · {sec(r.end)}
            </button>
          ))}
          {comparison.false.map((key) => (
            <button key={key} onClick={() => focus(key)}>
              False alarm · {sec(trial.events.find((e) => e.id === key)!.end)}
            </button>
          ))}
          {miss && <p>{miss}</p>}
        </>
      )}
      {report && (
        <>
          <p>
            {report.clips.length} held-out clips with complete references ·{" "}
            {report.tp} matched · {report.fp} false · {report.fn} missed
          </p>
          <p>
            Precision {percent(report.precision)} · Recall{" "}
            {percent(report.recall)} · Mean absolute timing error{" "}
            {report.timing === null ? "—" : sec(report.timing)} · Exact plates{" "}
            {report.exact} of {report.readable} readable
          </p>
          {report.overlap.length > 0 && (
            <p>
              Excluded because a model used the recording for training or
              validation: {report.overlap.join(", ")}.
            </p>
          )}
          <ul>
            {report.clips.map((c) => (
              <li key={c.result}>
                <button onClick={() => act(() => open(c.result))}>
                  {c.name} · {c.recording}
                </button>{" "}
                · {c.matches.length} matched · {c.missed.length} missed ·{" "}
                {c.false.length} false
              </li>
            ))}
          </ul>
          {!report.clips.length && (
            <p>
              Assign a recording to Held out, finish its reference marks and run
              the current scenario with connected sources.
            </p>
          )}
        </>
      )}
    </section>
  );
}

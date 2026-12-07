import { useEffect, useRef, useState } from "react";
import { Act, StageProps, api, date } from "./types";
import {
  Box,
  Clip,
  Clock,
  Draft,
  Notes,
  Rect,
  Rule,
  Trial,
  Workspace,
  blank,
  frameAt,
  template,
} from "./event-types";
import { Choice, RuleEditor } from "./event-rule-editor";
import { Player } from "./event-player";
import { Annotations } from "./event-annotations";
import { Results, Inspect } from "./event-results";
import { ObservationTimeline } from "./event-timeline";

const clipUrl = (key: string, source: string, analysis: string) =>
  "scenarios/" +
  key +
  "/clip/" +
  source +
  "?analysis=" +
  encodeURIComponent(analysis);
export function Events({ d, act, busy, go, runId }: StageProps) {
  const p = d.project,
    videos = d.media.filter((m) => m.kind === "video"),
    base = "projects/" + p.id;
  const [ws, setWorkspace] = useState<Workspace | null>(null),
    [draft, setDraft] = useState<Draft>(blank),
    [source, setSource] = useState(""),
    [analysis, setAnalysis] = useState(""),
    [trial, setTrial] = useState<Trial | null>(null),
    [initialFrame, setInitialFrame] = useState(0),
    [line, setLine] = useState(""),
    [err, error] = useState(""),
    [dirty, setDirty] = useState(false),
    [clipDirty, setClipDirty] = useState(false),
    [editor, setEditor] = useState(false);
  const upload = useRef<HTMLInputElement>(null),
    [clipSession, newSession] = useState(0);
  const refresh = async () =>
    setWorkspace(await api<Workspace>(base + "/events"));
  useEffect(() => {
    let live = true;
    error("");
    (async () => {
      const w = await api<Workspace>(base + "/events");
      const [key, n] = runId.split("~");
      const r = key ? await api<Trial>("event-results/" + key) : null;
      if (!live) return;
      if (r && !w.scenarios.some((s) => s.id === r.scenario))
        throw Error("This result belongs to another project.");
      const initial =
        w.scenarios.find((s) => s.id === r?.scenario) ??
        w.scenarios[0] ??
        blank();
      setWorkspace(w);
      setDraft(initial);
      setEditor(!initial.id);
      setSource(r?.source ?? videos[0]?.id ?? "");
      setAnalysis(r?.analysis ?? "");
      setTrial(r);
      setInitialFrame(Math.max(0, Number(n) || 0));
      setDirty(false);
      setClipDirty(false);
    })().catch((e) => {
      if (live) error(e.message);
    });
    return () => {
      live = false;
    };
  }, [p.id, runId]);
  function discard() {
    return (
      !(dirty || clipDirty) ||
      window.confirm("Discard unsaved changes to the scenario or timeline?")
    );
  }
  useEffect(() => {
    if (!dirty && !clipDirty) return;
    const warn = (e: BeforeUnloadEvent) => {
      e.preventDefault();
      e.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [dirty, clipDirty]);
  function update(rule: Rule) {
    setDraft({ ...draft, rule });
    setDirty(true);
  }
  async function saveRule() {
    const saved = await api<Draft>(base + "/scenarios", "POST", {
      id: draft.id,
      revision: draft.revision,
      rule: draft.rule,
    });
    setDraft(saved);
    setDirty(false);
    await refresh();
    return saved;
  }
  function switchRule(next: Draft) {
    if (!discard()) return;
    setDraft(next);
    setEditor(!next.id);
    setTrial(null);
    setDirty(false);
    setClipDirty(false);
    setLine("");
  }
  function changeClip(id: string, job = "") {
    if (clipDirty && !window.confirm("Discard unsaved timeline changes?"))
      return;
    setSource(id);
    setAnalysis(job);
    setTrial(null);
    setClipDirty(false);
    setInitialFrame(0);
    setLine("");
  }
  async function open(key: string) {
    if (!discard()) return;
    const r = await api<Trial>("event-results/" + key);
    const saved = ws?.scenarios.find((s) => s.id === r.scenario);
    if (saved) setDraft(saved);
    setDirty(false);
    setClipDirty(false);
    setSource(r.source);
    setAnalysis(r.analysis);
    setInitialFrame(0);
    setTrial(r);
    newSession((n) => n + 1);
  }
  if (err) return <p role="alert">{err}</p>;
  if (!ws) return <p>Loading event scenarios…</p>;
  return (
    <fieldset
      className="events"
      disabled={busy}
      aria-label="Event workspace"
      aria-busy={busy}
    >
      <section className="panel">
        <h2>Event scenarios</h2>
        <p>
          Describe what happens in a video. Try the sequence with your own
          timeline marks, then connect it to tracked objects.
        </p>
        <div className="line-fields">
          <Choice
            label="Saved scenario"
            value={draft.id}
            items={ws.scenarios.map((s) => ({
              id: s.id,
              name: s.rule.name + " · revision " + s.revision,
            }))}
            placeholder="Unsaved scenario"
            onChange={(id) =>
              switchRule(ws.scenarios.find((s) => s.id === id) ?? blank())
            }
          />
          <button onClick={() => switchRule(blank())}>New scenario</button>
          <button onClick={() => setEditor(!editor)}>
            {editor ? "Close editor" : "Edit scenario"}
          </button>
        </div>
        {editor && (
          <>
            <div className="line-fields">
              {(["Parcel", "School bus"] as const).map((kind) => (
                <button
                  key={kind}
                  onClick={() => {
                    if (discard()) {
                      setDraft({ ...blank(), rule: template(kind, p.classes) });
                      setDirty(true);
                      setTrial(null);
                      setClipDirty(false);
                    }
                  }}
                >
                  {kind} template
                </button>
              ))}
            </div>
            <RuleEditor
              rule={draft.rule}
              update={update}
              classes={p.classes}
              models={ws.classifiers}
              draw={(s) => {
                if (!source) {
                  error("");
                  document.getElementById("event-video")?.scrollIntoView();
                  return;
                }
                setLine(s);
                document.getElementById("event-video")?.scrollIntoView();
              }}
            />
            <button
              className="primary"
              disabled={busy}
              onClick={() =>
                act(async () => {
                  await saveRule();
                  setEditor(false);
                }, "Scenario saved")
              }
            >
              Save scenario
            </button>
          </>
        )}
      </section>
      <section className="panel" id="event-video">
        <h2>Video timeline</h2>
        <div className="line-fields">
          <Choice
            label="Source video"
            placeholder="Choose a video"
            value={source}
            items={videos}
            onChange={(id) => changeClip(id)}
          />
          <input
            hidden
            type="file"
            ref={upload}
            accept=".mp4,.mov,.avi,.mkv,.webm,.m4v"
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (!f) return;
              void act(async () => {
                const body = new FormData();
                body.append("files", f);
                const r = await api<{ ids: string[] }>(
                  base + "/import",
                  "POST",
                  body,
                );
                changeClip(r.ids[0]);
              }, "Video added");
            }}
          />
          <button onClick={() => upload.current?.click()}>Add video</button>
          <Choice
            label="Object tracks"
            placeholder="Manual tracks"
            value={analysis}
            items={ws.analyses
              .filter((j) => j.source === source)
              .map((j) => ({
                id: j.id,
                name: "Detector " + j.run.slice(0, 8) + " · " + date(j.created),
              }))}
            onChange={(id) => changeClip(source, id)}
          />
        </div>
        {p.mode === "detection" &&
          source &&
          !ws.analyses.some((j) => j.source === source) && (
            <p>
              For automatic observations,{" "}
              <button onClick={() => go(4)}>
                analyze this video with a trained detector
              </button>
              .
            </p>
          )}
        {!draft.id && <p>Save the scenario to start marking its timeline.</p>}
      </section>
      {source && (
        <EventClip
          key={[source, analysis, draft.id, runId, clipSession].join("/")}
          {...{
            source,
            analysis,
            draft,
            ws,
            act,
            busy,
            trial,
            open,
            initialFrame,
            saveRule,
            line,
            setLine,
            refresh,
            update,
            setTrial,
            setClipDirty,
          }}
          project={p.id}
        />
      )}
    </fieldset>
  );
}
type ClipProps = {
  source: string;
  analysis: string;
  draft: Draft;
  ws: Workspace;
  act: Act;
  busy: boolean;
  trial: Trial | null;
  open: (key: string) => Promise<void>;
  initialFrame: number;
  saveRule: () => Promise<Draft>;
  line: string;
  setLine: (s: string) => void;
  refresh: () => Promise<void>;
  update: (r: Rule) => void;
  setTrial: (r: Trial) => void;
  setClipDirty: (v: boolean) => void;
  project: string;
};
function EventClip({
  source,
  analysis,
  draft,
  ws,
  act,
  busy,
  trial,
  open,
  initialFrame,
  saveRule,
  line,
  setLine,
  refresh,
  update,
  setTrial,
  setClipDirty,
  project,
}: ClipProps) {
  const [clock, setClock] = useState<Clock | null>(null),
    [clip, setClip] = useState<Clip | null>(null),
    [notes, setNotes] = useState<Notes | null>(null),
    [edited, editedNotes] = useState(false),
    [err, error] = useState(""),
    [frame, seek] = useState(initialFrame),
    [play, setPlay] = useState(false),
    [stopAt, setStop] = useState(Infinity),
    [tracks, setTracks] = useState<Box[]>([]),
    [track, choose] = useState(""),
    [role, chooseRole] = useState(""),
    [drawing, setDrawing] = useState(false),
    [actors, highlight] = useState<string[]>([]),
    [recording, setRecording] = useState(""),
    [split, setSplit] = useState<Clip["split"]>("development"),
    [snapshot, setSnapshot] = useState(false);
  const url = clipUrl(draft.id, source, analysis);
  useEffect(() => {
    let live = true;
    Promise.all([
      api<Clock>("event-clips/" + source + "/clock"),
      draft.id ? api<Clip>(url) : Promise.resolve(null),
    ])
      .then(([c, data]) => {
        if (!live) return;
        setClock(c);
        seek(Math.min(initialFrame, c.times.length - 1));
        setClip(data);
        if (data) {
          const { version, ...saved } = data.notes;
          setNotes(saved);
          setRecording(data.recording);
          setSplit(data.split);
        }
      })
      .catch((e) => {
        if (live) error(e.message);
      });
    return () => {
      live = false;
    };
  }, [url]);
  useEffect(() => {
    let live = true;
    setTracks([]);
    if (analysis)
      api<Box[]>("event-analyses/" + analysis + "/tracks/" + frame)
        .then((t) => {
          if (live) setTracks(t);
        })
        .catch((e) => {
          if (live) error(e.message);
        });
    return () => {
      live = false;
    };
  }, [analysis, frame]);
  useEffect(() => {
    if (clock) seek(Math.min(initialFrame, clock.times.length - 1));
  }, [clock, initialFrame]);
  useEffect(() => {
    setSnapshot(!!trial);
    highlight([]);
  }, [trial?.id]);
  function revise(n: Notes) {
    setNotes(n);
    editedNotes(true);
    setClipDirty(true);
    setSnapshot(false);
  }
  async function saveNotes() {
    if (!clip || !notes || !edited) return;
    const n = await api<Clip["notes"]>(url, "PUT", {
      version: clip.notes.version,
      notes,
    });
    setClip({ ...clip, notes: n });
    editedNotes(false);
    setClipDirty(false);
  }
  async function run(mode: "manual" | "connected") {
    const s = await saveRule();
    await saveNotes();
    const t = await api<Trial>("scenarios/" + s.id + "/trials", "POST", {
      mode,
      source,
      analysis,
      revision: s.revision,
    });
    setTrial(t);
    setClip(await api<Clip>(url));
  }
  if (err) return <p role="alert">{err}</p>;
  if (!clock) return <p>Reading video timestamps…</p>;
  const now = clock.times[frame],
    rule = draft.rule,
    currentRole = rule.roles.find((r) => r.id === role) ?? rule.roles[0];
  const showing = snapshot && trial;
  const local = (showing ? trial.boxes : (notes?.boxes ?? [])).filter(
    (b) => b.frame === frame,
  );
  const boxes = [
    ...local,
    ...tracks.filter((b) => !local.some((l) => l.track === b.track)),
  ];
  const chosen = boxes.find((b) => b.track === track);
  const inspect: Inspect = (t, ids, end) => {
    setSnapshot(true);
    choose(ids[0] ?? "");
    highlight(ids);
    seek(frameAt(clock, t));
    setStop(end === undefined ? Infinity : frameAt(clock, end));
    setPlay(end !== undefined);
    document
      .getElementById("event-player")
      ?.scrollIntoView({ block: "center" });
  };
  function select(b: Box) {
    choose(b.track);
    highlight([b.track]);
    chooseRole(rule.roles.find((r) => r.label === b.label)?.id ?? "");
  }
  function draw(r: Rect) {
    if (line) {
      update({
        ...rule,
        signals: rule.signals.map((s) =>
          s.id === line ? { ...s, line: r } : s,
        ),
      });
      setLine("");
      return;
    }
    if (!notes || !track.trim() || !currentRole) return;
    revise({
      ...notes,
      boxes: [
        ...notes.boxes.filter(
          (b) => b.track !== track.trim() || b.frame !== frame,
        ),
        { track: track.trim(), label: currentRole.label, frame, rect: r },
      ],
    });
    setDrawing(false);
  }
  return (
    <>
      <section className="panel">
        <Player
          {...{ source, clock, frame, seek, boxes, play, stopAt, draw, select }}
          highlight={actors.length ? actors : [track]}
          lines={(line
            ? rule.signals.filter((s) => s.id === line)
            : (showing ? trial.rule : rule).signals.filter(
                (s) => s.source === "line",
              )
          ).map((s) => s.line)}
          tool={line ? "line" : drawing ? "box" : ""}
          setPlay={(v) => {
            setStop(Infinity);
            setPlay(v);
          }}
        />
        {line && (
          <p>
            Drag from the start to the end of the crossing line.{" "}
            <button onClick={() => setLine("")}>Cancel drawing</button>
          </p>
        )}
        {clip && clip.notes.version < 0 && (
          <p>
            This timeline starts with your manual marks. Use detector track IDs
            for reference events you want to compare.
          </p>
        )}
        <ObservationTimeline
          rule={trial?.rule ?? rule}
          marks={trial?.marks ?? []}
          reference={notes?.marks ?? []}
          at={now}
          end={clock.end}
          chosen={(v) => {
            choose(v);
            highlight([v]);
          }}
          seek={(t) => {
            seek(frameAt(clock, t));
            setPlay(false);
          }}
        />
        {clip && notes && (
          <>
            <div className="line-fields">
              <Choice
                label="Role to mark"
                items={rule.roles}
                value={currentRole?.id ?? ""}
                onChange={chooseRole}
              />
              <label>
                Participant track
                <input
                  list="event-tracks"
                  placeholder="e.g. Parcel A"
                  value={track}
                  onChange={(e) => {
                    choose(e.target.value);
                    highlight([]);
                    setSnapshot(false);
                  }}
                />
                <datalist id="event-tracks">
                  {Array.from(
                    new Set(
                      [...notes.marks, ...notes.boxes, ...boxes].map(
                        (m) => m.track,
                      ),
                    ),
                  ).map((t) => (
                    <option value={t} key={t} />
                  ))}
                </datalist>
              </label>
              <button
                disabled={!currentRole || !track.trim()}
                onClick={() => {
                  setLine("");
                  setSnapshot(false);
                  setDrawing(!drawing);
                  setPlay(false);
                  if (!drawing)
                    document
                      .getElementById("event-player")
                      ?.scrollIntoView({ block: "center" });
                }}
              >
                {drawing ? "Cancel box" : "Draw participant box"}
              </button>
              {notes.boxes.some(
                (b) => b.track === track && b.frame === frame,
              ) && (
                <button
                  onClick={() =>
                    revise({
                      ...notes,
                      boxes: notes.boxes.filter(
                        (b) => b.track !== track || b.frame !== frame,
                      ),
                    })
                  }
                >
                  Remove box
                </button>
              )}
            </div>
            {drawing && <p>Drag a box around this participant on the frame.</p>}
            <Annotations
              {...{ rule, notes, track, frame, source, project, act, refresh }}
              update={revise}
              time={now}
              end={clock.end}
              bound={chosen}
              projects={ws.crop_projects}
              choose={(s) => {
                choose(s);
                highlight([]);
                setSnapshot(false);
              }}
              seek={(t) => {
                setPlay(false);
                seek(frameAt(clock, t));
              }}
              held={clip.split === "test"}
            />
            <button
              disabled={!edited || busy}
              onClick={() =>
                act(async () => {
                  await saveRule();
                  await saveNotes();
                }, "Timeline saved")
              }
            >
              Save timeline
            </button>
            <details>
              <summary>Source recording and evaluation split</summary>
              <p>
                Give clips from the same original recording the same name. The
                split applies to that entire recording.
              </p>
              <div className="line-fields">
                <label>
                  Recording name
                  <input
                    value={recording}
                    onChange={(e) => setRecording(e.target.value)}
                  />
                </label>
                <Choice
                  label="Recording split"
                  items={[
                    { id: "development", name: "Development" },
                    { id: "test", name: "Held out" },
                  ]}
                  value={split}
                  onChange={(v) => setSplit(v as Clip["split"])}
                />
                <button
                  disabled={!recording.trim() || busy}
                  onClick={() =>
                    act(async () => {
                      const g = await api<Pick<Clip, "recording" | "split">>(
                        "projects/" +
                          project +
                          "/event-clips/" +
                          source +
                          "/recording",
                        "PUT",
                        { recording, split },
                      );
                      setClip({ ...clip, ...g });
                    }, "Recording split saved")
                  }
                >
                  Save recording
                </button>
              </div>
            </details>
          </>
        )}
      </section>
      {clip && (
        <section className="panel">
          <h2>Try the scenario</h2>
          <div className="line-fields">
            <button
              className="primary"
              disabled={busy || !rule.steps.length}
              onClick={() => act(() => run("manual"))}
            >
              Try timeline marks
            </button>
            <button
              disabled={busy || !rule.steps.length}
              onClick={() => act(() => run("connected"))}
            >
              Run connected sources
            </button>
            <Choice
              label="Saved trial"
              placeholder="Choose a result"
              items={clip.history.map((h) => ({
                id: h.id,
                name:
                  "Revision " +
                  h.revision +
                  " · " +
                  h.mode +
                  " · " +
                  date(h.created),
              }))}
              value={trial?.id ?? ""}
              onChange={(s) => {
                if (s) void act(() => open(s));
              }}
            />
          </div>
        </section>
      )}
      {trial && (
        <Results
          key={trial.id}
          {...{ trial, act, inspect, open }}
          revision={draft.revision}
          scenario={draft.id}
          reload={async () =>
            setTrial(await api<Trial>("event-results/" + trial.id))
          }
          compare={saveNotes}
        />
      )}
    </>
  );
}

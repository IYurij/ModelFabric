import { useEffect, useRef, useState } from "react";
import {
  api,
  Box,
  date,
  Mode,
  percent,
  Run,
  StageProps,
  active,
} from "./types";

type Job = {
  id: string;
  run: string;
  source: string;
  name: string;
  created: string;
  status: "running" | "cancelling" | "completed" | "cancelled" | "failed";
  total_frames: number | null;
  last_time: number;
  frames: number;
  classes: string[];
  threshold: number;
  mode: Mode;
  device: string | null;
  error: string | null;
};
type Frame = {
  number: number;
  time: number;
  source_time: number;
  duration: number;
  image: string;
  width: number;
  height: number;
  shot?: number;
  score?: number;
  pred: number | (Box & { score: number; track: number })[];
};
const working = (job: Job) =>
  job.status === "running" || job.status === "cancelling";
const statusText = {
  running: "Analyzing",
  cancelling: "Cancelling",
  completed: "Completed",
  cancelled: "Cancelled",
  failed: "Failed",
};
const pageSize = 12;

function Timeline({ job }: { job: Job }) {
  const key = "video-frame-" + job.id;
  const [index, setIndex] = useState(() =>
    Math.min(
      job.frames - 1,
      Math.max(0, Number(localStorage.getItem(key)) || 0),
    ),
  );
  const [playing, setPlaying] = useState(false);
  const [jumpTime, setJumpTime] = useState("");
  const clock = useRef<number | null>(null);
  const seekVersion = useRef(0);
  const [frames, setFrames] = useState<Frame[]>([]);
  const [error, setError] = useState("");
  const start = Math.floor(index / pageSize) * pageSize;
  const count = Math.min(2 * pageSize, job.frames - start);
  useEffect(() => {
    let live = true;
    setError("");
    api<Frame[]>(
      `video-analyses/${job.id}/frames?start=${start}&count=${count}`,
    )
      .then(async (rows) => {
        if (!live) return;
        await Promise.all(
          rows.map((f) => {
            const img = new Image();
            img.src = f.image;
            return img.decode();
          }),
        );
        if (live) setFrames(rows);
      })
      .catch((e) => {
        if (live) {
          setError(e.message);
          setPlaying(false);
        }
      });
    return () => {
      live = false;
    };
  }, [job.id, start, count]);
  const frame = frames.find((f) => f.number === index);
  const next = frames.find((f) => f.number === index + 1);
  const position = useRef(index);
  position.current = index;
  useEffect(() => {
    const remember = () => localStorage.setItem(key, String(position.current));
    window.addEventListener("pagehide", remember);
    return () => {
      window.removeEventListener("pagehide", remember);
      remember();
    };
  }, [key]);
  useEffect(() => {
    if (!playing) {
      clock.current = null;
      return;
    }
    if (!frame) return;
    if (!next && index + 1 < job.frames) return;
    if (clock.current === null)
      clock.current = performance.now() - frame.time * 1000;
    const due =
      clock.current + (next ? next.time : frame.time + frame.duration) * 1000;
    const timer = setTimeout(
      () => {
        if (next) setIndex(next.number);
        else setPlaying(false);
      },
      Math.max(0, due - performance.now()),
    );
    return () => clearTimeout(timer);
  }, [playing, frame, next, index, job.frames]);
  function seek(value: number) {
    seekVersion.current++;
    setPlaying(false);
    setIndex(value);
  }
  return (
    <div className="analysis-timeline">
      {error && <p role="alert">{error}</p>}
      {frame ? (
        <>
          <svg
            key={frame.number}
            role="img"
            aria-label={`Analyzed frame ${index + 1}`}
            viewBox={`0 0 ${frame.width} ${frame.height}`}
            className="trial-image"
          >
            <image
              href={frame.image}
              width={frame.width}
              height={frame.height}
            />
            {Array.isArray(frame.pred) &&
              frame.pred.map((box) => {
                const [x, y, r, b] = box.xyxy,
                  font = Math.max(frame.width, frame.height) / 36;
                return (
                  <g key={box.track}>
                    <title>
                      Track {box.track} · {job.classes[box.label]} ·{" "}
                      {percent(box.score)}
                    </title>
                    <rect
                      x={x}
                      y={y}
                      width={r - x}
                      height={b - y}
                      fill="none"
                      stroke="#ff994f"
                      strokeWidth="2"
                      vectorEffect="non-scaling-stroke"
                    />
                    <text
                      x={x}
                      y={Math.max(y, font)}
                      fontSize={font}
                      fill="white"
                      stroke="#18221b"
                      strokeWidth={font / 8}
                      paintOrder="stroke"
                    >
                      #{box.track} {job.classes[box.label]}
                    </text>
                  </g>
                );
              })}
          </svg>
          <p>
            Frame {index + 1} of {job.frames} · {frame.time.toFixed(3)} s
            {Math.abs(frame.source_time - frame.time) > 0.000001 &&
              ` · source timestamp ${frame.source_time.toFixed(3)} s`}
            {frame.shot && ` · Shot ${frame.shot}`} ·{" "}
            {typeof frame.pred === "number"
              ? `${job.classes[frame.pred]} · ${percent(frame.score)}`
              : frame.pred.length
                ? `${frame.pred.length} detections`
                : "No objects found at this threshold."}
          </p>
        </>
      ) : (
        <p role="status">Loading frame…</p>
      )}
      <label>
        Frame timeline
        <input
          type="range"
          min={0}
          max={job.frames - 1}
          step={1}
          value={index}
          onChange={(e) => seek(+e.target.value)}
        />
      </label>
      <div className="actions">
        <button
          className="soft"
          disabled={!frame || job.frames < 2}
          onClick={() => {
            if (!playing && index === job.frames - 1) setIndex(0);
            setPlaying(!playing);
          }}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <button
          className="soft"
          disabled={!index}
          onClick={() => seek(index - 1)}
        >
          Previous frame
        </button>
        <button
          className="soft"
          disabled={index + 1 >= job.frames}
          onClick={() => seek(index + 1)}
        >
          Next frame
        </button>
      </div>
      <form
        className="line-fields"
        onSubmit={async (e) => {
          e.preventDefault();
          const version = ++seekVersion.current;
          setPlaying(false);
          try {
            const rows = await api<Frame[]>(
              `video-analyses/${job.id}/frames?at=${Number(jumpTime)}&count=1`,
            );
            if (version === seekVersion.current && rows.length)
              seek(rows[0].number);
          } catch (e) {
            if (version === seekVersion.current) setError((e as Error).message);
          }
        }}
      >
        <label>
          Go to time (s)
          <input
            type="number"
            required
            min={0}
            step="any"
            max={job.last_time}
            value={jumpTime}
            onChange={(e) => setJumpTime(e.target.value)}
          />
        </label>
        <button className="soft" type="submit">
          Go to frame
        </button>
      </form>
    </div>
  );
}

export function VideoAnalysis({ r, props }: { r: Run; props: StageProps }) {
  const { d, act, busy } = props;
  const videos = d.media.filter((m) => m.kind === "video");
  const [source, setSource] = useState("");
  const sourceId = videos.find((v) => v.id === source)?.id ?? videos[0]?.id;
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selected, setSelected] = useState(
    () => localStorage.getItem("video-job-" + r.id) ?? "",
  );
  const [refresh, setRefresh] = useState(0);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);
  useEffect(() => {
    let live = true;
    let timer: ReturnType<typeof setTimeout>;
    async function load() {
      try {
        const items = await api<Job[]>("video-analyses?run=" + r.id);
        if (!live) return;
        setJobs(items);
        setError("");
        if (items.some(working)) timer = setTimeout(load, 800);
      } catch (e) {
        if (live) {
          setError((e as Error).message);
          timer = setTimeout(load, 2500);
        }
      }
    }
    void load();
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [r.id, refresh]);
  function choose(id: string) {
    setSelected(id);
    localStorage.setItem("video-job-" + r.id, id);
  }
  const job = jobs.find((j) => j.id === selected) ?? jobs[0];
  return (
    <section className="panel video-analysis">
      <h2>Analyze a whole video</h2>
      <p>
        Run this checkpoint on every frame, then play or step through its
        predictions.
      </p>
      <div className="line-fields">
        <label>
          Video to analyze
          <select
            value={sourceId ?? ""}
            onChange={(e) => setSource(e.target.value)}
            disabled={!videos.length || busy}
          >
            {!videos.length && (
              <option value="">Choose a video file to begin</option>
            )}
            {videos.map((v) => (
              <option key={v.id} value={v.id}>
                {v.name}
              </option>
            ))}
          </select>
        </label>
        <input
          type="file"
          ref={input}
          hidden
          aria-label="Video file to analyze"
          accept=".mp4,.mov,.avi,.mkv,.webm,.m4v"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (!f) return;
            const form = new FormData();
            form.append("files", f);
            void act(async () => {
              const res = await api<{ ids: string[] }>(
                "projects/" + d.project.id + "/import",
                "POST",
                form,
              );
              setSource(res.ids[0]);
            }, "Video added to project");
          }}
        />
        <button
          className="soft"
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          Choose video file
        </button>
        <button
          className="primary"
          disabled={!sourceId || busy || active(r) || jobs.some(working)}
          onClick={() =>
            act(async () => {
              const j = await api<Job>("video-analyses", "POST", {
                run: r.id,
                source: sourceId,
              });
              choose(j.id);
              setRefresh((n) => n + 1);
            }, "Video analysis started")
          }
        >
          Analyze video
        </button>
      </div>
      {error && <p role="alert">{error}</p>}
      {job && (
        <>
          <label>
            Saved analysis
            <select value={job.id} onChange={(e) => choose(e.target.value)}>
              {jobs.map((j) => (
                <option key={j.id} value={j.id}>
                  {j.name} · {date(j.created)} · {statusText[j.status]} ·{" "}
                  {j.id.slice(0, 6)}
                </option>
              ))}
            </select>
          </label>
          <p role="status">
            {statusText[job.status]} · {job.frames} frames saved · last frame at{" "}
            {job.last_time.toFixed(3)} s{job.device && " · " + job.device}
            {job.mode === "detection" && " · Threshold " + job.threshold}
          </p>
          {working(job) && (
            <div className="actions">
              <progress
                aria-label="Video analyzed"
                max={job.total_frames || undefined}
                value={
                  job.total_frames
                    ? Math.min(job.total_frames, job.frames)
                    : undefined
                }
              />
              <button
                className="soft"
                disabled={busy || job.status === "cancelling"}
                onClick={() =>
                  act(async () => {
                    await api("video-analyses/" + job.id + "/cancel", "POST");
                    setRefresh((n) => n + 1);
                  }, "Cancellation requested")
                }
              >
                Cancel analysis
              </button>
            </div>
          )}
          {job.error && <p role="alert">{job.error}</p>}
          {job.frames > 0 && <Timeline key={job.id} job={job} />}
        </>
      )}
    </section>
  );
}

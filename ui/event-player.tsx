import { useEffect, useRef, useState } from "react";
import { Box, Clock, Rect, sec } from "./event-types";

export function Player({
  source,
  clock,
  frame,
  seek,
  boxes,
  highlight,
  lines,
  tool,
  draw,
  select,
  stopAt,
  play,
  setPlay,
}: {
  source: string;
  clock: Clock;
  frame: number;
  seek: (n: number) => void;
  boxes: Box[];
  highlight: string[];
  lines: Rect[];
  tool: "box" | "line" | "";
  draw: (r: Rect) => void;
  select: (b: Box) => void;
  stopAt: number;
  play: boolean;
  setPlay: (v: boolean) => void;
}) {
  const at = clock.times[frame] ?? 0,
    last = clock.times.length - 1;
  const [loaded, ready] = useState(""),
    [error, setError] = useState(""),
    [drag, setDrag] = useState<Rect | null>(null);
  const start = useRef<[number, number] | null>(null);
  const url = "/api/event-clips/" + source + "/frame/" + frame;
  useEffect(() => {
    if (!play || loaded !== url) return;
    if (frame >= last || frame >= stopAt) {
      setPlay(false);
      return;
    }
    const timer = setTimeout(
      () => seek(frame + 1),
      Math.max(10, 1000 * (clock.times[frame + 1] - at)),
    );
    return () => clearTimeout(timer);
  }, [frame, at, clock, last, play, url, loaded, stopAt, seek, setPlay]);
  function point(e: React.PointerEvent<SVGSVGElement>): [number, number] {
    const r = e.currentTarget.getBoundingClientRect();
    return [
      Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)),
      Math.max(0, Math.min(1, (e.clientY - r.top) / r.height)),
    ];
  }
  return (
    <div id="event-player">
      <div className="event-frame">
        <img
          src={url}
          alt={"Source frame " + (frame + 1)}
          onLoad={() => ready(url)}
          onError={() => {
            setError(url);
            setPlay(false);
          }}
        />
        <svg
          viewBox="0 0 1 1"
          preserveAspectRatio="none"
          className={tool ? "drawing" : ""}
          onPointerDown={(e) => {
            if (!tool) return;
            e.currentTarget.setPointerCapture(e.pointerId);
            start.current = point(e);
            setDrag([...start.current, ...start.current]);
          }}
          onPointerMove={(e) => {
            if (start.current) setDrag([...start.current, ...point(e)]);
          }}
          onPointerUp={(e) => {
            if (!start.current) return;
            const [x, y] = start.current,
              [r, b] = point(e);
            start.current = null;
            setDrag(null);
            if (Math.hypot(x - r, y - b) < 0.008) return;
            if (tool === "line") draw([x, y, r, b]);
            else if (x !== r && y !== b)
              draw([
                Math.min(x, r),
                Math.min(y, b),
                Math.max(x, r),
                Math.max(y, b),
              ]);
          }}
          onPointerCancel={() => {
            start.current = null;
            setDrag(null);
          }}
        >
          {boxes.map((b) => (
            <rect
              key={b.track}
              className={highlight.includes(b.track) ? "bound" : ""}
              x={b.rect[0]}
              y={b.rect[1]}
              width={b.rect[2] - b.rect[0]}
              height={b.rect[3] - b.rect[1]}
              onClick={() => {
                if (!tool) select(b);
              }}
            >
              <title>
                {b.label} · {b.track}
              </title>
            </rect>
          ))}
          {lines.map(([x, y, r, b], i) => (
            <g key={i}>
              <line x1={x} y1={y} x2={r} y2={b} />
              <circle cx={x} cy={y} r=".008" />
            </g>
          ))}
          {drag &&
            (tool === "line" ? (
              <line x1={drag[0]} y1={drag[1]} x2={drag[2]} y2={drag[3]} />
            ) : (
              <rect
                x={Math.min(drag[0], drag[2])}
                y={Math.min(drag[1], drag[3])}
                width={Math.abs(drag[2] - drag[0])}
                height={Math.abs(drag[3] - drag[1])}
              />
            ))}
        </svg>
      </div>
      {error === url && <p role="alert">Could not decode this frame.</p>}
      <input
        aria-label="Video timeline"
        type="range"
        min={0}
        max={last}
        value={frame}
        onChange={(e) => {
          setPlay(false);
          seek(+e.target.value);
        }}
      />
      <div className="line-fields">
        <button onClick={() => setPlay(!play)}>
          {play ? "Pause" : "Play"}
        </button>
        <button
          disabled={!frame}
          onClick={() => {
            setPlay(false);
            seek(frame - 1);
          }}
        >
          Previous frame
        </button>
        <button
          disabled={frame >= last}
          onClick={() => {
            setPlay(false);
            seek(frame + 1);
          }}
        >
          Next frame
        </button>
        <output>
          Frame {frame + 1} of {last + 1} · {sec(at)}
        </output>
      </div>
      {boxes.length > 0 && (
        <div className="line-fields">
          {boxes.map((b) => (
            <button
              key={b.track}
              className={highlight.includes(b.track) ? "selected-track" : ""}
              onClick={() => select(b)}
            >
              {b.label} · {b.track}
            </button>
          ))}
        </div>
      )}
      {highlight.some((t) => t && !boxes.some((b) => b.track === t)) && (
        <p>
          Selected tracks without a box on this frame ·{" "}
          {highlight
            .filter((t) => t && !boxes.some((b) => b.track === t))
            .join(", ")}
        </p>
      )}
    </div>
  );
}

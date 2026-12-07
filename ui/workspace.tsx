import { useEffect, useRef, useState } from "react";
import {
  Camera,
  FolderInput,
  Image as Picture,
  Images,
  Save,
  ScanLine,
  Upload,
  Video,
  X,
  ZoomIn,
} from "lucide-react";
import { Act, api, Box, file, Media, parts, StageProps } from "./types";
import { BrowseState, ImageBrowser, loadBrowseState } from "./image-browser";

function Importer({ d, act, busy }: StageProps) {
  const [method, setMethod] = useState("raw"),
    [files, setFiles] = useState<File[]>([]),
    [json, setJson] = useState<File | null>(null),
    [reset, setReset] = useState(0);
  const upload = async () => {
    const form = new FormData();
    for (const f of files) form.append("files", f, f.name);
    form.set(
      "paths",
      JSON.stringify(files.map((f) => f.webkitRelativePath || f.name)),
    );
    form.set("folders", String(method === "folder"));
    if (method === "coco" && json) form.set("coco", json);
    if (
      await act(
        () => api("projects/" + d.project.id + "/import", "POST", form),
        "Import complete",
      )
    ) {
      setFiles([]);
      setJson(null);
      setReset(reset + 1);
    }
  };
  return (
    <section className="panel">
      <div className="section-title">
        <h2>
          <FolderInput />
          Add images
        </h2>
        <select
          aria-label="Import format"
          value={method}
          onChange={(e) => {
            setMethod(e.target.value);
            setFiles([]);
            setJson(null);
          }}
        >
          <option value="raw">Images and videos</option>
          {d.project.mode === "classification" ? (
            <option value="folder">Class folders</option>
          ) : (
            <option value="coco">COCO JSON</option>
          )}
        </select>
      </div>
      {method === "folder" && (
        <p>
          Select the parent folder. Each subfolder name must match a project
          class.
        </p>
      )}
      {method === "coco" && (
        <p>
          Select a COCO JSON file and its images, or match annotations to images
          you already imported by filename.
        </p>
      )}
      <div className="import-fields" key={method + reset}>
        <label className="drop">
          <Upload />
          <span>
            {method === "folder"
              ? "Choose folder"
              : files.length
                ? "Files selected: " + files.length
                : "Choose files"}
          </span>
          <input
            type="file"
            aria-label="Image or video files"
            multiple
            {...(method === "folder"
              ? { webkitdirectory: "" }
              : { accept: method === "raw" ? "image/*,video/*" : "image/*" })}
            onChange={(e) => setFiles(Array.from(e.target.files ?? []))}
          />
        </label>
        {method === "coco" && (
          <label className="drop">
            <FolderInput />
            {json?.name ?? "Choose COCO JSON"}
            <input
              type="file"
              accept=".json"
              onChange={(e) => setJson(e.target.files?.[0] ?? null)}
            />
          </label>
        )}
        <button
          className="primary"
          disabled={busy || (method === "coco" ? !json : !files.length)}
          onClick={upload}
        >
          <Upload />
          Import
        </button>
      </div>
    </section>
  );
}

function Frames({ m, act, busy }: { m: Media; act: Act; busy: boolean }) {
  const player = useRef<HTMLVideoElement>(null),
    [start, setStart] = useState(0),
    [end, setEnd] = useState(Math.max(0, (m.duration ?? 1) - 0.1)),
    [step, setStep] = useState(1);
  const extract = (series: boolean) =>
    act(
      () =>
        api("media/" + m.id + "/frames", "POST", {
          start: series ? start : (player.current?.currentTime ?? 0),
          end: series ? end : null,
          step,
        }),
      "Frames added to the dataset",
    );
  return (
    <div className="video-editor">
      <h3>{m.name}</h3>
      <p>
        Choose a clear frame to start your dataset. You can also extract several
        frames at a fixed interval.
      </p>
      <video controls ref={player} src={file(m.id)} />
      <div className="actions">
        <button className="soft" disabled={busy} onClick={() => extract(false)}>
          <Camera />
          Save current frame
        </button>
      </div>
      <div className="line-fields">
        {[
          [start, setStart, "Start (s)"],
          [end, setEnd, "End (s)"],
          [step, setStep, "Interval (s)"],
        ].map(([v, fn, n]) => (
          <label key={String(n)}>
            {String(n)}
            <input
              type="number"
              min="0"
              step=".1"
              value={v as number}
              onChange={(e) => (fn as (x: number) => void)(+e.target.value)}
            />
          </label>
        ))}
        <button className="soft" disabled={busy} onClick={() => extract(true)}>
          Extract frames
        </button>
      </div>
    </div>
  );
}
function FrameNotes({ m, act, busy }: { m: Media; act: Act; busy: boolean }) {
  const [v, setV] = useState(m.notes);
  return (
    <label>
      Capture conditions
      <textarea
        rows={2}
        value={v}
        onChange={(e) => setV(e.target.value)}
        placeholder="Lighting, camera angle, feature visibility"
      />
      <button
        className="soft small"
        disabled={busy || v === m.notes}
        onClick={() =>
          act(() => api("media/" + m.id, "PATCH", { notes: v }), "Note saved")
        }
      >
        <Save />
        Save note
      </button>
    </label>
  );
}
export function Capture(props: StageProps) {
  const { d, act, busy } = props,
    imgs = d.media.filter((m) => m.kind === "image"),
    vids = d.media.filter((m) => m.kind === "video");
  const [video, setVideo] = useState(""),
    [left, setLeft] = useState(""),
    [right, setRight] = useState(""),
    [zoom, setZoom] = useState(1),
    [center, setCenter] = useState([50, 50]);
  const v = vids.find((m) => m.id === video) ?? vids[0];
  return (
    <div className="stack">
      <Importer {...props} />
      {v && (
        <section className="panel">
          <div className="section-title">
            <h2>
              <Video />
              Extract video frames
            </h2>
            <select
              aria-label="Source video"
              value={v.id}
              onChange={(e) => setVideo(e.target.value)}
            >
              {vids.map((x) => (
                <option key={x.id} value={x.id}>
                  {x.name}
                </option>
              ))}
            </select>
          </div>
          <Frames key={v.id} m={v} act={act} busy={busy} />
        </section>
      )}
      <section className="panel">
        <div className="section-title">
          <h2>
            <Images />
            Compare frames
          </h2>
          {imgs.length > 0 && (
            <label className="inline">
              <ZoomIn size={17} /> {zoom.toFixed(1)}×{" "}
              <input
                type="range"
                aria-label="Shared zoom"
                min="1"
                max="6"
                step=".1"
                value={zoom}
                onChange={(e) => setZoom(+e.target.value)}
              />
            </label>
          )}
        </div>
        {imgs.length ? (
          <div className="two">
            {[
              imgs.find((m) => m.id === left) ?? imgs[0],
              imgs.find((m) => m.id === right) ?? imgs[1] ?? imgs[0],
            ].map((m, i) => (
              <div className="frame" key={i}>
                <select
                  aria-label={"Frame " + (i + 1)}
                  value={m.id}
                  onChange={(e) => (i ? setRight : setLeft)(e.target.value)}
                >
                  {imgs.map((x) => (
                    <option key={x.id} value={x.id}>
                      {x.name}
                    </option>
                  ))}
                </select>
                <div
                  className="viewport"
                  onPointerMove={(e) => {
                    const r = e.currentTarget.getBoundingClientRect();
                    setCenter([
                      ((e.clientX - r.left) / r.width) * 100,
                      ((e.clientY - r.top) / r.height) * 100,
                    ]);
                  }}
                >
                  <img
                    alt={m.name}
                    src={file(m.id)}
                    style={{
                      transform: "scale(" + zoom + ")",
                      transformOrigin: center.join("% ") + "%",
                    }}
                  />
                </div>
                <small>
                  {m.width} × {m.height}
                  {m.time !== null ? " · " + m.time.toFixed(2) + " s" : ""}
                </small>
                <FrameNotes key={m.id + "-" + i} m={m} act={act} busy={busy} />
              </div>
            ))}
          </div>
        ) : (
          <div className="empty">
            <Picture />
            <h3>Add your first images</h3>
            <p>Import images or extract frames from a video.</p>
          </div>
        )}
      </section>
    </div>
  );
}

function Editor({
  m,
  props,
  queue,
  skip,
  browse,
  afterSave,
  returnToGrid,
}: {
  m: Media;
  props: StageProps;
  queue: boolean;
  skip?: () => void;
  browse: () => void;
  afterSave: () => void;
  returnToGrid: boolean;
}) {
  const { d, act, busy } = props,
    classes = d.project.classes,
    det = d.project.mode === "detection";
  const [label, setLabel] = useState(m.label ?? (det ? 0 : -1)),
    [boxes, setBoxes] = useState<Box[]>(m.boxes),
    [selected, setSelected] = useState(-1),
    [empty, setEmpty] = useState(m.done && !m.boxes.length),
    [group, setGroup] = useState(m.group),
    [excluded, setExcluded] = useState(m.excluded);
  const [drag, setDrag] = useState<{
    i: number;
    start: number[];
    rect: number[];
    type: string;
  } | null>(null);
  type Feedback = {
    correct: boolean;
    message: string;
    reference: Box[];
    highlight_empty: boolean;
  };
  const [checked, setChecked] = useState<{
    draft: string;
    result: Feedback;
  } | null>(null);
  const draft = JSON.stringify({
    label: det || label < 0 ? null : label,
    boxes: det ? boxes : [],
    done: empty,
  });
  const feedback = checked?.draft === draft ? checked.result : null;
  const checkAnswer = () =>
    act(async () => {
      const result = await api<Feedback>(
        "media/" + m.id + "/practice-check",
        "POST",
        JSON.parse(draft),
      );
      setChecked({ draft, result });
    });
  const svg = useRef<SVGSVGElement>(null);
  const point = (e: React.PointerEvent<SVGSVGElement>) => {
    const a = svg.current!.createSVGPoint();
    a.x = e.clientX;
    a.y = e.clientY;
    const v = a.matrixTransform(svg.current!.getScreenCTM()!.inverse());
    return [
      Math.max(0, Math.min(m.width, v.x)),
      Math.max(0, Math.min(m.height, v.y)),
    ];
  };
  const edge = Math.max(1, Math.max(m.width, m.height) / 220),
    handle = edge * 2.8;
  const change = (i: number, rect: number[]) =>
    setBoxes((prev) =>
      prev.map((b, k) => (k === i ? { ...b, xyxy: rect } : b)),
    );
  const start = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!det) return;
    const p = point(e),
      target = e.target as SVGElement;
    const index =
      target.dataset.index === undefined ? -1 : Number(target.dataset.index);
    e.currentTarget.setPointerCapture(e.pointerId);
    if (index < 0) {
      const rect = [...p, ...p];
      setBoxes([...boxes, { label, xyxy: rect }]);
      setEmpty(false);
      setSelected(boxes.length);
      setDrag({ i: boxes.length, start: p, rect, type: "new" });
    } else {
      setSelected(index);
      setLabel(boxes[index].label);
      setDrag({
        i: index,
        start: p,
        rect: boxes[index].xyxy,
        type: target.dataset.handle ?? "move",
      });
    }
  };
  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    if (!drag) return;
    const p = point(e);
    let [x, y, a, b] = drag.rect;
    if (drag.type === "move") {
      const dx = Math.max(-x, Math.min(m.width - a, p[0] - drag.start[0])),
        dy = Math.max(-y, Math.min(m.height - b, p[1] - drag.start[1]));
      change(drag.i, [x + dx, y + dy, a + dx, b + dy]);
      return;
    }
    if (drag.type === "new") {
      [x, y] = drag.start;
      [a, b] = p;
    } else {
      if (drag.type.includes("l")) x = p[0];
      else a = p[0];
      if (drag.type.includes("t")) y = p[1];
      else b = p[1];
    }
    change(drag.i, [
      Math.min(x, a),
      Math.min(y, b),
      Math.max(x, a),
      Math.max(y, b),
    ]);
  };
  const end = () => {
    if (drag) {
      setBoxes((prev) =>
        prev.filter(
          (b) => b.xyxy[2] - b.xyxy[0] >= 1 && b.xyxy[3] - b.xyxy[1] >= 1,
        ),
      );
      setDrag(null);
    }
  };
  const remove = () => {
    setBoxes(boxes.filter((_, i) => i !== selected));
    setSelected(-1);
  };
  const dirty =
    (!det && label !== (m.label ?? -1)) ||
    (det &&
      (JSON.stringify(boxes) !== JSON.stringify(m.boxes) ||
        empty !== (m.done && !m.boxes.length))) ||
    group !== m.group ||
    excluded !== m.excluded;
  const leave = (next: () => void) => {
    if (!dirty || window.confirm("Discard the unsaved changes to this image?"))
      next();
  };
  const canSave =
    !busy &&
    !drag &&
    (excluded || (det ? !queue || boxes.length > 0 || empty : label >= 0));
  const saveButton = useRef<HTMLButtonElement>(null);
  const saving = useRef(false);
  useEffect(() => {
    const shortcut = (event: KeyboardEvent) => {
      if (
        event.key === "Enter" &&
        (event.ctrlKey || event.metaKey) &&
        !event.repeat
      ) {
        event.preventDefault();
        saveButton.current?.click();
      }
    };
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  }, []);
  const save = async () => {
    if (saving.current || !canSave) return;
    saving.current = true;
    const route = location.hash;
    try {
      const ok = await act(
        () =>
          api("media/" + m.id, "PATCH", {
            ...(m.source || m.event_source ? {} : { group }),
            excluded,
            ...(det
              ? { boxes, done: !!boxes.length || empty }
              : { label: label < 0 ? null : label, done: label >= 0 }),
          }),
        "Annotation saved",
      );
      if (ok && location.hash === route) afterSave();
    } finally {
      saving.current = false;
    }
  };
  return (
    <div className="annotation">
      <div className="annot-top">
        <b>{m.name}</b>
        <small>
          {m.excluded ? "Excluded" : m.done ? "Annotated" : "Needs annotation"}{" "}
          · {m.width} × {m.height} px
        </small>
      </div>
      <p>
        {det
          ? "Drag across an object to draw a box. Drag a box to move it or a corner to resize it. For a clean image, confirm there are no objects."
          : "Choose one label for the whole image, then save your annotation."}
      </p>
      <div className="annotation-toolbar">
        <label>
          {det ? "Box class" : "Image label"}
          <select
            aria-label={det ? "Box class" : "Image label"}
            value={label}
            onChange={(e) => {
              const n = +e.target.value;
              setLabel(n);
              if (det && selected >= 0)
                setBoxes(
                  boxes.map((b, i) =>
                    i === selected ? { ...b, label: n } : b,
                  ),
                );
            }}
          >
            {!det && (
              <option value={-1} disabled>
                Choose a label
              </option>
            )}
            {classes.map((l, i) => (
              <option key={l} value={i}>
                {l}
              </option>
            ))}
          </select>
        </label>
        {d.practice_ids.includes(m.id) && (
          <button
            className="soft"
            disabled={busy || !!drag}
            onClick={checkAnswer}
          >
            Check my annotation
          </button>
        )}
        <button
          className="primary"
          ref={saveButton}
          title="Save (Ctrl+Enter)"
          disabled={!canSave}
          onClick={save}
        >
          <Save />
          {queue
            ? "Save & next"
            : returnToGrid
              ? "Save & return"
              : "Save annotation"}
        </button>
        {queue && (
          <button
            className="soft"
            disabled={busy || !skip}
            onClick={() => skip && leave(skip)}
          >
            Skip
          </button>
        )}
        <button className="soft" disabled={busy} onClick={() => leave(browse)}>
          <Images /> Browse images
        </button>
      </div>
      {feedback && (
        <p role="status" className="practice-feedback">
          <b>
            {feedback.correct
              ? "Reference match. "
              : "Compare with the reference. "}
          </b>
          {feedback.message}
          {!!feedback.reference.length &&
            " The dashed blue box is the reference."}
        </p>
      )}
      {det && (
        <div className="actions">
          <button
            className="soft small"
            disabled={selected < 0 || !boxes[selected]}
            onClick={remove}
          >
            <X />
            Delete box
          </button>
          <label
            className={
              "check " + (feedback?.highlight_empty ? "highlight-check" : "")
            }
          >
            <input
              type="checkbox"
              disabled={!!boxes.length}
              checked={empty && !boxes.length}
              onChange={(e) => setEmpty(e.target.checked)}
            />
            Confirm this image contains no objects
          </label>
        </div>
      )}
      <div className="annot-canvas">
        <svg
          ref={svg}
          aria-label={det ? "Bounding box editor" : "Image to classify"}
          viewBox={"0 0 " + m.width + " " + m.height}
          onPointerDown={start}
          onPointerMove={move}
          onPointerUp={end}
          onPointerCancel={end}
        >
          <image href={file(m.id)} width={m.width} height={m.height} />
          {det &&
            boxes.map((b, i) => {
              const [x, y, a, c] = b.xyxy;
              return (
                <g key={i}>
                  <rect
                    data-index={i}
                    x={x}
                    y={y}
                    width={a - x}
                    height={c - y}
                    fill={i === selected ? "#ff8e2826" : "#53d4b31a"}
                    stroke={i === selected ? "#ff9a50" : "#53d4b3"}
                    strokeWidth={edge}
                  />
                  <text
                    x={x + edge}
                    y={Math.max(edge * 6, y - edge)}
                    fill="white"
                    stroke="black"
                    paintOrder="stroke"
                    strokeWidth={edge * 0.6}
                    fontSize={edge * 6}
                    pointerEvents="none"
                  >
                    {classes[b.label]}
                  </text>
                  {i === selected &&
                    [
                      [x, y, "lt"],
                      [a, y, "rt"],
                      [x, c, "lb"],
                      [a, c, "rb"],
                    ].map(([xx, yy, key]) => (
                      <rect
                        key={key}
                        data-index={i}
                        data-handle={key}
                        x={Number(xx) - handle}
                        y={Number(yy) - handle}
                        width={handle * 2}
                        height={handle * 2}
                        fill="white"
                        stroke="#ff9a50"
                      />
                    ))}
                </g>
              );
            })}
          {feedback?.reference.map((b, i) => (
            <rect
              key={i}
              aria-label="Reference box"
              x={b.xyxy[0]}
              y={b.xyxy[1]}
              width={b.xyxy[2] - b.xyxy[0]}
              height={b.xyxy[3] - b.xyxy[1]}
              fill="none"
              stroke="#62caff"
              strokeWidth={edge * 1.4}
              strokeDasharray={edge * 4 + " " + edge * 2}
              pointerEvents="none"
            />
          ))}
        </svg>
      </div>
      <div>
        <label>
          {m.source ? "Source video" : m.event_source ? "Source recording" : "Object or scene group"}
          <input
            value={
              m.source
                ? (d.media.find((x) => x.id === m.source)?.name ?? m.group)
                : group
            }
            disabled={!!(m.source || m.event_source)}
            onChange={(e) => setGroup(e.target.value)}
          />
        </label>
      </div>
      <div className="actions">
        <label className="check">
          <input
            type="checkbox"
            checked={excluded}
            onChange={(e) => setExcluded(e.target.checked)}
          />
          Exclude from dataset
        </label>
      </div>
    </div>
  );
}

export function Split({ d }: Pick<StageProps, "d">) {
  return (
    <details className="panel optional">
      <summary>Dataset split details</summary>
      <div className="section-title">
        <h2>Dataset splits</h2>
        <small>Source groups · {d.split.groups}</small>
      </div>
      <div className="split-strip">
        {Object.entries(parts).map(([k, n]) => (
          <div key={k}>
            <span className={"dot " + k} />
            {n}
            <b>{d.split.parts[k].length}</b>
          </div>
        ))}
      </div>
      <div className="table-scroll">
        <table>
          <thead>
            <tr>
              <th>Class</th>
              {Object.entries(parts).map(([k, n]) => (
                <th key={k}>{n}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {d.project.classes.map((name, i) => (
              <tr key={name}>
                <td>{name}</td>
                {Object.keys(parts).map((k) => (
                  <td
                    key={k}
                    className={!d.split.counts[k][i] ? "warn-text" : ""}
                  >
                    {d.split.counts[k][i] || "No examples"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {d.split.errors.map((s) => (
        <p className="notice" key={s}>
          {s}
        </p>
      ))}
    </details>
  );
}
export function Annotator(props: StageProps) {
  const { d, imageId, go } = props;
  const [cursor, setCursor] = useState("");
  const [grid, setGrid] = useState(() => loadBrowseState(d.project.id));
  useEffect(() => {
    try {
      sessionStorage.setItem(
        "image-browser:" + d.project.id,
        JSON.stringify(grid),
      );
    } catch {
      /* Keep the current tab usable when storage is unavailable. */
    }
  }, [grid, d.project.id]);
  const updateGrid = (change: Partial<BrowseState>) =>
    setGrid((prev) => ({ ...prev, ...change }));
  const images = d.media.filter((m) => m.kind === "image");
  const included = images.filter((m) => !m.excluded);
  const pending = included.filter((m) => !m.done);
  const review = images.find((m) => m.id === imageId);
  const index = Math.max(
    0,
    pending.findIndex((m) => m.id === cursor),
  );
  const current = review ?? pending[index];
  const next =
    pending.length > 1 ? pending[(index + 1) % pending.length] : undefined;
  const browse = () => go(2, "browse");
  const returnToGrid = !!review && grid.selected === review.id;
  const advance = () => setCursor(next?.id ?? "");
  const open = (id: string) => {
    updateGrid({ selected: id });
    go(2, id);
  };
  if (imageId === "browse")
    return (
      <ImageBrowser
        images={images}
        classes={d.project.classes}
        detection={d.project.mode === "detection"}
        state={grid}
        update={updateGrid}
        open={open}
        queue={() => {
          setCursor("");
          go(2);
        }}
      />
    );
  return (
    <div className="stack">
      {!images.length && <Importer {...props} />}
      <section className="panel">
        <div className="section-title">
          <h2>
            <ScanLine />
            {review ? "Edit annotation" : "Annotation queue"}
          </h2>
          <small aria-live="polite">
            {included.length - pending.length} of {included.length} annotated
          </small>
        </div>
        {current ? (
          <Editor
            key={current.id}
            m={current}
            props={props}
            queue={!review}
            browse={browse}
            skip={next ? advance : undefined}
            returnToGrid={returnToGrid}
            afterSave={
              review
                ? () => {
                    if (returnToGrid) browse();
                  }
                : advance
            }
          />
        ) : (
          <div className="empty">
            <ScanLine />
            <h3>
              {images.length ? "No images left to annotate" : "No images yet"}
            </h3>
            {images.length ? (
              <button className="soft" onClick={browse}>
                <Images />
                Browse images
              </button>
            ) : (
              <p>Import images or extract frames from a video.</p>
            )}
          </div>
        )}
      </section>
      {!!images.length && <Importer {...props} />}
      <Split d={d} />
    </div>
  );
}

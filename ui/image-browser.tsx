import { useEffect, useRef } from "react";
import { ChevronLeft, ChevronRight, Check } from "lucide-react";
import { Media } from "./types";

export const PAGE_SIZE = 48;
export type BrowseState = {
  query: string;
  status: string;
  label: string;
  page: number;
  selected: string;
};
const defaults: BrowseState = {
  query: "",
  status: "all",
  label: "",
  page: 1,
  selected: "",
};

export function loadBrowseState(project: string): BrowseState {
  try {
    const saved = JSON.parse(
      sessionStorage.getItem("image-browser:" + project) ?? "{}",
    );
    if (
      Number.isInteger(saved.page) &&
      saved.page > 0 &&
      [saved.query, saved.label, saved.selected].every(
        (v) => typeof v === "string",
      ) &&
      ["all", "todo", "done", "excluded"].includes(saved.status)
    )
      return saved;
  } catch {
    /* Storage is optional; browsing also works in memory. */
  }
  return defaults;
}

function imageStatus(image: Media) {
  if (image.excluded) return "Excluded";
  return image.done ? "Annotated" : "Unannotated";
}

export function ImageBrowser({
  images,
  classes,
  detection,
  state,
  update,
  open,
  queue,
}: {
  images: Media[];
  classes: string[];
  detection: boolean;
  state: BrowseState;
  update: (change: Partial<BrowseState>) => void;
  open: (id: string) => void;
  queue: () => void;
}) {
  const query = state.query.trim().toLowerCase();
  const filtered = images.filter((image) => {
    if (!image.name.toLowerCase().includes(query)) return false;
    if (state.status === "excluded" && !image.excluded) return false;
    if (state.status === "todo" && (image.done || image.excluded)) return false;
    if (state.status === "done" && (!image.done || image.excluded))
      return false;
    if (!state.label) return true;
    if (state.label === "empty") return image.done && image.boxes.length === 0;
    const label = Number(state.label);
    return detection
      ? image.boxes.some((b) => b.label === label)
      : image.label === label;
  });
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const page = Math.min(state.page, pages);
  const visible = filtered.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE);
  const selected = images.find((image) => image.id === state.selected);
  const selectedRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const tile = selectedRef.current;
    if (tile) {
      tile.focus({ preventScroll: true });
      tile.scrollIntoView({ block: "nearest" });
    }
  }, []);
  const filter = (change: Partial<BrowseState>) =>
    update({ ...change, page: 1 });
  return (
    <section className="panel image-browser">
      <header className="section-title">
        <h2>
          Browse images <em>{filtered.length}</em>
        </h2>
        <button className="soft" onClick={queue}>
          Annotation queue
        </button>
      </header>
      <div className="browse-filters">
        <label>
          Search by filename
          <input
            type="search"
            value={state.query}
            onChange={(e) => filter({ query: e.target.value })}
          />
        </label>
        <label>
          Annotation status
          <select
            aria-label="Annotation status"
            value={state.status}
            onChange={(e) => filter({ status: e.target.value })}
          >
            <option value="all">All statuses</option>
            <option value="todo">Unannotated</option>
            <option value="done">Annotated</option>
            <option value="excluded">Excluded</option>
          </select>
        </label>
        <label>
          Class
          <select
            aria-label="Class"
            value={state.label}
            onChange={(e) => filter({ label: e.target.value })}
          >
            <option value="">All classes</option>
            {classes.map((name, i) => (
              <option key={name} value={i}>
                {name}
              </option>
            ))}
            {detection && <option value="empty">No objects</option>}
          </select>
        </label>
      </div>
      {selected && !filtered.some((image) => image.id === selected.id) && (
        <p className="browse-selection">
          Selected image outside these filters:{" "}
          <button className="text-btn" onClick={() => open(selected.id)}>
            {selected.name}
          </button>
        </p>
      )}
      {filtered.length > 0 ? (
        <>
          <nav className="browse-pages" aria-label="Image pages">
            <small>
              {(page - 1) * PAGE_SIZE + 1}–
              {Math.min(page * PAGE_SIZE, filtered.length)} of {filtered.length}
            </small>
            <button
              className="icon"
              aria-label="Previous page"
              disabled={page === 1}
              onClick={() => update({ page: page - 1 })}
            >
              <ChevronLeft />
            </button>
            <label className="inline">
              Page{" "}
              <select
                aria-label="Page number"
                value={page}
                onChange={(e) => update({ page: Number(e.target.value) })}
              >
                {Array.from({ length: pages }, (_, i) => (
                  <option key={i} value={i + 1}>
                    {i + 1}
                  </option>
                ))}
              </select>{" "}
              of {pages}
            </label>
            <button
              className="icon"
              aria-label="Next page"
              disabled={page === pages}
              onClick={() => update({ page: page + 1 })}
            >
              <ChevronRight />
            </button>
          </nav>
          <div className="image-grid">
            {visible.map((image) => {
              const chosen = image.id === state.selected;
              return (
                <button
                  key={image.id}
                  ref={chosen ? selectedRef : undefined}
                  aria-pressed={chosen}
                  className="image-tile"
                  aria-label={image.name}
                  title={image.name}
                  onClick={() => open(image.id)}
                >
                  <img
                    src={"/api/media/" + image.id + "/thumbnail"}
                    loading="lazy"
                    decoding="async"
                    alt=""
                  />
                  <b>{image.name}</b>
                  <small>
                    {imageStatus(image)}
                    {chosen && <Check size={14} aria-label="Selected" />}
                  </small>
                </button>
              );
            })}
          </div>
        </>
      ) : (
        <div className="empty">
          <h3>No matching images</h3>
          <button
            className="soft"
            onClick={() => filter({ query: "", status: "all", label: "" })}
          >
            Clear filters
          </button>
        </div>
      )}
    </section>
  );
}

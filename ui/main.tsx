import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  ArrowUpRight,
  BarChart3,
  Camera,
  ChevronRight,
  CircleDot,
  FlaskConical,
  Folder,
  FolderOpen,
  Focus,
  Grid2X2,
  Images,
  Layers3,
  LoaderCircle,
  Menu,
  Monitor,
  Plus,
  ScanLine,
  Search,
  Target,
  Table2,
  X,
} from "lucide-react";
import {
  Act,
  active,
  api,
  date,
  Detail,
  TableDetail, StudioProject, TableRun,
  Mode,
  modes,
  Project,
  Run,
  status,
} from "./types";
import { NextAction } from "./guidance";
import { ProjectForm } from "./project";
import { Capture, Annotator } from "./workspace";
import { Training, Evaluation } from "./runs";
import { Events } from "./events";
import { Tabular } from "./tabular";
import { WeightExamples } from "./weight-program";
import "./style.css";

const steps = [
  ["Task", Target],
  ["Capture conditions", Camera],
  ["Annotate images", ScanLine],
  ["Training", FlaskConical],
  ["Evaluate & export", BarChart3],
  ["Events", Layers3],
] as const;
const tableSteps = [
  ["Task", Target],
  ["CSV & columns", Table2],
  ["Training", FlaskConical],
  ["Results", BarChart3],
] as const;
function route() {
  return location.hash.slice(1).split("/");
}
function navigate(id: string, step = 0, run = "") {
  location.hash = id
    ? id === "experiments"
      ? "experiments"
      : id + "/" + step + (run ? "/" + run : "")
    : "";
}
function Logo() {
  return (
    <span className="logo-mark">
      <Focus size={30} strokeWidth={2.1} />
      <i />
    </span>
  );
}
function App() {
  const [path, setPath] = useState(route),
    id = path[0] || "",
    step = Math.max(0, Math.min(5, Number(path[1]) || 0)),
    globalRuns = id === "experiments",
    inProject = !!id && !globalRuns;
  const [projects, setProjects] = useState<StudioProject[]>([]),
    [detail, setDetail] = useState<Detail | TableDetail | null>(null),
    [allRuns, setAllRuns] = useState<{ r: Run | TableRun; p: StudioProject }[]>([]);
  const [busy, setBusy] = useState(false),
    [message, setMessage] = useState<{ text: string; error: boolean } | null>(
      null,
    ),
    [modal, setModal] = useState(false),
    [mobile, setMobile] = useState(false);
  const [query, setQuery] = useState(""),
    [filter, setFilter] = useState("all");
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (modal) dialog.current?.showModal();
  }, [modal]);
  const routeRef = useRef(id);
  routeRef.current = id;
  const refresh = useCallback(async () => {
    const ps = await api<StudioProject[]>("projects");
    setProjects(ps);
    if (inProject) {
      const d = await api<Detail | TableDetail>("projects/" + id);
      if (routeRef.current === id) setDetail(d);
    } else if (globalRuns) {
      const list = await api<{ r: Run | TableRun; p: StudioProject }[]>("experiments");
      if (routeRef.current === id) setAllRuns(list);
    }
  }, [id, inProject, globalRuns]);
  useEffect(() => {
    const fn = () => {
      setPath(route());
      setMobile(false);
      setModal(false);
    };
    window.addEventListener("hashchange", fn);
    return () => window.removeEventListener("hashchange", fn);
  }, []);
  useEffect(() => {
    refresh().catch((e) => setMessage({ text: e.message, error: true }));
  }, [refresh]);
  useEffect(() => {
    if (!(globalRuns || detail?.runs.some(active))) return;
    const t = setInterval(
      () =>
        refresh().catch((e) => setMessage({ text: e.message, error: true })),
      2200,
    );
    return () => clearInterval(t);
  }, [detail?.runs.some(active), refresh, globalRuns]);
  useEffect(() => {
    if (!message || message.error) return;
    const t = setTimeout(() => setMessage(null), 4000);
    return () => clearTimeout(t);
  }, [message]);
  const act: Act = async (work, success) => {
    setBusy(true);
    setMessage(null);
    try {
      await work();
      await refresh();
      if (success) setMessage({ text: success, error: false });
      return true;
    } catch (e) {
      setMessage({
        text: e instanceof Error ? e.message : "Operation failed",
        error: true,
      });
      return false;
    } finally {
      setBusy(false);
    }
  };
  const go = (s: number, run = "") => navigate(id, s, run);
  const current = inProject && detail?.project.id === id ? detail : null;
  const isTable = current && "table" in current;
  const workflow = isTable ? tableSteps : steps;
  const example = async (mode: Mode) => {
    let p: Project | undefined;
    if (
      (await act(async () => {
        p = await api<Project>("example?mode=" + mode, "POST");
      })) &&
      p
    )
      navigate(p.id, 2);
  };
  const filtered = projects.filter(
    (p) =>
      p.name.toLowerCase().includes(query.toLowerCase()) &&
      (filter === "all" || filter === p.mode),
  );
  const openCreate = () => {
    setMessage(null);
    setModal(true);
  };
  const stageProps = current
    ? {

        busy,
        act,
        go,
        runId: step === 2 && !isTable ? "" : path[2] || "",
        imageId: step === 2 ? path[2] : undefined,
      }
    : null;
  return (
    <div className="shell">
      {mobile && (
        <button
          className="scrim"
          aria-label="Close menu"
          onClick={() => setMobile(false)}
        />
      )}
      <aside className={mobile ? "sidebar open" : "sidebar"}>
        <button className="brand" onClick={() => navigate("")}>
          <Logo />
          ModelFabric
        </button>
        <div className="nav-title">Studio</div>
        <button
          className={"nav " + (!globalRuns ? "selected" : "")}
          onClick={() => navigate("")}
        >
          <Grid2X2 />
          Projects
        </button>
        <button
          className={"nav " + (globalRuns ? "selected" : "")}
          onClick={() => navigate("experiments")}
        >
          <FlaskConical />
          Experiments
        </button>
        {current && (
          <>
            <div className="nav-title project-nav-title">Workflow</div>
            {workflow.map(([n, I], i) => (
              <button
                className={"nav " + (step === i ? "sub-on" : "")}
                key={n}
                onClick={() => go(i)}
              >
                <I />
                {n}
              </button>
            ))}
          </>
        )}
        <div className="sidebar-foot">
          <span className="server-icon">
            <Monitor />
          </span>
          <div>
            <b>Local studio</b>
            <small>
              <i /> On this computer
            </small>
          </div>
        </div>
      </aside>
      <main>
        <header className="topbar">
          <button
            className="icon mobile-menu"
            aria-label="Menu"
            onClick={() => setMobile(true)}
          >
            <Menu />
          </button>
          <Folder size={16} />
          <button onClick={() => navigate("")}>Studio</button>
          <ChevronRight size={14} />
          {inProject ? (
            <>
              <button onClick={() => navigate("")}>Projects</button>
              <ChevronRight size={14} />
              <strong>{current?.project.name ?? "Project"}</strong>
            </>
          ) : (
            <strong>{globalRuns ? "Experiments" : "Projects"}</strong>
          )}
          <span className="local">
            <span />
            Local
          </span>
        </header>
        <div className="content">
          {!inProject && !globalRuns && (
            <>
              <div className="page-head">
                <div>
                  <h1>Workspace</h1>
                  <p>Your projects, datasets and experiments.</p>
                </div>
                <button className="primary" onClick={openCreate}>
                  <Plus />
                  New project
                </button>
              </div>
              <div className="hero">
                <div className="hero-copy">
                  <div className="hero-kicker">
                    <ScanLine size={15} /> Practice project
                  </div>
                  <h2>Bearing inspection</h2>
                  <p>
                    Practice on 30 synthetic bearing images. Assign a label to
                    each image or draw boxes around cracks.
                  </p>
                  <button
                    disabled={busy}
                    onClick={() => example("classification")}
                  >
                    Label images <ArrowUpRight size={15} />
                  </button>
                  <button disabled={busy} onClick={() => example("detection")}>
                    Draw boxes <ScanLine size={15} />
                  </button>
                </div>
                <div className="hero-art" aria-hidden="true">
                  <div
                    className="scan-img"
                    style={{ backgroundImage: "url(/api/preview.png)" }}
                  />
                  <div className="scan-frame">
                    <i />
                    <i />
                    <i />
                    <i />
                  </div>
                </div>
              </div>
              <WeightExamples busy={busy} act={act} open={id=>navigate(id,2)} />
              <div className="stats">
                {[
                  [FolderOpen, "Projects", projects.length],
                  [
                    Images,
                    "Images",
                    projects.reduce((s, p) => s + (p.images ?? 0), 0),
                  ],
                  [
                    FlaskConical,
                    "Experiments",
                    projects.reduce((s, p) => s + (p.experiments ?? 0), 0),
                  ],
                ].map(([I, n, v], i) => {
                  const Icon = I as typeof FolderOpen;
                  return (
                    <div className="stat" key={i}>
                      <span className={"stat-icon s" + i}>
                        <Icon />
                      </span>
                      <div>
                        <small>{n as string}</small>
                        <strong>{v as number}</strong>
                      </div>
                    </div>
                  );
                })}
              </div>
              <section className="panel project-list">
                <div className="section-title">
                  <h2>
                    My projects <em>{projects.length}</em>
                  </h2>
                  <div className="filters">
                    <label className="search">
                      <Search />
                      <input
                        aria-label="Search projects"
                        placeholder="Find a project"
                        value={query}
                        onChange={(e) => setQuery(e.target.value)}
                      />
                    </label>
                    <select
                      aria-label="Filter by task"
                      value={filter}
                      onChange={(e) => setFilter(e.target.value)}
                    >
                      <option value="all">All types</option>
                      {Object.entries(modes).map(([k, v]) => (
                        <option key={k} value={k}>
                          {v}
                        </option>
                      ))}
                    </select>
                  </div>
                </div>
                {filtered.length ? (
                  <div className="project-rows">
                    {filtered.map((p) => (
                      <button
                        key={p.id}
                        onClick={() =>
                          navigate(p.id, p.mode === "tabular" ? 1 : 0)
                        }
                      >
                        <span className="stat-icon s0">
                          {p.mode === "tabular" ? (
                            <Table2 />
                          ) : p.mode === "detection" ? (
                            <ScanLine />
                          ) : (
                            <Layers3 />
                          )}
                        </span>
                        <span>
                          <b>{p.name}</b>
                          <small>
                            {modes[p.mode]} ·{" "}
                            {p.mode === "tabular"
                              ? p.rows + " rows"
                              : p.images + " images"}
                          </small>
                        </span>
                        <ChevronRight />
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="empty">
                    <div className="empty-icon">
                      <FolderOpen />
                    </div>
                    <h3>
                      {projects.length
                        ? "No matching projects"
                        : "Your projects will appear here"}
                    </h3>
                    <p>
                      {projects.length
                        ? "Try a different search or filter."
                        : "Create a project with images or a CSV dataset."}
                    </p>
                    {!projects.length && (
                      <button className="soft" onClick={openCreate}>
                        <Plus />
                        Create project
                      </button>
                    )}
                  </div>
                )}
              </section>
            </>
          )}
          {globalRuns && (
            <>
              <div className="page-head">
                <div>
                  <h1>Experiments</h1>
                  <p>Training runs across your projects.</p>
                </div>
              </div>
              <section className="panel">
                {allRuns.length ? (
                  allRuns.map(({ r, p }) => (
                    <button
                      className="run-link"
                      key={r.id}
                      onClick={() => navigate(p.id, 3, r.id)}
                    >
                      <FlaskConical />
                      <b>{p.name}</b>
                      <span>{date(r.created)}</span>
                      <span className="pill">{status[r.status]}</span>
                    </button>
                  ))
                ) : (
                  <div className="empty">
                    <FlaskConical />
                    <h3>No experiments yet</h3>
                    <p>
                      Start training from a project with a prepared dataset.
                    </p>
                  </div>
                )}
              </section>
            </>
          )}
          {inProject &&
            (current && stageProps ? (
              <>
                <div className="page-head">
                  <div>
                    <div className="eyebrow">
                      <span />
                      {modes[current.project.mode]}
                    </div>
                    <h1>{current.project.name}</h1>
                  </div>
                  <span className="pill">
                    {isTable ? (
                      <>
                        <Table2 size={15} /> {current.table?.count ?? 0} rows
                      </>
                    ) : (
                      <>
                        <Images size={15} />
                        {
                          current.media.filter((m) => m.kind === "image").length
                        }{" "}
                        images
                      </>
                    )}
                  </span>
                </div>
                <nav className="steps" aria-label="Project workflow">
                  {workflow.map(([n, I], i) => (
                    <button
                      className={step === i ? "on" : ""}
                      key={n}
                      onClick={() => go(i)}
                    >
                      <I />
                      {n}
                    </button>
                  ))}
                </nav>
                {!isTable && step < 5 && (
                  <NextAction {...stageProps} d={current} step={step} />
                )}
                <div key={id + "/" + step}>
                  {step === 0 ? (
                    <ProjectForm
                      initial={current.project}
                      busy={busy}
                      act={act}
                      onDone={() => {}}
                    />
                  ) : isTable ? (
                    <Tabular {...stageProps} d={current} step={step} />
                  ) : step === 1 ? (
                    <Capture {...stageProps} d={current} />
                  ) : step === 2 ? (
                    <Annotator {...stageProps} d={current} />
                  ) : step === 3 ? (
                    <Training key={current.project.id} {...stageProps} d={current} />
                  ) : step === 5 ? (
                    <Events {...stageProps} d={current} />
                  ) : (
                    <Evaluation {...stageProps} d={current} />
                  )}
                </div>
              </>
            ) : (
              <p>Loading project…</p>
            ))}
        </div>
      </main>
      {modal && (
        <dialog
          ref={dialog}
          onCancel={() => setModal(false)}
          className="modal"
          aria-label="New project"
          onKeyDown={(e) => {
            if (e.key === "Escape") setModal(false);
          }}
        >
          <ProjectForm
            busy={busy}
            act={act}
            close={() => setModal(false)}
            onDone={(p) => {
              setModal(false);
              navigate(p.id, 1);
            }}
          />
          {message?.error && (
            <div role="alert" className="toast error">
              {message.text}
              <button
                className="icon"
                aria-label="Dismiss notification"
                onClick={() => setMessage(null)}
              >
                <X />
              </button>
            </div>
          )}
        </dialog>
      )}
      {message && !modal && (
        <div role="alert" className={"toast " + (message.error ? "error" : "")}>
          <CircleDot />
          <span>{message.text}</span>
          <button
            className="icon"
            aria-label="Dismiss notification"
            onClick={() => setMessage(null)}
          >
            <X />
          </button>
        </div>
      )}
      {busy && (
        <div role="status" className="working">
          <LoaderCircle /> Working…
        </div>
      )}
    </div>
  );
}
createRoot(document.getElementById("root")!).render(<App />);

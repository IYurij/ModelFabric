import { active, api, Run, StageProps } from "./types";

export function NextAction({
  d,
  go,
  act,
  busy,
  step,
}: StageProps & { step: number }) {
  const latest = d.runs[0];
  const running = d.runs.find(active);
  if (step === 3) return null;
  let action: string;
  let hint: string;
  let click: () => void;
  if (running) {
    hint =
      running.status === "training"
        ? "Learning from your images · pass " +
          Math.min(running.config.epochs, running.history.length + 1) +
          " of " +
          running.config.epochs
        : "The experiment is processing your results.";
    action = "View progress";
    click = () => go(3, running.id);
  } else if (!d.media.some((m) => m.kind === "image")) {
    if (step === 1) return null;
    const video = d.media.some((m) => m.kind === "video");
    hint = video
      ? "Choose a frame from your video to label."
      : "Start with images of the objects you want the model to recognize.";
    action = video ? "Choose a video frame" : "Add images";
    click = () => go(1);
  } else if (d.split.pending) {
    if (step === 2) return null;
    hint = "Finish labeling the remaining images before training.";
    action =
      "Continue labeling · " +
      d.split.pending +
      (d.split.pending === 1 ? " image left" : " images left");
    click = () => go(2);
  } else if (d.split.blockers.length) {
    const issue = d.split.blockers[0];
    hint = issue.message;
    action = issue.action;
    if (step === issue.step && issue.code === "sources") return null;
    click = () => go(issue.step, issue.code === "classes" ? "browse" : "");
  } else if (
    latest?.best != null &&
    (latest.dataset_version ?? latest.version) === d.version
  ) {
    if (step === 4) return null;
    hint = "Your model has results to review.";
    action = "Review results";
    click = () => go(4, latest.id);
  } else {
    action = d.runs.length ? "Train a new model" : "Train first model";
    hint = "Your labeled images are ready for training.";
    click = async () => {
      let run: Run | undefined;
      const ok = await act(async () => {
        run = await api<Run>("projects/" + d.project.id + "/train", "POST", {});
      }, "Training started");
      if (ok && run) go(3, run.id);
    };
  }
  return (
    <aside className="next-action">
      <p>{hint}</p>
      <button className="soft" disabled={busy} onClick={click}>
        {action}
      </button>
    </aside>
  );
}

export type Rect = [number, number, number, number];
export type Role = { id: string; name: string; label: string };
export type Signal = {
  id: string;
  name: string;
  role: string;
  kind: "action" | "state";
  source: "" | "manual" | "line" | "classifier" | "motion";
  tolerance: number;
  minimum: number;
  line: Rect;
  direction: 1 | -1;
  model: string;
  positive: string;
  obscured: string;
  confidence: number;
};
export type Condition = { signal: string; seconds: number };
export type Step = {
  action: string;
  conditions: Condition[];
  delay: number | null;
};
export type Rule = {
  name: string;
  roles: Role[];
  signals: Signal[];
  steps: Step[];
  plate_role: string;
  plate_label: string;
};
export type Draft = { id: string; revision: number; rule: Rule };
export type Mark = {
  signal: string;
  track: string;
  start: number;
  end: number;
  value: "active" | "inactive" | "unknown";
};
export type Box = { track: string; label: string; rect: Rect; frame?: number };
export type Reference = {
  id: string;
  track: string;
  start: number;
  end: number;
  plate: string;
};
export type Notes = {
  marks: Mark[];
  boxes: (Box & { frame: number })[];
  references: Reference[];
  reference_complete: boolean;
};
export type Clip = {
  notes: Notes & { version: number };
  history: { id: string; revision: number; created: string; mode: string }[];
  recording: string;
  split: "development" | "test";
};
export type Clock = { times: number[]; end: number };
export type Model = {
  id: string;
  name: string;
  classes: string[];
  project?: string;
};
export type Workspace = {
  scenarios: Draft[];
  classifiers: Model[];
  crop_projects: Model[];
  analyses: {
    id: string;
    source: string;
    name: string;
    run: string;
    created: string;
  }[];
};
export type Trace = {
  step: number;
  action: string;
  time: number;
  track: string;
  conditions: Mark[];
};
export type Near = {
  actors: Record<string, string>;
  trace: Trace[];
  time: number;
  reason: string;
};
export type Event = {
  id: string;
  start: number;
  end: number;
  track: string;
  actors: Record<string, string>;
  trace: Trace[];
  uncertain: boolean;
  plate: null | {
    text: string | null;
    status: string;
    error?: string;
    crops: { track: string; time: number; image: string; reading: string }[];
  };
  review: null | { status: string; plate: string };
};
export type Trial = {
  id: string;
  scenario: string;
  source: string;
  analysis: string;
  revision: number;
  created: string;
  mode: string;
  rule: Rule;
  marks: Mark[];
  boxes: Box[];
  events: Event[];
  near: Near[];
};
export type Comparison = {
  matches: { event: string; reference: string; error: number }[];
  false: string[];
  missed: Reference[];
  readable: number;
  exact: number;
};
export type Report = {
  overlap: string[];
  tp: number;
  fp: number;
  fn: number;
  precision: number | null;
  recall: number | null;
  timing: number | null;
  exact: number;
  readable: number;
  clips: (Comparison & { result: string; name: string; recording: string })[];
};
export const id = () => crypto.randomUUID();
export function signal(
  name: string,
  role: string,
  kind: Signal["kind"],
  source: Signal["source"] = "manual",
): Signal {
  return {
    id: id(),
    name,
    role,
    kind,
    source,
    tolerance: 4,
    minimum: 0,
    line: [0.5, 1, 0.5, 0],
    direction: 1,
    model: "",
    positive: "",
    obscured: "",
    confidence: 0.5,
  };
}
export function blank(): Draft {
  return {
    id: "",
    revision: 0,
    rule: {
      name: "New scenario",
      roles: [],
      signals: [],
      steps: [],
      plate_role: "",
      plate_label: "",
    },
  };
}
export function template(
  kind: "Parcel" | "School bus",
  classes: string[],
): Rule {
  const role = (name: string, label: string) => ({
    id: id(),
    name,
    label: classes.find((c) => c.toLowerCase() === label) ?? classes[0],
  });
  if (kind === "Parcel") {
    const parcel = role("Parcel", "box"),
      enter = signal("Enters", parcel.id, "action", "line"),
      exit = signal("Exits", parcel.id, "action", "line");
    enter.line = [0.25, 1, 0.25, 0];
    exit.line = [0.75, 1, 0.75, 0];
    return {
      name: "Parcel enters and exits",
      roles: [parcel],
      signals: [enter, exit],
      steps: [enter, exit].map((s) => ({
        action: s.id,
        conditions: [],
        delay: null,
      })),
      plate_role: "",
      plate_label: "",
    };
  }
  const bus = role("Bus", "bus"),
    car = role("Passing vehicle", "car"),
    stop = signal("Stopped", bus.id, "state", "motion"),
    arm = signal("Arm extended", bus.id, "state", "classifier"),
    pass = signal("Passes", car.id, "action", "line");
  stop.minimum = 2;
  return {
    name: "School bus stop arm",
    roles: [bus, car],
    signals: [stop, arm, pass],
    steps: [
      {
        action: pass.id,
        conditions: [
          { signal: stop.id, seconds: 0 },
          { signal: arm.id, seconds: 0 },
        ],
        delay: null,
      },
    ],
    plate_role: car.id,
    plate_label: classes.find((c) => c.toLowerCase() === "plate") ?? "",
  };
}
export const emptyNotes = (): Notes => ({
  marks: [],
  boxes: [],
  references: [],
  reference_complete: false,
});
export const sec = (t: number) => t.toFixed(3) + " s";
export function frameAt(clock: Clock, t: number) {
  let lo = 0,
    hi = clock.times.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (clock.times[mid] <= t) lo = mid + 1;
    else hi = mid;
  }
  return Math.max(0, lo - 1);
}

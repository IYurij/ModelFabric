import { Mark, Rule, sec } from "./event-types";

export function ObservationTimeline({
  rule,
  marks,
  reference,
  at,
  end,
  chosen,
  seek,
}: {
  rule: Rule;
  marks: Mark[];
  reference: Mark[];
  at: number;
  end: number;
  chosen: (s: string) => void;
  seek: (t: number) => void;
}) {
  const rows = new Map<string, { name: string; marks: Mark[] }>();
  function collect(entries: Mark[], origin: string) {
    for (const m of entries) {
      const name =
        rule.signals.find((s) => s.id === m.signal)?.name ??
        "Removed observation";
      const key = origin + " / " + name + " / " + m.track;
      if (!rows.has(key)) rows.set(key, { name: key, marks: [] });
      rows.get(key)!.marks.push(m);
    }
  }
  collect(reference, "Marked");
  collect(marks, "Trial");
  if (!rows.size) return null;
  return (
    <details className="event-lanes">
      <summary>Observation timeline · {rows.size} tracks and signals</summary>
      <p>
        Green is active, gray is inactive, and stripes indicate unknown. Select
        an interval or an action to inspect its first frame.
      </p>
      {Array.from(rows.entries()).map(([key, row]) => (
        <div key={key}>
          <small>{row.name}</small>
          <div className="event-lane">
            {row.marks.map((m, i) => {
              const title =
                row.name +
                " · " +
                sec(m.start) +
                (m.end > m.start ? " – " + sec(m.end) + " · " + m.value : "");
              return (
                <button
                  key={i}
                  title={title}
                  aria-label={title}
                  className={"event-span " + m.value}
                  style={{
                    left: (100 * m.start) / end + "%",
                    width:
                      m.end === m.start
                        ? "4px"
                        : (100 * (m.end - m.start)) / end + "%",
                  }}
                  onClick={() => {
                    chosen(m.track);
                    seek(m.start);
                  }}
                />
              );
            })}
            <i aria-hidden="true" style={{ left: (100 * at) / end + "%" }} />
          </div>
        </div>
      ))}
    </details>
  );
}

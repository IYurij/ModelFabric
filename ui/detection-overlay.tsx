import { Box, Row, file } from "./types";

export function Overlay({ row, classes }: { row: Row; classes: string[] }) {
  const w = Math.max(row.width, row.height) / 150;
  return (
    <svg
      className="overlay"
      role="img"
      aria-label={row.name}
      viewBox={`0 0 ${row.width} ${row.height}`}
    >
      <image href={file(row.id)} width={row.width} height={row.height} />
      {[
        [row.truth, "#38dd9d"],
        [row.pred, "#ff914d"],
      ].map(
        ([list, color], k) =>
          Array.isArray(list) &&
          (list as Box[]).map((b, i) => (
            <g key={k + "-" + i}>
              <rect
                x={b.xyxy[0]}
                y={b.xyxy[1]}
                width={b.xyxy[2] - b.xyxy[0]}
                height={b.xyxy[3] - b.xyxy[1]}
                stroke={String(color)}
                strokeWidth={w}
                fill="none"
              />
              <text
                x={b.xyxy[0]}
                y={Math.max(w * 5, b.xyxy[1] + (k ? 5 : -1) * w)}
                fontSize={w * 5}
                fill={String(color)}
                stroke="black"
                strokeWidth={w * 0.7}
                paintOrder="stroke"
              >
                {classes[b.label]}
              </text>
            </g>
          )),
      )}
    </svg>
  );
}

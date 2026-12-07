import { useEffect, useState } from "react";
import { Act, api, Block, Definition } from "./types";

type Inspection = {
  parameters: number;
  revision: string;
  layers: { input: number[]; output: number[]; parameters: number }[];
};
export function useInspection(
  project: string,
  classes: number,
  draft: Definition | null,
) {
  const [answer, setAnswer] = useState<{
    draft: Definition;
    classes: number;
    info?: Inspection;
    error?: string;
  } | null>(null);
  useEffect(() => {
    if (!draft) return;
    let live = true;
    const timer = setTimeout(() => {
      api<Inspection>(`projects/${project}/architecture/check`, "POST", draft)
        .then((info) => {
          if (live) setAnswer({ draft, classes, info });
        })
        .catch((e) => {
          if (live) setAnswer({ draft, classes, error: e.message });
        });
    }, 120);
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [project, classes, draft]);
  return answer && answer.draft === draft && answer.classes === classes
    ? answer
    : null;
}

const defaults: Block[] = [
  { type: "Conv2D", filters: 8, kernel: 3, stride: 2 },
  { type: "ReLU" },
  { type: "MaxPool", size: 2 },
  { type: "Flatten" },
  { type: "Dense", units: "classes" },
];
function NumberField({
  name,
  value,
  change,
}: {
  name: string;
  value: number;
  change: (n: number) => void;
}) {
  return (
    <label>
      {name}
      <input
        type="number"
        min={1}
        step={1}
        value={Number.isFinite(value) ? value : ""}
        onChange={(e) => change(e.target.valueAsNumber)}
      />
    </label>
  );
}
export function ArchitectureEditor({
  draft,
  template,
  update,
  inspection,
  project,
  busy,
  act,
  features,
}: {
  draft: Definition;
  template: Definition;
  update: (d: Definition) => void;
  inspection: ReturnType<typeof useInspection>;
  project: string;
  busy: boolean;
  act: Act;
  features?: number;
}) {
  const [insert, setInsert] = useState(features ? "Dense" : "Conv2D");
  const blocks = draft.blocks;
  const detector = template.anchor_sizes !== undefined;
  const anchors = draft.anchor_sizes ?? [];
  const nextAnchor = [16, 32, 64, 96, 128, 192, 256, 384, 512, 640].find(
    (size) => !anchors.includes(size),
  );
  const change = (blocks: Block[]) => update({ ...draft, blocks });
  const edit = (i: number, b: Block) =>
    change(blocks.map((old, j) => (j === i ? b : old)));
  const move = (i: number, j: number) => {
    const reordered = [...blocks];
    [reordered[i], reordered[j]] = [reordered[j], reordered[i]];
    change(reordered);
  };
  return (
    <fieldset className="architecture-editor" disabled={busy}>
      <legend>Architecture editor</legend>
      <div className="actions">
        <button className="soft" type="button" onClick={() => update(template)}>
          {features
            ? "Copy dense template"
            : detector
              ? "Copy detector template"
              : "Copy small CNN template"}
        </button>
        <button className="soft" type="button" onClick={() => change([])}>
          Start empty
        </button>
      </div>
      <p>
        {features
          ? "Input · " + features + " numeric features"
          : "Input · RGB image · " +
            (detector ? "3 × 640 × 640" : "3 × 224 × 224")}
      </p>
      {blocks.map((block, i) => {
        const layer = inspection?.info?.layers[i];
        return (
          <fieldset key={i} className="architecture-block">
            <legend>
              {i + 1}. {block.type}
            </legend>
            <div className="line-fields">
              {block.type === "Conv2D" && (
                <>
                  <NumberField
                    name="Filters"
                    value={block.filters}
                    change={(filters) => edit(i, { ...block, filters })}
                  />
                  <NumberField
                    name="Kernel size"
                    value={block.kernel}
                    change={(kernel) => edit(i, { ...block, kernel })}
                  />
                  <NumberField
                    name="Stride"
                    value={block.stride}
                    change={(stride) => edit(i, { ...block, stride })}
                  />
                </>
              )}
              {block.type === "MaxPool" && (
                <NumberField
                  name="Pool size"
                  value={block.size}
                  change={(size) => edit(i, { ...block, size })}
                />
              )}
              {block.type === "Dense" && (
                <>
                  <label>
                    Output
                    <select
                      value={block.units === "classes" ? "classes" : "hidden"}
                      onChange={(e) =>
                        edit(i, {
                          type: "Dense",
                          units: e.target.value === "classes" ? "classes" : 32,
                        })
                      }
                    >
                      <option value="classes">Project classes</option>
                      <option value="hidden">Hidden features</option>
                    </select>
                  </label>
                  {typeof block.units === "number" && (
                    <NumberField
                      name="Features"
                      value={block.units}
                      change={(units) => edit(i, { ...block, units })}
                    />
                  )}
                </>
              )}
            </div>
            {layer && (
              <small>
                {layer.input.join(" × ")} → {layer.output.join(" × ")} ·{" "}
                {layer.parameters.toLocaleString("en-US")} parameters
              </small>
            )}
            <div className="actions">
              <button
                type="button"
                className="text-btn"
                disabled={!i}
                onClick={() => move(i, i - 1)}
              >
                Move up
              </button>
              <button
                type="button"
                className="text-btn"
                disabled={i === blocks.length - 1}
                onClick={() => move(i, i + 1)}
              >
                Move down
              </button>
              <button
                type="button"
                className="text-btn"
                onClick={() => change(blocks.filter((_, j) => i !== j))}
              >
                Remove
              </button>
            </div>
          </fieldset>
        );
      })}
      <div className="actions">
        <label>
          Block to add
          <select value={insert} onChange={(e) => setInsert(e.target.value)}>
            {(features
              ? defaults.filter((b) => b.type === "Dense" || b.type === "ReLU")
              : detector
                ? defaults.filter(
                    (b) => b.type !== "Dense" && b.type !== "Flatten",
                  )
                : defaults
            ).map((b) => (
              <option key={b.type}>{b.type}</option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="soft"
          onClick={() =>
            change([...blocks, defaults.find((b) => b.type === insert)!])
          }
        >
          Add block
        </button>
      </div>
      {detector && (
        <fieldset>
          <legend>Region proposals and box head</legend>
          <p>
            Anchor sizes are measured in pixels on the 640 × 640 input. The box
            head uses pooled features from each proposed region.
          </p>
          {anchors.map((value, i, sizes) => (
            <div className="actions" key={i}>
              <NumberField
                name={`Anchor size ${i + 1} (px)`}
                value={value}
                change={(n) =>
                  update({
                    ...draft,
                    anchor_sizes: sizes.map((old, j) => (j === i ? n : old)),
                  })
                }
              />
              <button
                type="button"
                className="text-btn"
                disabled={sizes.length === 1}
                onClick={() =>
                  update({
                    ...draft,
                    anchor_sizes: sizes.filter((_, j) => j !== i),
                  })
                }
              >
                Remove anchor
              </button>
            </div>
          ))}
          <button
            type="button"
            className="soft"
            disabled={anchors.length >= 8}
            onClick={() =>
              update({
                ...draft,
                anchor_sizes: [...anchors, nextAnchor!],
              })
            }
          >
            Add anchor
          </button>
          <div className="line-fields">
            <NumberField
              name="ROI pooling size"
              value={draft.roi_size!}
              change={(roi_size) => update({ ...draft, roi_size })}
            />
            <NumberField
              name="Box head features"
              value={draft.head_features!}
              change={(head_features) => update({ ...draft, head_features })}
            />
          </div>
        </fieldset>
      )}
      {inspection?.error ? (
        <p className="notice" role="alert">
          {inspection.error}
        </p>
      ) : (
        <p role="status">
          {inspection?.info
            ? `${inspection.info.parameters.toLocaleString("en-US")} total parameters`
            : "Checking layer shapes…"}
        </p>
      )}
      <button
        type="button"
        className="soft"
        disabled={!inspection?.info}
        onClick={() =>
          act(
            () => api(`projects/${project}/architecture`, "PUT", draft),
            "Project architecture saved",
          )
        }
      >
        Save project template
      </button>
      <details>
        <summary>Architecture JSON</summary>
        <pre>{JSON.stringify(draft, null, 2)}</pre>
      </details>
    </fieldset>
  );
}

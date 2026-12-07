import { useRef, useState } from "react";
import { api, Box, Mode, percent } from "./types";

type Prediction = {
  image: string;
  mode: Mode;
  width: number;
  height: number;
  classes: string[];
  pred: number | (Box & { score: number })[];
  score?: number;
  threshold: number;
};

export function TryImage({
  endpoint,
  mode,
  bearingExample,
  disabled,
}: {
  endpoint: string;
  mode: Mode;
  bearingExample: boolean;
  disabled: boolean;
}) {
  const picker = useRef<HTMLInputElement>(null);
  const [filename, setFilename] = useState("");
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function predict(file: File) {
    setLoading(true);
    setFilename(file.name);
    setError("");
    setPrediction(null);
    const form = new FormData();
    form.append("image", file);
    try {
      setPrediction(
        await api<Prediction>(endpoint, "POST", form),
      );
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Could not process this image.",
      );
    } finally {
      setLoading(false);
    }
  }
  return (
    <section className="panel">
      <h2>Try an image</h2>
      <p>
        {mode === "classification"
          ? (bearingExample
              ? "Try a bearing photo like the training images. "
              : "Try a photo of the same kind of subject as the training images. ") +
            "The classifier always picks a training label, even for an unrelated photo."
          : "Choose a photo to see this model’s detections."}
        {" "}Your dataset and scores stay the same.
      </p>
      <div className="actions">
        <input
          ref={picker}
          hidden
          aria-label="Photo to try"
          type="file"
          accept="image/*"
          disabled={disabled || loading}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void predict(f);
            e.target.value = "";
          }}
        />
        <button className="soft" disabled={disabled || loading} onClick={() => picker.current?.click()}>
          Choose photo
        </button>
        <span>{filename}</span>
      </div>
      {loading && <p role="status">Running the model on your photo…</p>}
      {error && <p role="alert">{error}</p>}
      {prediction && (
        <div aria-live="polite">
          {typeof prediction.pred === "number" ? (
            <>
              <p>
                Closest training label: <b>{prediction.classes[prediction.pred]}</b>
              </p>
              <details className="optional">
                <summary>How to read this prediction</summary>
                <p>
                  {prediction.classes[prediction.pred]} received{" "}
                  {prediction.score != null && prediction.score > 0.999
                    ? "over 99.9%"
                    : percent(prediction.score)}{" "}
                  of the score across the {prediction.classes.length} training labels.
                  Even a high score can be wrong. This model cannot check whether
                  {bearingExample ? " the photo shows a bearing." : " the photo belongs in this project."}
                </p>
              </details>
              <img
                className="trial-image"
                alt="Photo used for prediction"
                src={prediction.image}
              />
            </>
          ) : (
            <>
              <p>
                {prediction.pred.length
                  ? prediction.pred.length + " detections"
                  : "No objects found at this threshold."}{" "}
                · Threshold {prediction.threshold}
              </p>
              <svg
                role="img"
                aria-label="Predictions on the new photo"
                className="trial-image"
                viewBox={"0 0 " + prediction.width + " " + prediction.height}
              >
                <image
                  href={prediction.image}
                  width={prediction.width}
                  height={prediction.height}
                />
                {prediction.pred.map((b, i) => {
                  const [x, y, r, t] = b.xyxy;
                  const font =
                    Math.max(prediction.width, prediction.height) / 35;
                  return (
                    <g key={i}>
                      <rect
                        x={x}
                        y={y}
                        width={r - x}
                        height={t - y}
                        fill="none"
                        stroke="#ff994f"
                        strokeWidth="2"
                        vectorEffect="non-scaling-stroke"
                      />
                      <text
                        x={x}
                        y={Math.max(font, y)}
                        fontSize={font}
                        fill="white"
                        stroke="#18221b"
                        strokeWidth={font / 8}
                        paintOrder="stroke"
                      >
                        {prediction.classes[b.label]} {percent(b.score)}
                      </text>
                    </g>
                  );
                })}
              </svg>
              {prediction.pred.length > 0 && (
                <details className="optional">
                  <summary>
                    Box coordinates · {prediction.width} × {prediction.height}{" "}
                    pixels
                  </summary>
                  <div className="table-scroll">
                    <table>
                      <thead>
                        <tr>
                          {[
                            "Class",
                            "Confidence",
                            "Left",
                            "Top",
                            "Right",
                            "Bottom",
                          ].map((h) => (
                            <th key={h}>{h}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {prediction.pred.map((box, i) => (
                          <tr key={i}>
                            <td>{prediction.classes[box.label]}</td>
                            <td>{percent(box.score)}</td>
                            {box.xyxy.map((v, j) => (
                              <td key={j}>{v.toFixed(1)}</td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </details>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}

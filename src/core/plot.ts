// Plotly, loaded on first use (it is large); and the 3D layout every demo view shares.
import type PlotlyType from "plotly.js-dist-min";

type P = typeof PlotlyType;
let plotly: Promise<P> | null = null;
let ready: P | null = null;

export function loadPlotly(): Promise<P> {
  if (!plotly) plotly = import("plotly.js-dist-min").then((m) => (ready = ((m as unknown as { default: P }).default ?? (m as unknown as P))));
  return plotly;
}

/** Plotly once loaded (call loadPlotly first). */
export function P(): P {
  if (!ready) throw new Error("Plotly is not loaded yet");
  return ready;
}

const AX = { visible: false, range: [-1.05, 1.05] };
export const LAYOUT = {
  paper_bgcolor: "rgba(0,0,0,0)", margin: { l: 0, r: 0, t: 0, b: 0 }, showlegend: false, autosize: true,
  uirevision: "keep", // keep the user's camera between runs
  scene: { xaxis: AX, yaxis: AX, zaxis: AX, aspectmode: "cube", bgcolor: "rgba(0,0,0,0)", camera: { eye: { x: 1.45, y: 1.15, z: 0.85 } } },
};
export const CONFIG = { responsive: true, displaylogo: false, modeBarButtonsToRemove: ["toImage", "orbitRotation", "tableRotation"] };

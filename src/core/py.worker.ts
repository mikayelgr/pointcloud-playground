/// <reference lib="webworker" />
// A Web Worker running Python (Pyodide). Two roles:
//  - "compute": py/worker.py with numpy, safetensors and trimesh. Runs the models, reads the user's files, trains.
//  - "thumbs":  py/thumbs.py with numpy and trimesh. Draws gallery previews; several run side by side.
// The Python sources are bundled as text and written into Pyodide's file system at start-up.
// Messages in:  {id, role} to start; {id, fn, args} to call a Python function (async ones are awaited).
// Messages out: {id, ok: true, value} | {id, ok: false, error}.
import type { PyodideInterface } from "pyodide";
import galleryPy from "../../py/gallery.py?raw";
import netsPy from "../../py/nets.py?raw";
import pointmaePy from "../../py/pointmae.py?raw";
import segtrainPy from "../../py/segtrain.py?raw";
import shapesPy from "../../py/shapes.py?raw";
import thumbsPy from "../../py/thumbs.py?raw";
import workerPy from "../../py/worker.py?raw";

export const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.3/full/";
// trimesh is not part of the Pyodide distribution: a pinned wheel from PyPI (a fixed URL the browser can cache)
const TRIMESH = "https://files.pythonhosted.org/packages/ba/d3/d63f4c5f659f873ae726cfb98638f85264ab1c6f54c45e984dc5172e1129/trimesh-5.2.5-py3-none-any.whl";
const APP_DIR = "/home/pyodide/app";

type Role = "compute" | "thumbs";
const SOURCES: Record<Role, Record<string, string>> = {
  compute: { "worker.py": workerPy, "nets.py": netsPy, "pointmae.py": pointmaePy, "segtrain.py": segtrainPy, "shapes.py": shapesPy, "gallery.py": galleryPy },
  thumbs: { "thumbs.py": thumbsPy, "shapes.py": shapesPy, "gallery.py": galleryPy },
};
const PACKAGES: Record<Role, string[]> = { compute: ["numpy", "safetensors", "micropip"], thumbs: ["numpy", "micropip"] };

interface PyModule { [fn: string]: ((...args: unknown[]) => unknown) | undefined }
let mod: Promise<PyModule> | null = null;

async function boot(role: Role): Promise<PyModule> {
  const { loadPyodide } = (await import(/* @vite-ignore */ PYODIDE_URL + "pyodide.mjs")) as {
    loadPyodide: (o: { indexURL: string }) => Promise<PyodideInterface>;
  };
  const py = await loadPyodide({ indexURL: PYODIDE_URL });
  await py.loadPackage(PACKAGES[role]);
  await py.pyimport("micropip").install(TRIMESH);
  py.FS.mkdirTree(APP_DIR);
  for (const [name, text] of Object.entries(SOURCES[role])) py.FS.writeFile(`${APP_DIR}/${name}`, text);
  py.runPython(`import sys\nsys.path.insert(0, "${APP_DIR}")`);
  return py.pyimport(role === "compute" ? "worker" : "thumbs") as unknown as PyModule;
}

function plain(v: unknown): unknown {
  // A Python object handed back (not converted by the Python side): convert it, then free the proxy.
  const p = v as { toJs?: (o: object) => unknown; destroy?: () => void } | null;
  if (p && typeof p.toJs === "function") {
    const out = p.toJs({ dict_converter: Object.fromEntries });
    p.destroy?.();
    return out;
  }
  return v;
}

self.onmessage = async (ev: MessageEvent) => {
  const { id, role, fn, args } = ev.data as { id: number; role?: Role; fn?: string; args?: unknown[] };
  try {
    if (role) {
      mod = boot(role);
      await mod;
      self.postMessage({ id, ok: true, value: "ready" });
      return;
    }
    if (!mod) throw new Error("The Python worker was not started");
    const m = await mod;
    const f = m[fn as string];
    if (typeof f !== "function") throw new Error("No Python function " + fn);
    const value = plain(await f(...(args || [])));
    self.postMessage({ id, ok: true, value });
  } catch (e) {
    self.postMessage({ id, ok: false, error: e instanceof Error ? e.message : String(e) });
  }
};

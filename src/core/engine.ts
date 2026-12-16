// The page's side of the Python workers: one compute worker (started with the page); only when the gallery needs
// thumbnails (or files are imported), a small pool of thumbnail workers that draw previews and check files in parallel;
// and only when the user presses Segment all, a few more compute workers ("helpers") that segment side by side with it.
// Pyodide's numpy is single-threaded, so each worker is one more CPU core at work.
import { getPrefs, type Count } from "./settings";
import { setState } from "./store";

type Pending = { ok: (v: unknown) => void; err: (e: Error) => void };

class PyWorker {
  private w: Worker;
  private seq = 0;
  private pending = new Map<number, Pending>();
  private dead = false;
  readonly ready: Promise<void>;

  constructor(role: "compute" | "thumbs", name: string = role) {
    this.w = new Worker(new URL("./py.worker.ts", import.meta.url), { type: "module", name });
    this.w.onmessage = (ev: MessageEvent) => {
      const { id, ok, value, error } = ev.data as { id: number; ok: boolean; value?: unknown; error?: string };
      const p = this.pending.get(id);
      if (!p) return;
      this.pending.delete(id);
      if (ok) p.ok(value);
      else p.err(new Error(error));
    };
    this.w.onerror = (ev) => {
      for (const p of this.pending.values()) p.err(new Error(ev.message || "The Python worker crashed"));
      this.pending.clear();
    };
    this.ready = this.send({ role }).then(() => undefined);
  }

  private send(msg: object): Promise<unknown> {
    if (this.dead) return Promise.reject(new Error("The worker was stopped"));
    const id = ++this.seq;
    return new Promise((ok, err) => {
      this.pending.set(id, { ok, err });
      this.w.postMessage({ id, ...msg });
    });
  }

  async call(fn: string, ...args: unknown[]): Promise<unknown> {
    await this.ready;
    return this.send({ fn, args });
  }

  /** End the worker and free its memory (Settings). Calls still waiting, and any made later, fail. */
  stop() {
    this.dead = true;
    this.w.terminate();
    for (const p of this.pending.values()) p.err(new Error("The worker was stopped"));
    this.pending.clear();
  }
}

let computeWorker: PyWorker | null = null;

export function startEngine() {
  if (computeWorker) return;
  computeWorker = new PyWorker("compute");
  computeWorker.ready.then(
    () => setState({ engine: "ready" }),
    (e: Error) => {
      setState({ engine: "failed", engineError: e.message });
      setState({ status: "Error: The Python engine could not start (" + e.message + "). Please reload the page." });
    },
  );
}

export type Meta = Record<string, any>; // eslint-disable-line @typescript-eslint/no-explicit-any

/** Run one operation in a compute worker (worker.py). Returns [meta, Plotly traces or null]; throws on error. */
export async function runOn(w: PyWorker, op: string, args: object): Promise<[Meta, any[] | null]> { // eslint-disable-line @typescript-eslint/no-explicit-any
  const res = (await w.call("run_op", op, JSON.stringify(args))) as { meta: string; fig: any[] | null }; // eslint-disable-line @typescript-eslint/no-explicit-any
  const meta = JSON.parse(res.meta) as Meta;
  if ("error" in meta) throw new Error(meta.error);
  return [meta, res.fig ?? null];
}

/** Run one operation in the main compute worker. */
export async function compute(op: string, args: object): Promise<[Meta, any[] | null]> { // eslint-disable-line @typescript-eslint/no-explicit-any
  if (!computeWorker) startEngine();
  return runOn(computeWorker!, op, args);
}

const cores = () => navigator.hardwareConcurrency || 4;
const lowMemory = () => ((navigator as { deviceMemory?: number }).deviceMemory ?? 8) <= 4;

// The page must stay smooth while workers run: every worker is a whole Python (tens of MB of WebAssembly to compile,
// then its own memory), and the page itself needs cores for drawing. So the budget is small, and workers start one
// after another, never all at once.
//  - thumbnail workers: 1 (2 with 8+ cores)
//  - segment helpers (extra compute workers for Segment all; each holds a model, ~100 MB): 0 below 6 cores or on
//    low-memory devices, 1 with 6-7 cores, 2 with 8+. Thumbnails pause while Segment all runs, so the two never compete.
// Settings can override either budget (0-3); "auto" keeps the rule above.
const thumbBudget = () => (cores() >= 8 && !lowMemory() ? 2 : 1);
const helperBudget = () => (lowMemory() ? 0 : cores() >= 8 ? 2 : cores() >= 6 ? 1 : 0);
export const autoBudget = { thumbs: thumbBudget, helpers: helperBudget };
const budget = (c: Count, auto: () => number) => (c === "auto" ? auto() : c);
let gen = 0; // bumped when the extra workers are stopped: a pool still starting its workers stops there

/** Start workers one after another: each starts once the one before is ready (or has failed). */
function staggered(n: number, make: (i: number) => PyWorker, made: PyWorker[]): Promise<PyWorker>[] {
  const out: Promise<PyWorker>[] = [];
  const g = gen;
  let prev: Promise<unknown> = Promise.resolve();
  for (let i = 0; i < n; i++) {
    const p = prev.catch(() => undefined).then(() => {
      if (g !== gen) throw new Error("The worker was stopped");
      const w = make(i);
      made.push(w);
      return w.ready.then(() => w);
    });
    out.push(p);
    prev = p;
  }
  return out;
}

let segPool: Promise<PyWorker>[] | null = null;
const segMade: PyWorker[] = [];

/** The helper workers, started (one by one) on first use: each promise resolves when that helper is ready. */
export function segHelpers(): Promise<PyWorker>[] {
  if (!segPool) segPool = staggered(budget(getPrefs().helpers, helperBudget), (i) => new PyWorker("compute", `segment-${i + 1}`), segMade);
  return segPool;
}

/** Helpers that were started (none until the first Segment all). */
export const startedSegHelpers = () => segMade;

/** Work through a queue on several lanes at once: each lane takes the next task as soon as it is free. A lane is a
 * promise of a runner (a worker still starting joins when it is ready) or of null (it could not start: skipped).
 * `next` hands out each task once and returns null when there is nothing (more) to do. */
export async function workQueue<T>(next: () => T | null, lanes: Promise<((t: T) => Promise<void>) | null>[]): Promise<void> {
  await Promise.all(lanes.map(async (lane) => {
    const run = await lane.catch((e) => {
      console.warn("worker lane:", e);
      return null;
    });
    if (!run) return;
    for (let t = next(); t !== null; t = next()) await run(t);
  }));
}

// ---- thumbnail workers: numpy + trimesh only (see the budget above)
let thumbPool: Promise<PyWorker[]> | null = null;
const thumbMade: PyWorker[] = [];

export function thumbWorkers(): Promise<PyWorker[]> {
  if (!thumbPool) {
    const starts = staggered(budget(getPrefs().thumbs, thumbBudget), () => new PyWorker("thumbs"), thumbMade);
    thumbPool = (async () => {
      const ok: PyWorker[] = [];
      for (const p of starts) {
        try {
          ok.push(await p);
        } catch (e) {
          console.warn("thumbnail worker:", e);
        }
      }
      return ok; // empty: thumbnails fall back to the compute worker
    })();
  }
  return thumbPool;
}

export async function thumbIn(w: PyWorker, src: object, size: number): Promise<string> {
  const r = JSON.parse((await w.call("thumb", JSON.stringify({ src, size }))) as string) as { img?: string; error?: string };
  if (r.error) throw new Error(r.error);
  return r.img as string;
}

/** Parse a file in a thumbnail worker, to check it can be read: its summary line (as read_file in the compute worker). */
export async function infoIn(w: PyWorker, src: object): Promise<string> {
  const r = JSON.parse((await w.call("info", JSON.stringify({ src }))) as string) as { info?: string; error?: string };
  if (r.error) throw new Error(r.error);
  return r.info as string;
}

/** How many extra workers are running (or starting) now (Settings). */
export const extraWorkers = () => ({ thumbs: thumbMade.length, helpers: segMade.length });

/** Settings: stop the thumbnail and helper workers to free their memory. Only while none of them is in use (no
 * Segment all, import or thumbnails running). They start again when next needed, with the counts set then. */
export function stopExtraWorkers() {
  gen++;
  for (const w of [...thumbMade, ...segMade]) w.stop();
  thumbMade.length = 0;
  segMade.length = 0;
  thumbPool = null;
  segPool = null;
}

export type { PyWorker };

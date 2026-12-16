// Preferences (Settings page): one localStorage key, read at start-up, applied live where they can be. Each is used
// where it matters: worker counts in engine.ts, the up axis of new files in files.ts.
// A tiny store of its own, so the components that read a preference re-render only when it changes.
import { useSyncExternalStore } from "react";
import type { Up } from "./store";

export type Count = "auto" | 0 | 1 | 2 | 3;
export interface Prefs {
  thumbs: Count; // thumbnail workers ("auto": engine.ts decides from the device)
  helpers: Count; // extra compute workers for Segment all
  up: Up; // up axis given to newly imported files
}

export const PREFS_KEY = "pcp-settings-v1";
export const DEFAULT_PREFS: Prefs = { thumbs: "auto", helpers: "auto", up: "y" };

const COUNTS: Count[] = ["auto", 0, 1, 2, 3];
const pick = <T,>(v: unknown, ok: readonly T[], dflt: T): T => (ok.includes(v as T) ? (v as T) : dflt);

function read(): Prefs {
  let d: Partial<Prefs> = {};
  try {
    d = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}") ?? {};
  } catch {
    d = {};
  }
  return {
    thumbs: pick(d.thumbs, COUNTS, DEFAULT_PREFS.thumbs),
    helpers: pick(d.helpers, COUNTS, DEFAULT_PREFS.helpers),
    up: pick(d.up, ["y", "z"] as const, DEFAULT_PREFS.up),
  };
}

let prefs: Prefs = read();
const subs = new Set<() => void>();
const notify = () => {
  for (const f of subs) f();
};

export const getPrefs = () => prefs;

export function setPrefs(patch: Partial<Prefs>) {
  prefs = { ...prefs, ...patch };
  try {
    localStorage.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch { /* private mode: the preference holds for this visit */ }
  notify();
}

export function resetPrefs() {
  prefs = { ...DEFAULT_PREFS };
  try {
    localStorage.removeItem(PREFS_KEY);
  } catch { /* private mode */ }
  notify();
}

// another tab changed them: follow
if (typeof window !== "undefined") {
  window.addEventListener("storage", (e) => {
    if (e.key === PREFS_KEY || e.key === null) {
      prefs = read();
      notify();
    }
  });
}

function subscribe(f: () => void) {
  subs.add(f);
  return () => subs.delete(f);
}

/** Subscribe a component to one preference. */
export function usePrefs<T>(sel: (p: Prefs) => T): T {
  return useSyncExternalStore(subscribe, () => sel(prefs));
}

export const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
export const cap = (s: string) => s.slice(0, 1).toUpperCase() + s.slice(1);
export const nice = (s: string) => s.replace(/_/g, " ").split(" ").map(cap).join(" ");
export const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? "" : "s"}`;
export const slug = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

export function extOf(name: string) {
  const parts = name.toLowerCase().split(".");
  return parts.length > 1 ? parts[parts.length - 1] : "";
}

/** "RuntimeError: x" -> "x": worker errors arrive as "<Python exception type>: message". */
export function errText(e: unknown) {
  return String(e instanceof Error ? e.message : e).replace(/^(RuntimeError|ValueError|LookupError|Error): /, "");
}

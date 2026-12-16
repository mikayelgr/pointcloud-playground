// Decorative point clouds for the home page: procedural shapes (sampled on simple surfaces, labelled by part) and a
// small canvas renderer. No model, no download, no Plotly: page code only, so the home page is alive from the start.

export type Cloud = { name: string; parts: string[]; p: Float32Array; part: Uint8Array; n: number };
type Rng = () => number;
type V = [number, number, number];
type Prim = { area: number; part: number; sample: (r: Rng) => V };

export function rng(seed: number): Rng {
  let s = seed >>> 0;
  return () => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0) / 4294967296);
}

// ---- surfaces
function box(c: V, d: V, part: number): Prim {
  const [sx, sy, sz] = d;
  const faces = [sy * sz, sy * sz, sx * sz, sx * sz, sx * sy, sx * sy];
  const tot = faces.reduce((a, b) => a + b, 0);
  return {
    area: 2 * tot / 2, part,
    sample: (r) => {
      let u = r() * tot, f = 0;
      while (f < 5 && u > faces[f]) u -= faces[f++];
      const a = r() - 0.5, b = r() - 0.5, side = f % 2 ? 0.5 : -0.5;
      const p: V = f < 2 ? [side * sx, a * sy, b * sz] : f < 4 ? [a * sx, side * sy, b * sz] : [a * sx, b * sy, side * sz];
      return [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
    },
  };
}

/** A cylinder (or a cone frustum when r2 differs) along an axis, with optional caps. */
function tube(c: V, r1: number, r2: number, h: number, axis: 0 | 1 | 2, part: number, caps = true): Prim {
  const slant = Math.hypot(h, r1 - r2);
  const side = Math.PI * (r1 + r2) * slant, cap = caps ? Math.PI * (r1 * r1 + r2 * r2) : 0;
  return {
    area: side + cap, part,
    sample: (r) => {
      const a = r() * Math.PI * 2;
      let t: number, rad: number;
      if (r() * (side + cap) < side) {
        t = r();
        rad = r1 + (r2 - r1) * t;
      } else {
        const top = r() < (r2 * r2) / (r1 * r1 + r2 * r2);
        t = top ? 1 : 0;
        rad = (top ? r2 : r1) * Math.sqrt(r());
      }
      const along = (t - 0.5) * h, u = Math.cos(a) * rad, v = Math.sin(a) * rad;
      const p: V = axis === 0 ? [along, u, v] : axis === 1 ? [u, along, v] : [u, v, along];
      return [c[0] + p[0], c[1] + p[1], c[2] + p[2]];
    },
  };
}

/** Part of a torus in the x-y plane (a mug handle). */
function arc(c: V, R: number, rr: number, a0: number, a1: number, part: number): Prim {
  return {
    area: (a1 - a0) * R * 2 * Math.PI * rr, part,
    sample: (r) => {
      const a = a0 + r() * (a1 - a0), b = r() * Math.PI * 2;
      const k = R + rr * Math.cos(b);
      return [c[0] + Math.cos(a) * k, c[1] + Math.sin(a) * k, c[2] + rr * Math.sin(b)];
    },
  };
}

function build(name: string, parts: string[], prims: Prim[], n: number, seed: number): Cloud {
  const r = rng(seed);
  const tot = prims.reduce((a, p) => a + p.area, 0);
  const pts: V[] = [];
  const lab: number[] = [];
  for (const pr of prims) {
    const k = Math.max(8, Math.round((pr.area / tot) * n));
    for (let i = 0; i < k && pts.length < n; i++) {
      pts.push(pr.sample(r));
      lab.push(pr.part);
    }
  }
  while (pts.length < n) { // rounding: top up from the largest surface
    const pr = prims.reduce((a, b) => (b.area > a.area ? b : a));
    pts.push(pr.sample(r));
    lab.push(pr.part);
  }
  // centre on the bounding box and scale into the unit sphere
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (const q of pts) for (let j = 0; j < 3; j++) {
    lo[j] = Math.min(lo[j], q[j]);
    hi[j] = Math.max(hi[j], q[j]);
  }
  const mid = lo.map((v, j) => (v + hi[j]) / 2);
  let rad = 0;
  for (const q of pts) rad = Math.max(rad, Math.hypot(q[0] - mid[0], q[1] - mid[1], q[2] - mid[2]));
  // sort by height, so that two shapes morph into each other bottom to top instead of crossing over
  const order = pts.map((_, i) => i).sort((a, b) => pts[a][1] - pts[b][1]);
  const p = new Float32Array(n * 3), part = new Uint8Array(n);
  order.forEach((src, i) => {
    for (let j = 0; j < 3; j++) p[i * 3 + j] = (pts[src][j] - mid[j]) / rad;
    part[i] = lab[src];
  });
  return { name, parts, p, part, n };
}

export const SHAPE_ART = {
  chair: (n: number) => build("chair", ["back", "seat", "legs", "arms"], [
    box([0, 0, 0], [1, 0.12, 0.95], 1), box([0, 0.62, -0.43], [1, 1.12, 0.1], 0),
    ...[[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([a, b]) => box([a * 0.43, -0.5, b * 0.4], [0.09, 0.9, 0.09], 2)),
    box([-0.5, 0.3, 0], [0.08, 0.06, 0.8], 3), box([0.5, 0.3, 0], [0.08, 0.06, 0.8], 3),
    box([-0.5, 0.15, 0.34], [0.06, 0.3, 0.06], 3), box([0.5, 0.15, 0.34], [0.06, 0.3, 0.06], 3),
  ], n, 7),
  airplane: (n: number) => build("airplane", ["body", "wings", "tail", "engines"], [
    tube([0, 0, 0], 0.15, 0.15, 1.9, 0, 0, false), tube([1.08, 0, 0], 0.15, 0.02, 0.26, 0, 0, false), tube([-1.08, 0.03, 0], 0.15, 0.05, 0.26, 0, 0, false),
    box([0.08, -0.02, 0], [0.42, 0.035, 2.2], 1),
    box([-1.0, 0.28, 0], [0.26, 0.42, 0.035], 2), box([-1.02, 0.05, 0], [0.22, 0.03, 0.75], 2),
    tube([0.2, -0.13, 0.52], 0.075, 0.075, 0.36, 0, 3), tube([0.2, -0.13, -0.52], 0.075, 0.075, 0.36, 0, 3),
  ], n, 11),
  lamp: (n: number) => build("lamp", ["base", "pole", "shade"], [
    tube([0, -0.95, 0], 0.42, 0.42, 0.08, 1, 0), tube([0, -0.88, 0], 0.18, 0.08, 0.1, 1, 0, false),
    tube([0, -0.15, 0], 0.035, 0.035, 1.45, 1, 1, false),
    tube([0, 0.72, 0], 0.55, 0.28, 0.55, 1, 2, false),
  ], n, 5),
  table: (n: number) => build("table", ["top", "legs"], [
    box([0, 0.42, 0], [1.9, 0.08, 1.05], 0),
    ...[[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([a, b]) => box([a * 0.83, -0.12, b * 0.42], [0.08, 1.0, 0.08], 1)),
  ], n, 3),
  mug: (n: number) => build("mug", ["body", "handle"], [
    tube([0, 0, 0], 0.5, 0.5, 1.1, 1, 0, false), tube([0, -0.55, 0], 0.5, 0.5, 0.001, 1, 0),
    arc([0.5, 0, 0], 0.3, 0.075, -Math.PI / 2, Math.PI / 2, 1),
  ], n, 9),
};

// ---- colours: one fill per depth level, far points darker and smaller
export type Swatch = { fill: string[]; r: number };
export const LEVELS = 8;

export function swatch(hex: string, alpha = 1, r = 1): Swatch {
  const v = parseInt(hex.slice(1), 16);
  const [R, G, B] = [(v >> 16) & 255, (v >> 8) & 255, v & 255];
  const fill = Array.from({ length: LEVELS }, (_, l) => `rgba(${R},${G},${B},${(alpha * (0.28 + (0.72 * l) / (LEVELS - 1))).toFixed(3)})`);
  return { fill, r };
}

export type Frame = { p: Float32Array; c: Uint8Array; pal: Swatch[]; angle: number }; // c = 255: not drawn

/** Draws a frame; reuses its buffers between frames. */
export class Painter {
  private sx = new Float32Array(0);
  private sy = new Float32Array(0);
  private sr = new Float32Array(0);
  private order = new Uint32Array(0);
  private key = new Uint16Array(0);

  draw(ctx: CanvasRenderingContext2D, w: number, h: number, f: Frame, o: { zoom: number; size: number; tilt: number; dy?: number }) {
    const n = f.c.length, nc = f.pal.length, nk = nc * LEVELS;
    if (this.sx.length < n) {
      this.sx = new Float32Array(n);
      this.sy = new Float32Array(n);
      this.sr = new Float32Array(n);
      this.order = new Uint32Array(n);
      this.key = new Uint16Array(n);
    }
    ctx.clearRect(0, 0, w, h);
    const ca = Math.cos(f.angle), sa = Math.sin(f.angle), ct = Math.cos(o.tilt), st = Math.sin(o.tilt);
    const s = Math.min(w, h) * 0.5 * o.zoom, cx = w / 2, cy = h / 2 + (o.dy ?? 0) * h;
    const counts = new Uint32Array(nk + 1);
    const { sx, sy, sr, key, order, } = this;
    const p = f.p;
    for (let i = 0; i < n; i++) {
      const col = f.c[i];
      if (col === 255) {
        key[i] = 65535;
        continue;
      }
      const x = p[i * 3], y = p[i * 3 + 1], z = p[i * 3 + 2];
      const x1 = x * ca + z * sa, z1 = -x * sa + z * ca;
      const y2 = y * ct - z1 * st, z2 = y * st + z1 * ct; // z2 > 0: towards the viewer
      const persp = 3.4 / (3.4 - z2);
      const lvl = Math.max(0, Math.min(LEVELS - 1, Math.floor(((z2 + 1) / 2) * LEVELS)));
      sx[i] = cx + x1 * s * persp;
      sy[i] = cy - y2 * s * persp;
      sr[i] = o.size * persp * (0.75 + (0.25 * lvl) / (LEVELS - 1)) * f.pal[col].r;
      const k = lvl * nc + col; // far levels first: painter's order
      key[i] = k;
      counts[k + 1]++;
    }
    for (let k = 0; k < nk; k++) counts[k + 1] += counts[k];
    const at = counts.slice(0, nk);
    for (let i = 0; i < n; i++) if (key[i] !== 65535) order[at[key[i]]++] = i;
    let j = 0;
    for (let k = 0; k < nk; k++) {
      const end = counts[k + 1];
      if (j === end) continue;
      ctx.fillStyle = f.pal[k % nc].fill[Math.floor(k / nc)];
      ctx.beginPath();
      for (; j < end; j++) {
        const i = order[j];
        ctx.moveTo(sx[i] + sr[i], sy[i]);
        ctx.arc(sx[i], sy[i], sr[i], 0, Math.PI * 2);
      }
      ctx.fill();
    }
  }
}

// ---- scenes: what each canvas shows over time
// Home-page art uses one accent plus greys: blue, light grey, slate, pale blue, deep blue, mid grey.
export const PART_HEX = ["#4e9cf5", "#d3d9e2", "#5f7391", "#9cc8f7", "#2f6aad", "#8e99aa"];
const ease = (u: number) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};

export type Scene = { frame: (t: number) => Frame; still: number; label?: (t: number) => Cloud };

function unitDirs(n: number, seed: number) {
  const r = rng(seed), d = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const z = r() * 2 - 1, a = r() * Math.PI * 2, q = Math.sqrt(1 - z * z);
    d.set([q * Math.cos(a), z, q * Math.sin(a)], i * 3);
  }
  return d;
}

/** The hero: one shape after another, each coloured by its parts, flowing into the next. */
export function heroScene(n = 2600): Scene {
  const shapes = [SHAPE_ART.chair(n), SHAPE_ART.airplane(n), SHAPE_ART.lamp(n), SHAPE_ART.table(n), SHAPE_ART.mug(n)];
  const pal = PART_HEX.map((h) => swatch(h));
  const dirs = unitDirs(n, 42);
  const p = new Float32Array(n * 3), c = new Uint8Array(n);
  const hold = 3.4, morph = 1.6, cyc = hold + morph;
  const at = (t: number) => {
    const i = Math.floor(t / cyc) % shapes.length, local = t % cyc;
    return { a: shapes[i], b: shapes[(i + 1) % shapes.length], u: local < hold ? 0 : ease((local - hold) / morph) };
  };
  return {
    still: 0.5,
    label: (t) => {
      const { a, b, u } = at(t);
      return u < 0.5 ? a : b;
    },
    frame: (t) => {
      const { a, b, u } = at(t);
      const burst = Math.sin(Math.PI * u) * 0.22;
      for (let i = 0; i < n * 3; i++) p[i] = a.p[i] + (b.p[i] - a.p[i]) * u + dirs[i] * burst;
      c.set(u < 0.5 ? a.part : b.part);
      return { p, c, pal, angle: 0.6 + t * 0.32 };
    },
  };
}

/** Recognize: the few "critical" points that decide a max-pool network's answer glow; the rest stay dim. */
export function classifyScene(n = 1700): Scene {
  const s = SHAPE_ART.airplane(n);
  const dirs = unitDirs(180, 3);
  const c = new Uint8Array(n);
  for (let d = 0; d < 180; d++) { // the extreme point along each direction wins that "channel"
    let best = 0, bv = -Infinity;
    for (let i = 0; i < n; i++) {
      const v = s.p[i * 3] * dirs[d * 3] + s.p[i * 3 + 1] * dirs[d * 3 + 1] + s.p[i * 3 + 2] * dirs[d * 3 + 2];
      if (v > bv) [bv, best] = [v, i];
    }
    c[best] = 1;
  }
  const dim = swatch("#5f6b7d", 0.7), glow = [swatch("#8cc2ff", 1, 2.1), swatch("#8cc2ff", 0.45, 2.1)];
  return { still: 2, frame: (t) => ({ p: s.p, c, pal: [dim, glow[Math.floor(t * 2.2) % 7 === 0 ? 1 : 0]], angle: 0.9 + t * 0.3 }) };
}

/** Complete: most patches are hidden; the masked autoencoder's guess condenses out of noise, holds, and dissolves. */
export function maeScene(n = 1700): Scene {
  const s = SHAPE_ART.chair(n);
  const r = rng(17), k = 22;
  const centres: number[] = [Math.floor(r() * n)];
  const dist = new Float32Array(n).fill(Infinity);
  const group = new Uint8Array(n);
  while (centres.length < k) { // farthest point sampling, then each point joins its nearest centre: the patches
    const last = centres[centres.length - 1];
    let far = 0;
    for (let i = 0; i < n; i++) {
      const d = Math.hypot(s.p[i * 3] - s.p[last * 3], s.p[i * 3 + 1] - s.p[last * 3 + 1], s.p[i * 3 + 2] - s.p[last * 3 + 2]);
      if (d < dist[i]) [dist[i], group[i]] = [d, centres.length - 1];
      if (dist[i] > dist[far]) far = i;
    }
    centres.push(far);
  }
  const masked = new Set(Array.from({ length: k }, (_, i) => i).sort(() => r() - 0.5).slice(0, Math.round(k * 0.6)));
  const c = new Uint8Array(n), p = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) c[i] = masked.has(group[i]) ? 1 : 0;
  const dirs = unitDirs(n, 23);
  const seen = swatch("#8e99aa", 0.85);
  return {
    still: 2.6,
    frame: (t) => {
      const ph = t % 5.2;
      const a = smooth(0.6, 2.4, ph) * (1 - smooth(4.2, 5.1, ph)); // 0: hidden, 1: rebuilt
      for (let i = 0; i < n * 3; i++) p[i] = s.p[i] + (c[(i / 3) | 0] ? dirs[i] * (1 - a) * 0.35 : 0);
      return { p, c, pal: [seen, swatch("#4e9cf5", 0.1 + 0.9 * a, 1.05)], angle: 0.5 + t * 0.28 };
    },
  };
}

/** Segment: every point coloured by its part. */
export function segScene(n = 1700): Scene {
  const s = SHAPE_ART.lamp(n);
  const pal = ["#4e9cf5", "#d3d9e2", "#5f7391"].map((h) => swatch(h));
  return { still: 1.2, frame: (t) => ({ p: s.p, c: s.part, pal, angle: 0.4 + t * 0.34 }) };
}

/** Train: a brush sweeps across the object and paints its parts; then it starts over. */
export function trainScene(n = 1600): Scene {
  const s = SHAPE_ART.mug(n);
  const order = new Float32Array(n);
  let lo = Infinity, hi = -Infinity;
  for (let i = 0; i < n; i++) {
    order[i] = s.p[i * 3] * 0.8 + s.p[i * 3 + 1] * 0.6;
    lo = Math.min(lo, order[i]);
    hi = Math.max(hi, order[i]);
  }
  const c = new Uint8Array(n);
  const pal = [swatch("#4a5566", 0.8), swatch("#4e9cf5"), swatch("#d3d9e2"), swatch("#ffffff", 1, 1.5)];
  return {
    still: 2.2,
    frame: (t) => {
      const ph = t % 5;
      const edge = lo + (hi - lo) * (smooth(0.3, 3.4, ph) * 1.08 - 0.04) - (smooth(4.3, 5, ph) * (hi - lo) * 1.1);
      for (let i = 0; i < n; i++) {
        const v = order[i];
        c[i] = v < edge - 0.05 ? 1 + s.part[i] : v < edge ? 3 : 0;
      }
      return { p: s.p, c, pal, angle: -0.5 + Math.sin(t * 0.35) * 0.9 };
    },
  };
}

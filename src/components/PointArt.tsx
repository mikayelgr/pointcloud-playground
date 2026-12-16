import { useEffect, useRef } from "react";
import { Painter, type Cloud, type Scene } from "../core/art";

const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** A slowly turning point cloud on a canvas. It animates only while `active` and on screen, and draws a single still
 * frame for people who prefer reduced motion. */
export function PointArt({ scene, active, zoom = 0.82, size = 1.25, tilt = 0.32, fps = 60, onLabel, className }: {
  scene: () => Scene; active: boolean; zoom?: number; size?: number; tilt?: number; fps?: number;
  onLabel?: (c: Cloud) => void; className?: string;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const sceneRef = useRef<Scene | null>(null);
  const onLabelRef = useRef(onLabel);
  onLabelRef.current = onLabel;
  useEffect(() => {
    const cv = ref.current!;
    const ctx = cv.getContext("2d");
    if (!ctx) return;
    const sc = (sceneRef.current ??= scene());
    const painter = new Painter();
    let w = 0, h = 0, raf = 0, last = 0, visible = true, label: Cloud | null = null;
    const t0 = performance.now() - sc.still * 1000;
    const paint = (t: number) => {
      if (!w || !h) return;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      painter.draw(ctx, w, h, sc.frame(t), { zoom, size: size * Math.max(0.8, Math.min(1.5, Math.min(w, h) / 260)), tilt });
      const l = sc.label?.(t);
      if (l && l !== label) onLabelRef.current?.((label = l));
    };
    const loop = (now: number) => {
      raf = requestAnimationFrame(loop);
      if (now - last < 1000 / fps - 2) return;
      last = now;
      paint((now - t0) / 1000);
    };
    const run = () => {
      cancelAnimationFrame(raf);
      if (active && visible && !still()) raf = requestAnimationFrame(loop);
      else paint(still() ? sc.still : (performance.now() - t0) / 1000);
    };
    const ro = new ResizeObserver(([e]) => {
      w = e.contentRect.width;
      h = e.contentRect.height;
      const dpr = Math.min(2, window.devicePixelRatio || 1);
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
      paint(still() ? sc.still : (performance.now() - t0) / 1000);
    });
    ro.observe(cv);
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      run();
    });
    io.observe(cv);
    run();
    return () => {
      cancelAnimationFrame(raf);
      ro.disconnect();
      io.disconnect();
    };
  }, [active, zoom, size, tilt, fps, scene]);
  return <canvas ref={ref} className={className} aria-hidden="true" />;
}

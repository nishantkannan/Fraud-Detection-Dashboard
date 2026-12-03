import { useEffect, useRef, useState } from "react";
import { report } from "../report";
import { useWidth } from "./useWidth";

/** Every test-period payment as one square, in time order. Frauds and alerts are drawn
 *  larger on top so the handful that matter stand out from the ~57,000 that don't. */
export function Haystack({ threshold, maxHeight }: { threshold: number; maxHeight?: number }) {
  const [wrap, width] = useWidth<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const t = report.test;
  // Canvas colours come from CSS tokens, so repaint when the theme changes, whether from
  // the system setting or from the page that embeds the dashboard.
  const [scheme, setScheme] = useState(0);
  useEffect(() => {
    const mq = matchMedia("(prefers-color-scheme: dark)");
    const on = () => setScheme((n) => n + 1);
    mq.addEventListener("change", on);
    const mo = new MutationObserver(on);
    mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
    return () => {
      mq.removeEventListener("change", on);
      mo.disconnect();
    };
  }, []);

  useEffect(() => {
    const el = canvas.current;
    if (!el || !width) return;
    const n = t.rows;
    // Largest square size whose grid stays within a sensible height for this width.
    const maxH = maxHeight ?? Math.max(width / 2.2, 340);
    let s = 6;
    while (s > 1.5 && Math.ceil(n / Math.floor(width / s)) * s > maxH) s -= 0.25;
    const cols = Math.floor(width / s);
    const rows = Math.ceil(n / cols);
    const height = rows * s;
    const dpr = window.devicePixelRatio || 1;
    el.width = Math.round(width * dpr);
    el.height = Math.round(height * dpr);
    el.style.height = `${height}px`;
    const ctx = el.getContext("2d")!;
    ctx.scale(dpr, dpr);

    const css = getComputedStyle(el);
    const color = (v: string) => css.getPropertyValue(v).trim();
    const gap = s >= 3 ? 1 : s >= 2 ? 0.5 : 0;

    ctx.fillStyle = color("--cell");
    for (let i = 0; i < n; i++) {
      ctx.fillRect((i % cols) * s, Math.floor(i / cols) * s, s - gap, s - gap);
    }

    const big = Math.max(s * 3.2, 8);
    const mark = (i: number, fill: string) => {
      const x = (i % cols) * s + (s - gap) / 2 - big / 2;
      const y = Math.floor(i / cols) * s + (s - gap) / 2 - big / 2;
      ctx.fillStyle = color("--paper");
      ctx.fillRect(x - 1, y - 1, big + 2, big + 2);
      ctx.fillStyle = fill;
      ctx.fillRect(x, y, big, big);
    };
    // False alarms first, then frauds, so a fraud is never hidden under an alarm.
    for (const [i, score, fraud] of t.points) if (!fraud && score >= threshold) mark(i, color("--alarm"));
    for (const [i, score, fraud] of t.points) if (fraud) mark(i, score >= threshold ? color("--caught") : color("--missed"));
  }, [width, threshold, t, scheme, maxHeight]);

  return (
    <div ref={wrap}>
      <canvas ref={canvas} aria-hidden="true" />
    </div>
  );
}

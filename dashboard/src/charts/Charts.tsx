import { useMemo, type ReactNode } from "react";
import { confusionAt, num, pct, report, usd } from "../report";
import { useWidth } from "./useWidth";

const logit = (p: number) => Math.log(p / (1 - p));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const linear = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

/** Measures its own width and hands it to the chart, so charts draw in real pixels. */
function Frame({ height, label, children }: { height: number; label: string; children: (w: number) => ReactNode }) {
  const [ref, width] = useWidth<HTMLDivElement>();
  return (
    <div ref={ref}>
      {width > 0 && (
        <svg className="chart" width={width} height={height} role="img" aria-label={label}>
          {children(width)}
        </svg>
      )}
    </div>
  );
}

function Swatch({ color }: { color: string }) {
  return <span className="swatch" style={{ background: `var(${color})` }} />;
}

export function Legend({ items }: { items: [string, string][] }) {
  return (
    <div className="legend">
      {items.map(([color, label]) => (
        <span key={label}>
          <Swatch color={color} />
          {label}
        </span>
      ))}
    </div>
  );
}

/* --------------------------------------------------------------------------- threshold */
export const SLIDER = { min: logit(0.01), max: logit(0.999) };

export function NetSavingsChart({ threshold, reviewCost }: { threshold: number; reviewCost: number }) {
  const chosen = report.threshold.value;
  const series = useMemo(() => {
    const out: { t: number; net: number; recall: number }[] = [];
    for (let i = 0; i <= 120; i++) {
      const t = sigmoid(SLIDER.min + (i / 120) * (SLIDER.max - SLIDER.min));
      const c = confusionAt(t);
      out.push({ t, net: c.amount_caught - reviewCost * c.alerts, recall: c.recall });
    }
    return out;
  }, [reviewCost]);
  const lo = Math.min(0, ...series.map((s) => s.net));
  const hi = Math.max(...series.map((s) => s.net), 1);
  const current = series.reduce((a, b) => (Math.abs(logit(b.t) - logit(threshold)) < Math.abs(logit(a.t) - logit(threshold)) ? b : a));
  const best = series.reduce((a, b) => (b.net > a.net ? b : a));
  const H = 240, m = { l: 62, r: 14, t: 16, b: 40 };

  return (
    <Frame height={H} label={`Net savings across alert thresholds. The best threshold on the test period saves ${usd(best.net)}.`}>
      {(W) => {
        const x = linear(SLIDER.min, SLIDER.max, m.l, W - m.r);
        const y = linear(lo, hi, H - m.b, m.t);
        const ticks = niceTicks(lo, hi, 4);
        const path = series.map((s, i) => `${i ? "L" : "M"}${x(logit(s.t)).toFixed(1)},${y(s.net).toFixed(1)}`).join("");
        const xt = [0.01, 0.1, 0.5, 0.9, 0.99, 0.999];
        return (
          <>
            {ticks.map((v) => (
              <g key={v}>
                <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} stroke={v === 0 ? "var(--ref)" : "var(--grid)"} />
                <text x={m.l - 8} y={y(v) + 4} textAnchor="end">{usdShort(v)}</text>
              </g>
            ))}
            {xt.map((v) => (
              <text key={v} x={x(logit(v))} y={H - m.b + 18} textAnchor="middle">{v}</text>
            ))}
            <text x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle">Alert threshold (fraud score, log-odds scale)</text>
            <line x1={x(logit(chosen))} x2={x(logit(chosen))} y1={m.t} y2={H - m.b} stroke="var(--ink-faint)" strokeDasharray="3 4" />
            <path d={path} fill="none" stroke="var(--caught)" strokeWidth={2.5} strokeLinejoin="round" />
            <circle cx={x(logit(current.t))} cy={y(current.net)} r={6} fill="var(--panel)" stroke="var(--caught)" strokeWidth={2.5} />
          </>
        );
      }}
    </Frame>
  );
}

/* --------------------------------------------------------------------------- models */
export function ModelBars() {
  const rows = report.comparison;
  const sel = report.selected.key;
  const H = rows.length * 38 + 26;
  return (
    <Frame height={H} label="Validation PR-AUC by model family.">
      {(W) => {
        const labelW = Math.min(170, W * 0.42);
        const x = linear(0, 1, labelW, W - 48);
        return (
          <>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={x(v)} x2={x(v)} y1={0} y2={H - 22} stroke="var(--grid)" />
                <text x={x(v)} y={H - 4} textAnchor="middle">{v.toFixed(2)}</text>
              </g>
            ))}
            {rows.map((r, i) => {
              const yy = i * 38 + 6;
              const win = r.key === sel;
              return (
                <g key={r.key}>
                  <text x={labelW - 10} y={yy + 17} textAnchor="end" className={win ? "strong" : undefined}>
                    {r.key.startsWith("gbm") ? "Gradient boosting" : r.name.replace("Logistic regression", "Logistic")}
                  </text>
                  <rect x={x(0)} y={yy + 4} width={Math.max(2, x(r.pr_auc) - x(0))} height={20} rx={3}
                    fill={win ? "var(--caught)" : "var(--cell)"} />
                  <text x={x(r.pr_auc) + 6} y={yy + 18} className={win ? "strong" : undefined}>{r.pr_auc.toFixed(3)}</text>
                </g>
              );
            })}
          </>
        );
      }}
    </Frame>
  );
}

export function PrCurve() {
  const curves = report.test.curves;
  const sel = report.selected.key;
  const base = report.test.frauds / report.test.rows;
  const H = 280, m = { l: 44, r: 12, t: 10, b: 40 };
  return (
    <Frame height={H} label={`Precision-recall curve on the test period. PR-AUC ${report.test.metrics.pr_auc.toFixed(2)}.`}>
      {(W) => {
        const x = linear(0, 1, m.l, W - m.r);
        const y = linear(0, 1, H - m.b, m.t);
        const line = (pts: [number, number][]) => pts.map(([r, p], i) => `${i ? "L" : "M"}${x(r).toFixed(1)},${y(p).toFixed(1)}`).join("");
        return (
          <>
            {[0, 0.25, 0.5, 0.75, 1].map((v) => (
              <g key={v}>
                <line x1={m.l} x2={W - m.r} y1={y(v)} y2={y(v)} stroke="var(--grid)" />
                <text x={m.l - 8} y={y(v) + 4} textAnchor="end">{pct(v)}</text>
                <text x={x(v)} y={H - m.b + 18} textAnchor="middle">{pct(v)}</text>
              </g>
            ))}
            <text x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle">Share of frauds caught (recall)</text>
            <line x1={x(0)} x2={x(1)} y1={y(base)} y2={y(base)} stroke="var(--missed)" strokeDasharray="2 4" />
            <path d={line(curves.logistic.pr)} fill="none" stroke="var(--ref)" strokeWidth={2} strokeDasharray="6 4" />
            <path d={line(curves[sel].pr)} fill="none" stroke="var(--caught)" strokeWidth={2.5} />
          </>
        );
      }}
    </Frame>
  );
}

export function ScoreSeparation() {
  const bins = report.test.score_histogram.filter((b) => b.lo >= -12);
  const peak = Math.max(...bins.map((b) => Math.max(b.legit, b.fraud)));
  const H = 250, m = { l: 12, r: 12, t: 22, b: 40 };
  const mid = (H - m.b + m.t) / 2;
  return (
    <Frame height={H} label="Distribution of fraud scores: legitimate payments cluster at low scores, frauds at high scores.">
      {(W) => {
        const x = linear(bins[0].lo, bins[bins.length - 1].hi, m.l, W - m.r);
        const h = linear(0, peak, 0, mid - m.t);
        const thr = logit(report.threshold.value);
        return (
          <>
            <text x={m.l} y={12} className="strong">Legitimate</text>
            <text x={m.l} y={H - m.b + 2} dy="-0.3em" className="strong">Fraud</text>
            {bins.map((b) => (
              <g key={b.lo}>
                <rect x={x(b.lo) + 0.5} width={Math.max(0, x(b.hi) - x(b.lo) - 1)} y={mid - h(b.legit)} height={h(b.legit)} fill="var(--ref)" />
                <rect x={x(b.lo) + 0.5} width={Math.max(0, x(b.hi) - x(b.lo) - 1)} y={mid + 1} height={h(b.fraud)} fill="var(--missed)" />
              </g>
            ))}
            <line x1={m.l} x2={W - m.r} y1={mid + 0.5} y2={mid + 0.5} stroke="var(--ink-faint)" />
            <line x1={x(thr)} x2={x(thr)} y1={m.t - 6} y2={H - m.b} stroke="var(--caught)" strokeWidth={2} />
            <text x={x(thr) - 6} y={m.t + 6} textAnchor="end" className="strong halo">Alert line</text>
            {[[-10, "0.00005"], [-5, "0.007"], [0, "0.5"], [5, "0.993"], [10, "0.99995"]].map(([v, l]) => (
              <text key={v} x={x(v as number)} y={H - m.b + 18} textAnchor="middle">{l}</text>
            ))}
            <text x={(m.l + W - m.r) / 2} y={H - 4} textAnchor="middle">Fraud score (log-odds scale)</text>
          </>
        );
      }}
    </Frame>
  );
}

/* --------------------------------------------------------------------------- data */
export function Timeline() {
  const rows = report.eda.timeline;
  const split = report.split;
  const peakTx = Math.max(...rows.map((r) => r.transactions));
  const peakF = Math.max(...rows.map((r) => r.frauds));
  const H = 260, m = { l: 12, r: 12, t: 30, b: 40 };
  const mid = 150;
  return (
    <Frame height={H} label="Payments and frauds per hour across the two days, with the training, validation and test periods marked.">
      {(W) => {
        const x = linear(0, 48, m.l, W - m.r);
        const bw = (W - m.l - m.r) / 48;
        const tx = linear(0, peakTx, 0, mid - m.t - 6);
        const fr = linear(0, peakF, 0, H - m.b - mid - 8);
        return (
          <>
            {split.map((s, i) => (
              <g key={s.name}>
                <rect x={x(s.start_hour)} y={m.t - 26} width={x(s.end_hour) - x(s.start_hour) - 2} height={4} rx={2}
                  fill={i === 2 ? "var(--caught)" : "var(--ink-faint)"} />
                <text x={x(s.start_hour)} y={m.t - 10} className={i === 2 ? "strong" : undefined}>{s.name}</text>
              </g>
            ))}
            {rows.map((r) => (
              <g key={r.hour}>
                <rect x={x(r.hour) + 1} width={bw - 2} y={mid - tx(r.transactions)} height={tx(r.transactions)} fill="var(--cell)" />
                <rect x={x(r.hour) + 1} width={bw - 2} y={mid + 4} height={fr(r.frauds)} fill="var(--missed)" />
              </g>
            ))}
            <text x={m.l + 4} y={mid - 8} className="strong halo">Payments per hour</text>
            <text x={m.l + 4} y={H - m.b - 4} className="strong halo">Frauds per hour</text>
            {[0, 6, 12, 18, 24, 30, 36, 42, 48].map((h) => (
              <text key={h} x={x(h)} y={H - m.b + 18} textAnchor="middle">{String(h % 24).padStart(2, "0")}:00</text>
            ))}
            <text x={x(12)} y={H - 4} textAnchor="middle">Day 1</text>
            <text x={x(36)} y={H - 4} textAnchor="middle">Day 2</text>
          </>
        );
      }}
    </Frame>
  );
}

export function AmountBands() {
  const rows = report.eda.amount_bands;
  const peak = Math.max(...rows.flatMap((r) => [r.fraud_share, r.legit_share]));
  const H = rows.length * 40 + 20;
  return (
    <Frame height={H} label="Share of fraudulent and legitimate payments in each amount band.">
      {(W) => {
        const labelW = 82;
        const x = linear(0, peak, labelW, W - 44);
        return (
          <>
            {rows.map((r, i) => {
              const yy = i * 40 + 4;
              return (
                <g key={r.band}>
                  <text x={labelW - 10} y={yy + 18} textAnchor="end">{r.band}</text>
                  <rect x={labelW} y={yy + 3} height={13} width={x(r.legit_share) - labelW} rx={2} fill="var(--ref)" />
                  <rect x={labelW} y={yy + 18} height={13} width={x(r.fraud_share) - labelW} rx={2} fill="var(--missed)" />
                  <text x={x(r.legit_share) + 5} y={yy + 14}>{pct(r.legit_share)}</text>
                  <text x={x(r.fraud_share) + 5} y={yy + 29} className="strong">{pct(r.fraud_share)}</text>
                </g>
              );
            })}
          </>
        );
      }}
    </Frame>
  );
}

/* --------------------------------------------------------------------------- explanations */
export function ShapBars() {
  const rows = report.explain.global.slice(0, 10);
  const peak = rows[0].mean_abs_shap;
  const H = rows.length * 30 + 24;
  return (
    <Frame height={H} label="Mean absolute SHAP value of the ten most influential features.">
      {(W) => {
        const labelW = Math.min(150, W * 0.4);
        const x = linear(0, peak, labelW, W - 50);
        return (
          <>
            {rows.map((r, i) => (
              <g key={r.feature}>
                <text x={labelW - 10} y={i * 30 + 18} textAnchor="end">{featureName(r.feature)}</text>
                <rect x={labelW} y={i * 30 + 6} height={17} width={x(r.mean_abs_shap) - labelW} rx={3}
                  fill={i < 3 ? "var(--caught)" : "var(--cell)"} />
                <text x={x(r.mean_abs_shap) + 6} y={i * 30 + 19}>{r.mean_abs_shap.toFixed(2)}</text>
              </g>
            ))}
            <text x={labelW} y={H - 2}>Average push on the score (log-odds)</text>
          </>
        );
      }}
    </Frame>
  );
}

export function Waterfall() {
  const e = report.explain.example;
  const steps = [
    ...e.contributions.map((c) => ({ label: featureName(c.feature), v: c.shap })),
    { label: "All other features", v: e.other },
  ];
  let run = e.base_log_odds;
  const bars = steps.map((s) => {
    const from = run;
    run += s.v;
    return { ...s, from, to: run };
  });
  const lo = Math.min(e.base_log_odds, ...bars.map((b) => Math.min(b.from, b.to))) - 1;
  const hi = Math.max(e.final_log_odds, ...bars.map((b) => Math.max(b.from, b.to))) + 1;
  const rowH = 28;
  const H = (bars.length + 2) * rowH + 30;
  return (
    <Frame height={H} label={`Why one fraud was flagged: starting from the average score, the features pushed it up to ${pct(e.score, 1)}.`}>
      {(W) => {
        const labelW = Math.min(150, W * 0.38);
        const x = linear(lo, hi, labelW, W - 16);
        const thr = logit(report.threshold.value);
        const row = (i: number) => i * rowH + 4;
        return (
          <>
            <line x1={x(thr)} x2={x(thr)} y1={0} y2={H - 26} stroke="var(--caught)" strokeDasharray="3 4" />
            <text x={labelW - 10} y={row(0) + 15} textAnchor="end">Typical payment</text>
            <rect x={x(e.base_log_odds) - 1.5} y={row(0) + 3} width={3} height={rowH - 8} fill="var(--ink-faint)" />
            <text x={x(e.base_log_odds) + 8} y={row(0) + 15}>{(sigmoid(e.base_log_odds) * 100).toFixed(3)}% chance</text>
            {bars.map((b, i) => (
              <g key={b.label}>
                <text x={labelW - 10} y={row(i + 1) + 15} textAnchor="end">{b.label}</text>
                <rect x={x(Math.min(b.from, b.to))} y={row(i + 1) + 3} width={Math.max(2, Math.abs(x(b.to) - x(b.from)))} height={rowH - 8}
                  rx={2} fill={b.v >= 0 ? "var(--missed)" : "var(--caught)"} />
                <text x={x(Math.max(b.from, b.to)) + 6} y={row(i + 1) + 15} className="halo">{b.v >= 0 ? "+" : "−"}{Math.abs(b.v).toFixed(1)}</text>
              </g>
            ))}
            <text x={labelW - 10} y={row(bars.length + 1) + 15} textAnchor="end" className="strong">This payment</text>
            <rect x={x(e.final_log_odds) - 1.5} y={row(bars.length + 1) + 3} width={3} height={rowH - 8} fill="var(--ink)" />
            <text x={x(e.final_log_odds) - 8} y={row(bars.length + 1) + 15} textAnchor="end" className="strong halo">{pct(e.score, 1)} fraud score</text>
            <text x={x(thr) + 5} y={H - 8}>Alert line</text>
          </>
        );
      }}
    </Frame>
  );
}

/* --------------------------------------------------------------------------- helpers */
export function featureName(f: string) {
  if (f === "log_amount") return "Amount";
  if (f === "hour") return "Time of day";
  return `Component ${f}`;
}

function niceTicks(lo: number, hi: number, n: number) {
  const span = hi - lo;
  const step0 = span / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => span / s <= n) ?? mag * 10;
  const out: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(Math.round(v * 100) / 100);
  return out;
}

function usdShort(v: number) {
  const a = Math.abs(v);
  const s = a >= 1000 ? `$${(a / 1000).toFixed(a % 1000 ? 1 : 0)}k` : `$${num(a)}`;
  return v < 0 ? `−${s}` : s;
}

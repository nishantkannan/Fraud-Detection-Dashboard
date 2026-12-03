import raw from "./data/report.json";

export type Confusion = {
  threshold: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  alerts: number;
  amount_caught: number;
  amount_missed: number;
  net_savings?: number;
};

type ModelRow = { key: string; name: string; short: string; pr_auc: number; roc_auc: number; brier: number; fit_seconds: number };
type Curve = { pr: [number, number][]; roc: [number, number][] };

export type Report = {
  generated_at: string;
  assumptions: { review_cost: number; tie_tolerance: number };
  audit: {
    rows: number;
    frauds: number;
    fraud_rate: number;
    duplicate_rows: number;
    duplicate_frauds: number;
    hours_covered: number;
    fraud_amount_total: number;
  };
  clean_rows: number;
  split: { name: string; rows: number; frauds: number; fraud_rate: number; start_hour: number; end_hour: number }[];
  eda: {
    timeline: { hour: number; transactions: number; frauds: number }[];
    hour_of_day: { hour: number; transactions: number; frauds: number; fraud_rate: number }[];
    amount_bands: { band: string; legit_share: number; fraud_share: number; fraud_rate: number }[];
    amount_stats: { legit_median: number; fraud_median: number; legit_mean: number; fraud_mean: number; fraud_max: number };
    separation: { feature: string; ks: number }[];
  };
  comparison: ModelRow[];
  search: ModelRow[];
  selected: { key: string; name: string; short: string };
  threshold: { value: number; validation: Confusion & { net_savings: number }; validation_default_0_5: Confusion };
  test: {
    rows: number;
    frauds: number;
    fraud_amount: number;
    metrics: { pr_auc: number; roc_auc: number; brier: number };
    ci95: Record<"pr_auc" | "roc_auc" | "recall" | "precision" | "amount_caught_share", [number, number]>;
    at_threshold: Confusion & { net_savings: number };
    at_default_0_5: Confusion;
    amount_rule: { alerts: number; frauds_caught: number };
    capture: { share: number; reviewed: number; frauds: number; fraud_share: number }[];
    curves: Record<string, Curve>;
    score_histogram: { lo: number; hi: number; legit: number; fraud: number; legit_n: number; fraud_n: number }[];
    points: [index: number, score: number, fraud: 0 | 1, amount: number][];
    point_floor: number;
    top_alerts: { hour: number; amount: number; score: number; fraud: boolean }[];
  };
  explain: {
    sample: { frauds: number; legit: number };
    global: { feature: string; label: string; mean_abs_shap: number; direction: string }[];
    example: {
      amount: number;
      score: number;
      base_log_odds: number;
      final_log_odds: number;
      contributions: { feature: string; label: string; value: number; shap: number }[];
      other: number;
    };
  };
};

export const report = raw as unknown as Report;

/** Counts at any threshold, computed exactly from the exported test points. */
export function confusionAt(threshold: number): Confusion {
  const t = report.test;
  let tp = 0, fp = 0, caught = 0, missed = 0;
  for (const [, score, fraud, amount] of t.points) {
    const flagged = score >= threshold;
    if (fraud) {
      if (flagged) { tp++; caught += amount; } else missed += amount;
    } else if (flagged) fp++;
  }
  const fn = t.frauds - tp;
  return {
    threshold, tp, fp, fn, tn: t.rows - t.frauds - fp,
    precision: tp + fp ? tp / (tp + fp) : 0,
    recall: tp / t.frauds,
    alerts: tp + fp,
    amount_caught: caught,
    amount_missed: missed,
  };
}

export const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`;
export const num = (v: number) => Math.round(v).toLocaleString("en-US");
export const usd = (v: number) => `$${Math.round(v).toLocaleString("en-US")}`;
/** Hours since the first transaction, as "Day 2, 14:05". */
export const clock = (hours: number) => {
  const day = Math.floor(hours / 24) + 1;
  const h = Math.floor(hours % 24);
  const m = Math.floor((hours * 60) % 60);
  return `Day ${day}, ${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}`;
};

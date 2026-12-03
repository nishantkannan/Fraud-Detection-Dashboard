import { Haystack } from "./charts/Haystack";
import { num, pct, report } from "./report";

/** A 1200×600 summary card used as the project's cover image. Open the dashboard with
 *  ?cover in a 1200×600 window and take a screenshot. */
export function Cover() {
  const t = report.test;
  const at = t.at_threshold;
  return (
    <div className="cover">
      <div className="cover-top">
        <div>
          <p className="cover-kicker">Card fraud detection model</p>
          <p className="cover-title">
            {at.tp} of {t.frauds} frauds found in {num(t.rows)} payments
          </p>
        </div>
        <dl className="cover-figures">
          <div>
            <dt>Frauds caught</dt>
            <dd>{pct(at.recall)}</dd>
          </div>
          <div>
            <dt>Alerts that are fraud</dt>
            <dd>{pct(at.precision)}</dd>
          </div>
          <div>
            <dt>PR-AUC</dt>
            <dd>{t.metrics.pr_auc.toFixed(2)}</dd>
          </div>
        </dl>
      </div>
      <Haystack threshold={report.threshold.value} maxHeight={372} />
      <div className="legend cover-legend">
        <span><span className="swatch" style={{ background: "var(--caught)" }} />Fraud caught</span>
        <span><span className="swatch" style={{ background: "var(--missed)" }} />Fraud missed</span>
        <span><span className="swatch" style={{ background: "var(--alarm)" }} />False alarm</span>
        <span><span className="swatch" style={{ background: "var(--cell)" }} />One legitimate payment</span>
      </div>
    </div>
  );
}

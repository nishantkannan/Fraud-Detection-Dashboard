import { useMemo, useState, type ReactNode } from "react";
import { Haystack } from "./charts/Haystack";
import {
  AmountBands,
  Legend,
  ModelBars,
  NetSavingsChart,
  PrCurve,
  ScoreSeparation,
  ShapBars,
  SLIDER,
  Timeline,
  Waterfall,
} from "./charts/Charts";
import { clock, confusionAt, num, pct, report, usd } from "./report";

const REPO = "https://github.com/nishantkannan/Fraud-Detection-Dashboard";
const logit = (p: number) => Math.log(p / (1 - p));
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

export default function App() {
  const r = report;
  const t = r.test;
  const at = t.at_threshold;
  const ci = t.ci95;
  const chosen = r.threshold.value;
  const [threshold, setThreshold] = useState(chosen);
  const [reviewCost, setReviewCost] = useState(r.assumptions.review_cost);
  const live = useMemo(() => confusionAt(threshold), [threshold]);
  const net = live.amount_caught - reviewCost * live.alerts;

  const testSplit = r.split[2];
  const testHours = testSplit.end_hour - testSplit.start_hour;
  const hod = r.eda.hour_of_day;
  const night = hod.filter((h) => h.hour < 6);
  const allFrauds = hod.reduce((a, h) => a + h.frauds, 0);
  const allTx = hod.reduce((a, h) => a + h.transactions, 0);
  const nightFraudShare = night.reduce((a, h) => a + h.frauds, 0) / allFrauds;
  const nightTxShare = night.reduce((a, h) => a + h.transactions, 0) / allTx;
  const worstHour = hod.reduce((a, b) => (b.fraud_rate > a.fraud_rate ? b : a));
  const bands = r.eda.amount_bands;
  const under10 = bands.slice(0, 2).reduce((a, b) => a + b.fraud_share, 0);
  const under10Legit = bands.slice(0, 2).reduce((a, b) => a + b.legit_share, 0);
  const top = t.capture[0];
  const winner = r.comparison.find((c) => c.key === r.selected.key)!;
  const logistic = r.comparison.find((c) => c.key === "logistic")!;
  const ex = r.explain.example;
  const gbmCount = r.search.filter((s) => s.key.startsWith("gbm")).length;

  return (
    <div className="page">
      <header className="masthead">
        <span>
          <strong>Card fraud detection</strong> model review
        </span>
        <span>
          Tested on the final {testHours.toFixed(1)} hours of data: {num(t.rows)} payments the model never saw
        </span>
      </header>

      <main>
        <section className="hero" aria-labelledby="headline">
          <h1 id="headline">
            {at.alerts} alerts found {at.tp} of the {t.frauds} frauds hidden in {num(t.rows)} card payments.
          </h1>
          <p className="lede">
            Each square is one payment from the held-out test period, in time order. The model sent {at.alerts} of them to review
            ({pct(at.alerts / t.rows, 2)}): {at.tp} were fraud and {at.fp} were false alarms. None of these payments were used to
            build or tune it.
          </p>
          <figure className="haystack">
            <Haystack threshold={threshold} />
            <figcaption>
              <Legend
                items={[
                  ["--caught", `Fraud caught (${live.tp})`],
                  ["--missed", `Fraud missed (${live.fn})`],
                  ["--alarm", `False alarm (${live.fp})`],
                  ["--cell", `Legitimate, not flagged (${num(live.tn)})`],
                ]}
              />
              {threshold !== chosen && (
                <p className="legend">Showing the threshold you set below ({threshold.toFixed(3)}).</p>
              )}
            </figcaption>
          </figure>
        </section>

        <dl className="figures">
          <Figure label="Frauds caught" value={pct(at.recall)} note={`${at.tp} of ${t.frauds}. 95% CI ${pct(ci.recall[0])}–${pct(ci.recall[1])}`} />
          <Figure label="Alerts that are real fraud" value={pct(at.precision)} note={`95% CI ${pct(ci.precision[0])}–${pct(ci.precision[1])}`} />
          <Figure
            label="Fraud dollars stopped"
            value={pct(at.amount_caught / t.fraud_amount)}
            note={`${usd(at.amount_caught)} of ${usd(t.fraud_amount)} in the test period`}
          />
          <Figure
            label="Payments sent to review"
            value={pct(at.alerts / t.rows, 2)}
            note={`About 1 in ${num(t.rows / at.alerts)} payments`}
          />
        </dl>

        <Section
          id="threshold"
          title="Where to draw the alert line is a business decision, so it's a dial."
          intro={
            <>
              <p>
                A missed fraud costs the payment amount. Every alert costs an analyst's time. Move the threshold and the review cost to
                see the trade-off on the test period.
              </p>
              <p>
                The default ({chosen.toFixed(2)}) maximised net savings on the validation period, before the test period was scored, so
                the figures above are an honest preview of live performance.
              </p>
            </>
          }
        >
          <div className="panel">
            <div className="controls">
              <div className="control">
                <label htmlFor="thr">
                  Alert when the fraud score is at least <output htmlFor="thr">{threshold.toFixed(3)}</output>
                </label>
                <input
                  id="thr"
                  type="range"
                  min={0}
                  max={1000}
                  value={Math.round(((logit(threshold) - SLIDER.min) / (SLIDER.max - SLIDER.min)) * 1000)}
                  onChange={(e) => setThreshold(sigmoid(SLIDER.min + (Number(e.target.value) / 1000) * (SLIDER.max - SLIDER.min)))}
                  aria-valuetext={`${threshold.toFixed(3)}: ${live.alerts} alerts`}
                />
              </div>
              <div className="control">
                <label htmlFor="cost">
                  Cost to review one alert <output htmlFor="cost">{usd(reviewCost)}</output>
                </label>
                <input id="cost" type="range" min={0} max={50} step={1} value={reviewCost} onChange={(e) => setReviewCost(Number(e.target.value))} />
              </div>
            </div>

            <div className="outcomes" aria-live="polite">
              <Outcome color="--caught" label="Frauds caught" value={`${live.tp} of ${t.frauds}`} detail={usd(live.amount_caught)} />
              <Outcome color="--missed" label="Frauds missed" value={String(live.fn)} detail={usd(live.amount_missed)} />
              <Outcome color="--alarm" label="False alarms" value={num(live.fp)} detail={`${pct(live.alerts ? live.fp / live.alerts : 0)} of alerts`} />
              <Outcome label="Net savings" value={usd(net)} detail={`after ${num(live.alerts)} reviews`} />
            </div>

            <p className="verdict">
              {live.alerts === 0
                ? "At this threshold nothing is flagged, so every fraud gets through."
                : `Reviewing ${num(live.alerts)} payments stops ${usd(live.amount_caught)} of fraud for ${usd(reviewCost * live.alerts)} in review time${net > 0 ? `, a net saving of ${usd(net)}.` : `, which costs more than it saves.`}`}{" "}
              {(threshold !== chosen || reviewCost !== r.assumptions.review_cost) && (
                <button
                  className="button-reset"
                  onClick={() => {
                    setThreshold(chosen);
                    setReviewCost(r.assumptions.review_cost);
                  }}
                >
                  Reset to the validated default
                </button>
              )}
            </p>

            <NetSavingsChart threshold={threshold} reviewCost={reviewCost} />
            <Legend items={[["--caught", "Net savings on the test period"], ["--ink-faint", "Validated default (dashed)"]]} />
          </div>
        </Section>

        <Section
          id="amounts"
          title="Fraud hides in small payments, so a rule that reviews the biggest ones finds nothing."
          intro={
            <>
              <p>
                {pct(under10)} of frauds are under $10, against {pct(under10Legit)} of legitimate payments. The median fraud is{" "}
                {usd(r.eda.amount_stats.fraud_median)}; the median legitimate payment is {usd(r.eda.amount_stats.legit_median)}.
              </p>
              <p>
                Reviewing the {t.amount_rule.alerts} largest payments in the test period would have caught {t.amount_rule.frauds_caught}{" "}
                {t.amount_rule.frauds_caught === 1 ? "fraud" : "frauds"}. The model's {at.alerts} alerts caught {at.tp}.
              </p>
            </>
          }
        >
          <div className="panel">
            <h3>Where payments fall by amount</h3>
            <p className="sub">Share of each group, all {num(r.clean_rows)} payments</p>
            <AmountBands />
            <Legend items={[["--ref", "Legitimate"], ["--missed", "Fraud"]]} />
          </div>
        </Section>

        <Section
          id="timing"
          title="Fraud spikes overnight, when fewest people are paying."
          intro={
            <>
              <p>
                {pct(nightFraudShare)} of frauds happen between midnight and 6 a.m., when only {pct(nightTxShare)} of payments do. At{" "}
                {String(worstHour.hour).padStart(2, "0")}:00, 1 payment in {Math.round(1 / worstHour.fraud_rate)} is fraud, against 1 in{" "}
                {Math.round(1 / r.audit.fraud_rate)} overall.
              </p>
              <p>
                The bars at the top show how the two days were split. The model learned from the first period, was tuned on the second
                and tested once on the third, the same way it would meet new payments in production.
              </p>
            </>
          }
        >
          <div className="panel">
            <h3>Payments and frauds, hour by hour</h3>
            <p className="sub">
              {num(r.clean_rows)} payments over two days, {num(r.audit.frauds - r.audit.duplicate_frauds)} of them fraud
            </p>
            <Timeline />
          </div>
        </Section>

        <Section
          id="model"
          title={`${r.selected.short} beat simpler models on payments it hadn't trained on.`}
          intro={
            <>
              <p>
                Models were compared on PR-AUC, which measures how well frauds are ranked above legitimate payments when fraud is rare.
                Guessing scores {(t.frauds / t.rows).toFixed(3)}; a perfect ranking scores 1.
              </p>
              <p>
                {r.selected.short} scored {winner.pr_auc.toFixed(2)} on validation against {logistic.pr_auc.toFixed(2)} for logistic
                regression, picked from {gbmCount} configurations. On the test period it scored {t.metrics.pr_auc.toFixed(2)} (95% CI{" "}
                {ci.pr_auc[0].toFixed(2)}–{ci.pr_auc[1].toFixed(2)}), so it held up on new data.
              </p>
            </>
          }
        >
          <div className="pair">
            <div className="panel">
              <h3>Model comparison</h3>
              <p className="sub">PR-AUC on the validation period, best of each family</p>
              <ModelBars />
            </div>
            <div className="panel">
              <h3>Precision against recall</h3>
              <p className="sub">Test period: higher and further right is better</p>
              <PrCurve />
              <Legend items={[["--caught", r.selected.short], ["--ref", "Logistic regression"], ["--missed", "Guessing"]]} />
            </div>
          </div>
          <div className="panel">
            <h3>The model pulls frauds away from everyday payments</h3>
            <p className="sub">
              Share of each group at each fraud score, test period. Reviewing just the top {pct(top.share, 1)} of scores ({top.reviewed}{" "}
              payments) catches {pct(top.fraud_share)} of frauds.
            </p>
            <ScoreSeparation />
            <div className="scroll-x">
              <table>
                <caption className="sr-only">Frauds caught by reviewing the highest-scoring payments</caption>
                <thead>
                  <tr>
                    <th>Review the riskiest</th>
                    <th className="r">Payments reviewed</th>
                    <th className="r">Frauds caught</th>
                    <th className="r">Share of all frauds</th>
                  </tr>
                </thead>
                <tbody>
                  {t.capture.map((c) => (
                    <tr key={c.share}>
                      <td>{`${+(c.share * 100).toFixed(2)}%`} of payments</td>
                      <td className="r">{num(c.reviewed)}</td>
                      <td className="r">{c.frauds}</td>
                      <td className="r">{pct(c.fraud_share)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Section>

        <Section
          id="drivers"
          title="Every alert comes with the reasons it fired."
          intro={
            <>
              <p>
                SHAP values split each score into the push from each feature, so an analyst can see why a payment was flagged before acting
                on it.
              </p>
              <p>
                The card issuer anonymised 28 of the features (components V1–V28) to protect cardholders, so their business meaning is
                hidden. The explanations still show which signals fired, and that the model leans on the same few components every time.
              </p>
            </>
          }
        >
          <div className="pair">
            <div className="panel">
              <h3>What moves the score most</h3>
              <p className="sub">
                Across all {r.explain.sample.frauds} test frauds and {num(r.explain.sample.legit)} legitimate payments
              </p>
              <ShapBars />
            </div>
            <div className="panel">
              <h3>Why one {usd(ex.amount)} payment was flagged</h3>
              <p className="sub">The largest fraud the model caught, built up from a typical payment</p>
              <Waterfall />
              <Legend items={[["--missed", "Pushes towards fraud"], ["--caught", "Pushes towards legitimate"]]} />
            </div>
          </div>
          <div className="panel">
            <h3>The riskiest payments in the test period</h3>
            <p className="sub">What an analyst's review queue would have started with</p>
            <div className="scroll-x">
              <table>
                <thead>
                  <tr>
                    <th>When</th>
                    <th className="r">Amount</th>
                    <th className="r">Fraud score</th>
                    <th>Outcome</th>
                  </tr>
                </thead>
                <tbody>
                  {t.top_alerts.map((a, i) => (
                    <tr key={i}>
                      <td>{clock(a.hour)}</td>
                      <td className="r">{usd(a.amount)}</td>
                      <td className="r">{a.score.toFixed(4)}</td>
                      <td>
                        <span className="tag">
                          <span className="swatch" style={{ background: a.fraud ? "var(--caught)" : "var(--alarm)" }} />
                          {a.fraud ? "Fraud, caught" : "Legitimate, false alarm"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </Section>

        <Section
          id="method"
          title="Built to be trusted, not just to score well."
          intro={
            <p>
              Fraud models fail quietly when the test is easier than real life. These steps keep the numbers on this page honest. The full
              code, tests and report are on{" "}
              <a href={REPO} target="_blank" rel="noreferrer" style={{ color: "var(--caught)" }}>
                GitHub
              </a>
              .
            </p>
          }
        >
          <div className="panel">
            <ol className="steps">
              <Step title="Audit the data">
                {num(r.audit.rows)} payments, {r.audit.frauds} frauds ({pct(r.audit.fraud_rate, 3)}). Schema, missing values and time order
                are checked on load. {num(r.audit.duplicate_rows)} exact duplicate rows were removed so no payment could appear on both
                sides of a split.
              </Step>
              <Step title="Split by time, not at random">
                Train on the first {pct(0.6)} of payments, tune on the next {pct(0.2)}, test on the last {pct(0.2)}. A random split would let
                the model learn from payments that happen after the ones it is tested on.
              </Step>
              <Step title="Engineer features that travel">
                Log-scaled amount and a cyclical time of day (so 23:00 sits next to 01:00). The raw timestamp is dropped because it only
                encodes position in this two-day sample.
              </Step>
              <Step title="Compare models fairly">
                A prior-only baseline, logistic regression (plain and class-weighted), a random forest and {gbmCount} gradient boosting
                configurations, all trained on the same period and ranked on validation PR-AUC. A simpler model wins any near-tie.
              </Step>
              <Step title="Choose the alert line with a cost model">
                Net savings = fraud dollars caught − {usd(r.assumptions.review_cost)} × alerts, maximised on validation. The test period
                is not touched.
              </Step>
              <Step title="Score the test period once">
                With 95% confidence intervals from {num(1000)} bootstrap resamples, because {t.frauds} frauds is a small sample and the
                intervals are wide.
              </Step>
              <Step title="Explain every score">SHAP values from the fitted model, summarised overall and for individual alerts.</Step>
            </ol>
          </div>
          <div className="panel">
            <h3>Limits</h3>
            <ul className="limits">
              <li>Two days of European card data from 2013. A live model needs months of history and checks for drift.</li>
              <li>
                The anonymised components were computed by the issuer over the whole dataset, so a little information from the test period
                is baked into the inputs. It can't be undone without the raw data.
              </li>
              <li>
                Dollar figures are for the {testHours.toFixed(1)}-hour test window only, and the review cost is an assumption. Use the dial
                to try others.
              </li>
              <li>The time-of-day signal rests on two nights of data and should be revisited with more history.</li>
            </ul>
          </div>
        </Section>
      </main>

      <footer className="footer">
        Data: credit card transactions made by European cardholders in September 2013, released by the Machine Learning Group at
        Université Libre de Bruxelles. Model and dashboard by Nishant Kannan.{" "}
        <a href={REPO} target="_blank" rel="noreferrer">
          Source on GitHub
        </a>
        .
      </footer>
    </div>
  );
}

function Figure({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="figure">
      <dt>{label}</dt>
      <dd>
        {value}
        <span className="note">{note}</span>
      </dd>
    </div>
  );
}

function Outcome({ color, label, value, detail }: { color?: string; label: string; value: string; detail: string }) {
  return (
    <div className="outcome">
      <div className="k">
        {color && <span className="swatch" style={{ background: `var(${color})` }} />}
        {label}
      </div>
      <div className="v">{value}</div>
      <div className="d">{detail}</div>
    </div>
  );
}

function Section({ id, title, intro, children }: { id: string; title: string; intro: ReactNode; children: ReactNode }) {
  return (
    <section id={id} className="section" aria-labelledby={`${id}-title`}>
      <header>
        <h2 id={`${id}-title`}>{title}</h2>
        {intro}
      </header>
      <div>{children}</div>
    </section>
  );
}

function Step({ title, children }: { title: string; children: ReactNode }) {
  return (
    <li>
      <div>
        <strong>{title}</strong>
        <p>{children}</p>
      </div>
    </li>
  );
}

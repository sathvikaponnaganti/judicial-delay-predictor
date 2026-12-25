import { useState, useEffect } from "react";
import axios from "axios";
import RiskRanking from "./RiskRanking";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from "recharts";

const API_BASE = "http://127.0.0.1:5000";
const f3 = (v) => Number(v).toFixed(3);
const p1 = (v) => `${(Number(v) * 100).toFixed(1)}%`;

export default function ModelFairness() {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    axios.get(`${API_BASE}/api/model-info`)
      .then((r) => setInfo(r.data))
      .catch((e) => setError("Could not load model information: " + e.message));
  }, []);

  if (error) return <div style={styles.error}>⚠️ {error}</div>;
  if (!info) return <div style={styles.loading}>Loading model information...</div>;

  const rows = info.classifier;
  const find = (prefix) => rows.find((r) => String(r.variant).startsWith(prefix));
  const v1 = find("1"), v2 = find("2"), v3 = find("3"), v4 = find("4");
  const reg = info.regression;
  const regM = reg.deployed_target === "log1p" ? reg.log_target : reg.raw_target;
  const regGain = (1 - regM.mae / reg.median_baseline_mae) * 100;
  const importance = [...info.importance].sort((a, b) => b.importance - a.importance);
  const proto = info.protocol;

  return (
    <div style={styles.page}>
      <h2 style={styles.title}>🧪 Model and Fairness</h2>
      <p style={styles.subtitle}>
        How the models were built and tested, how they compare with the published study, and what they cannot do.
      </p>

      <section style={styles.card}>
        <h3 style={styles.h3}>Evaluation design</h3>
        <ul style={styles.list}>
          <li>Trained on cases filed in <b>{proto.train_years}</b> and tested on cases filed in <b>{proto.test_year}</b>, a later year the model never saw.</li>
          <li>Delayed means <b>resolved after {proto.delay_threshold_months} months or still unresolved</b> when the data ends in March 2020.</li>
          <li>{Number(proto.rows_per_year).toLocaleString()} randomly sampled cases per filing year were used for modelling.</li>
        </ul>
      </section>

      <section style={styles.card}>
        <h3 style={styles.h3}>Delay classifier: four feature sets</h3>
        <div style={styles.tableWrap}>
          <table style={styles.table}>
            <thead>
              <tr>
                <th style={styles.th}>Feature set</th>
                <th style={styles.thNum}>AUC</th>
                <th style={styles.thNum}>Delayed-case recall</th>
                <th style={styles.thNum}>Accuracy</th>
                <th style={styles.thNum}>Majority baseline</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const deployed = String(r.variant).includes("deployed");
                return (
                  <tr key={r.variant} style={deployed ? styles.trDeployed : undefined}>
                    <td style={styles.td}>{r.variant}</td>
                    <td style={styles.tdNum}>{f3(r.auc)}</td>
                    <td style={styles.tdNum}>{f3(r.delayed_recall)}</td>
                    <td style={styles.tdNum}>{p1(r.accuracy)}</td>
                    <td style={styles.tdNum}>{p1(r.majority_baseline)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
        <p style={styles.note}>
          Accuracy is only slightly above always predicting the majority class, so AUC and delayed-case recall are the
          more informative figures. The highlighted row is the model used on the Predict page. It only uses what the form
          collects: state, district, case type, filing month and severity.
        </p>
      </section>

      <div style={styles.cards3}>
        <div style={styles.kpi}>
          <div style={styles.kpiLabel}>Effect of severity inputs</div>
          <div style={styles.kpiValue}>AUC {f3(v1.auc)} → {f3(v2.auc)}</div>
          <div style={styles.kpiSmall}>Delayed-case recall {f3(v1.delayed_recall)} → {f3(v2.delayed_recall)} after adding criminal status, sections charged and the non-bailable flag</div>
        </div>
        <div style={styles.kpi}>
          <div style={styles.kpiLabel}>Effect of removing gender fields</div>
          <div style={styles.kpiValue}>AUC {f3(v2.auc)} → {f3(v3.auc)}</div>
          <div style={styles.kpiSmall}>A change of {Math.abs(v2.auc - v3.auc).toFixed(3)}, so the deployed model can leave them out</div>
        </div>
        <div style={styles.kpi}>
          <div style={styles.kpiLabel}>Duration model (on-time cases)</div>
          <div style={styles.kpiValue}>{regM.mae.toFixed(2)} months</div>
          <div style={styles.kpiSmall}>Mean absolute error, {regGain.toFixed(0)}% lower than the {reg.median_baseline_mae.toFixed(2)}-month median baseline</div>
        </div>
      </div>

      <RiskRanking />

      <section style={styles.card}>
        <h3 style={styles.h3}>What the deployed model relies on</h3>
        <ResponsiveContainer width="100%" height={300}>
          <BarChart data={importance} layout="vertical" margin={{ left: 40, right: 30 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis type="number" tick={{ fontSize: 11 }} />
            <YAxis type="category" dataKey="feature" interval={0} width={160} tick={{ fontSize: 11 }} />
            <Tooltip formatter={(v) => Number(v).toFixed(3)} />
            <Bar dataKey="importance" name="Importance" fill="#2563eb" radius={[0, 6, 6, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </section>

      <section style={styles.card}>
        <h3 style={styles.h3}>Comparison with the published base study</h3>
        <div style={styles.tableWrap}>
          <table style={styles.table}>
            <thead>
              <tr>
                <th style={styles.th}></th>
                <th style={styles.th}>Bhatnagar and Huchhanavar (2026)</th>
                <th style={styles.th}>This project</th>
              </tr>
            </thead>
            <tbody>
              <tr><td style={styles.td}>Data</td><td style={styles.td}>22.4 million criminal cases, all India</td><td style={styles.td}>2.8 million sampled cases, three states, all case types</td></tr>
              <tr><td style={styles.td}>Test design</td><td style={styles.td}>Random split</td><td style={styles.td}>Train on earlier years, test on a later year</td></tr>
              <tr><td style={styles.td}>Delay classifier</td><td style={styles.td}>Accuracy 80.0%, AUC 0.89</td><td style={styles.td}>Accuracy {p1(v4.accuracy)}, AUC {f3(v4.auc)}</td></tr>
              <tr><td style={styles.td}>On-time duration error</td><td style={styles.td}>MAE 3.33 months</td><td style={styles.td}>MAE {regM.mae.toFixed(2)} months</td></tr>
              <tr><td style={styles.td}>Gender fields</td><td style={styles.td}>Excluded after a perturbation check</td><td style={styles.td}>Audited, then excluded from the deployed model</td></tr>
              <tr><td style={styles.td}>Application</td><td style={styles.td}>Models and code only</td><td style={styles.td}>Interactive dashboard with explanations</td></tr>
            </tbody>
          </table>
        </div>
        <p style={styles.note}>
          This is not a like-for-like comparison. The base study uses far more data, a random split, and richer features
          such as judge tenure and section codes. Our test is stricter and our feature set is smaller, so we do not claim
          to match its classifier.
        </p>
      </section>

      <section style={styles.card}>
        <h3 style={styles.h3}>Fairness audit</h3>
        <ul style={styles.list}>
          <li>The petitioner’s advocate gender is recorded as male or female for 3,056,032 of the 6,163,771 cases (about half), and 10.9% of those are female. It is inferred from names, so it is noisy.</li>
          <li>Advocate gender is strongly associated with case type (chi-square 33,188, 127 d.f.) and with district (chi-square 30,180, 52 d.f.), so it can act as a stand-in for those fields.</li>
          <li>The raw gap in delayed share, female minus male advocate, is −2.05 points. Holding case type fixed, it becomes +0.80 points. Within the 39 case types with at least 500 cases per gender, the average absolute gap is 2.7 points and female-advocate cases are more delayed in 19 of the 39. The case type c.c. stands out at +11.4 points and deserves a closer look.</li>
          <li>Removing the gender fields changed the AUC by only {Math.abs(v2.auc - v3.auc).toFixed(3)}, so the deployed model leaves them out.</li>
          <li>These checks point to an effect that is mostly about case mix, but they cannot prove that no bias exists.</li>
        </ul>
      </section>

      <section style={styles.card}>
        <h3 style={styles.h3}>Does the model go stale?</h3>
        <ul style={styles.list}>
          <li>Trained on 2016 filings, the model scores an AUC of 0.758 on 2017 filings. Trained on 2015 it scores 0.743, and trained on 2014 it scores 0.736. Training three years earlier costs about 0.022.</li>
          <li>District rankings are steadier. The rank correlation of district delayed shares is 0.94 (2014 vs 2015), 0.92 (2014 vs 2016) and 0.87 (2014 vs 2017) across 53 districts.</li>
          <li>This shows that the patterns persist across the years we have. It does not show how the model would do on cases filed today.</li>
        </ul>
      </section>

      <section style={styles.card}>
        <h3 style={styles.h3}>Limitations</h3>
        <ul style={styles.list}>
          <li>Data covers filings from 2014 to 2017 and outcomes until March 2020. No newer case-level data is public.</li>
          <li>The estimated chance of delay is calibrated on 2017 filings, so it describes historical patterns and will drift as courts change.</li>
          <li>The duration estimate applies only to cases resolved within 24 months.</li>
          <li>Court and judge details are not used because the form does not collect them.</li>
          <li>Predictions are estimates for planning and are not legal advice.</li>
        </ul>
      </section>
    </div>
  );
}

const styles = {
  page: { width: "100%" },
  title: { margin: 0, fontSize: "27px", color: "#172554" },
  subtitle: { margin: "6px 0 20px", color: "#64748b", fontSize: "14px" },
  card: { background: "#ffffff", borderRadius: "17px", padding: "23px", marginBottom: "22px",
          border: "1px solid #e2e8f0", boxShadow: "0 6px 25px rgba(15,23,42,0.06)" },
  h3: { margin: "0 0 10px", fontSize: "19px", color: "#172554" },
  list: { margin: 0, paddingLeft: "20px", color: "#334155", fontSize: "13px", lineHeight: "1.7", textAlign: "left" },
  tableWrap: { overflowX: "auto" },
  table: { width: "100%", borderCollapse: "collapse", fontSize: "13px" },
  th: { textAlign: "left", padding: "10px 12px", borderBottom: "2px solid #cbd5e1", color: "#172554" },
  thNum: { textAlign: "right", padding: "10px 12px", borderBottom: "2px solid #cbd5e1", color: "#172554" },
  td: { padding: "9px 12px", borderBottom: "1px solid #e2e8f0", color: "#334155", textAlign: "left" },
  tdNum: { padding: "9px 12px", borderBottom: "1px solid #e2e8f0", color: "#334155", textAlign: "right" },
  trDeployed: { background: "#eff6ff", fontWeight: "700" },
  note: { marginTop: "12px", color: "#64748b", fontSize: "12px", lineHeight: "1.6" },
  cards3: { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "15px", marginBottom: "22px" },
  kpi: { padding: "19px", borderRadius: "15px", background: "#f8fafc", border: "1px solid #e2e8f0" },
  kpiLabel: { fontSize: "11px", color: "#64748b", fontWeight: "700" },
  kpiValue: { marginTop: "6px", fontSize: "21px", fontWeight: "800", color: "#172554" },
  kpiSmall: { marginTop: "6px", color: "#64748b", fontSize: "11px", lineHeight: "1.5" },
  loading: { minHeight: "300px", display: "flex", alignItems: "center", justifyContent: "center", color: "#64748b" },
  error: { padding: "18px", borderRadius: "12px", background: "#fef2f2", color: "#b91c1c" },
};

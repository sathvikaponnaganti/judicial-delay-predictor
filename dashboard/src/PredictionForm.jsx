import { useState, useEffect } from "react";
import axios from "axios";
import WhatIf from "./WhatIf";

// The new backend (src/app_final.py) runs on port 5001 while we test.
const API_BASE = "http://127.0.0.1:5000";

const MONTHS = ["January", "February", "March", "April", "May", "June", "July",
  "August", "September", "October", "November", "December"];
const titleCase = (s) => String(s).replace(/\b\w/g, (c) => c.toUpperCase());
const pct = (x) => (x === null || x === undefined ? "n/a" : `${(x * 100).toFixed(0)}%`);

export default function PredictionForm() {
  const [options, setOptions] = useState({ states: [], districts: [], case_types: [] });
  const [form, setForm] = useState({
    state_code: "", dist_code: "", type_name_label: "", filing_month: "",
    is_criminal: "", number_sections_ipc: "", offence_type: "",
  });
  const [result, setResult] = useState(null);
  const [lastPayload, setLastPayload] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  useEffect(() => {
    const url = form.state_code
      ? `${API_BASE}/api/districts?state_code=${form.state_code}`
      : `${API_BASE}/api/districts`;
    axios.get(url)
      .then((res) => setOptions(res.data))
      .catch((err) => setError("Could not load form options: " + err.message));
  }, [form.state_code]);

  const handleChange = (e) => {
    const { name, value } = e.target;
    setForm((prev) => {
      const next = { ...prev, [name]: value };
      if (name === "state_code") next.dist_code = "";
      if (name === "is_criminal" && value === "") {
        next.number_sections_ipc = "";
        next.offence_type = "";
      }
      return next;
    });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!form.state_code || !form.dist_code || !form.type_name_label || !form.filing_month) {
      setError("Please select a state, district, case type and filing month.");
      return;
    }
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const res = await axios.post(`${API_BASE}/api/predict`, {
        state_code: Number(form.state_code),
        dist_code: form.dist_code,
        type_name_label: form.type_name_label,
        filing_month: Number(form.filing_month),
        is_criminal: form.is_criminal === "" ? null : Number(form.is_criminal),
        number_sections_ipc: form.number_sections_ipc === "" ? null : Number(form.number_sections_ipc),
        offence_type: form.offence_type || null,
      });
      setResult(res.data);
      setLastPayload(JSON.parse(res.config.data));
    } catch (err) {
      setError("Prediction failed: " + (err.response?.data?.error || err.message));
    } finally {
      setLoading(false);
    }
  };

  const ctx = result?.context || {};
  const benchShare = ctx.district_delayed_share ?? ctx.state_delayed_share;
  const benchName = ctx.district_delayed_share != null ? ctx.district_name : ctx.state_name;
  const severityOn = form.is_criminal !== "";

  return (
    <div style={styles.page}>
      <div style={styles.pageHeading}>
        <h2 style={styles.heading}>📋 Enter Case Details</h2>
        <p style={styles.headingText}>
          Estimate the risk that a case runs beyond two years, and how long it may take if resolved sooner.
        </p>
      </div>

      <div className="layout-grid" style={styles.layout}>
        {/* ================= FORM ================= */}
        <section className="no-print" style={styles.card}>
          <div style={styles.cardHeader}>
            <div style={styles.cardIcon}>⚖️</div>
            <div>
              <h3 style={styles.cardTitle}>Case Information</h3>
              <p style={styles.cardSubtitle}>Fields marked * are required</p>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <div style={styles.grid}>
              <div style={styles.field}>
                <label style={styles.label}>📍 State *</label>
                <select name="state_code" value={form.state_code} onChange={handleChange} style={styles.input}>
                  <option value="">Select a state</option>
                  {options.states.map((s) => (
                    <option key={s.code} value={s.code}>{s.label}</option>
                  ))}
                </select>
              </div>

              <div style={styles.field}>
                <label style={styles.label}>🏛 District *</label>
                <select name="dist_code" value={form.dist_code} onChange={handleChange}
                        style={styles.input} disabled={!form.state_code}>
                  <option value="">{form.state_code ? "Select a district" : "Select a state first"}</option>
                  {options.districts.map((d) => (
                    <option key={d.code} value={d.code}>{d.label}</option>
                  ))}
                </select>
              </div>

              <div style={styles.field}>
                <label style={styles.label}>⚖ Case Type *</label>
                <select name="type_name_label" value={form.type_name_label} onChange={handleChange} style={styles.input}>
                  <option value="">Select a case type</option>
                  <option value="unknown">Not listed / other</option>
                  {options.case_types.map((t) => (
                    <option key={t} value={t}>{titleCase(t)}</option>
                  ))}
                </select>
              </div>

              <div style={styles.field}>
                <label style={styles.label}>📅 Filing Month *</label>
                <select name="filing_month" value={form.filing_month} onChange={handleChange} style={styles.input}>
                  <option value="">Select a month</option>
                  {MONTHS.map((m, i) => (
                    <option key={m} value={i + 1}>{m}</option>
                  ))}
                </select>
              </div>

              <div style={styles.field}>
                <label style={styles.label}>🔺 Nature of Case (severity)</label>
                <select name="is_criminal" value={form.is_criminal} onChange={handleChange} style={styles.input}>
                  <option value="">Not sure</option>
                  <option value="0">Civil / other</option>
                  <option value="1">Criminal</option>
                </select>
              </div>

              <div style={styles.field}>
                <label style={styles.label}>📑 Sections Charged</label>
                <input type="number" name="number_sections_ipc" min="0" max="40"
                       placeholder={severityOn ? "e.g. 3" : "Choose the nature first"}
                       value={form.number_sections_ipc} onChange={handleChange}
                       style={styles.input} disabled={!severityOn} />
              </div>

              <div style={styles.field}>
                <label style={styles.label}>🚔 Offence Type</label>
                <select name="offence_type" value={form.offence_type} onChange={handleChange}
                        style={styles.input} disabled={!severityOn}>
                  <option value="">Not sure</option>
                  <option value="bailable">Bailable</option>
                  <option value="non-bailable">Non-bailable</option>
                </select>
              </div>
            </div>

            <div style={styles.infoBox}>
              <div style={styles.infoTitle}>ℹ️ How it works</div>
              <p style={styles.infoText}>
                The model is trained on 2.1 million sampled eCourts cases filed in 2014-2016 (and tested on 700,000 cases from 2017) from Andhra Pradesh,
                Karnataka and Telangana. A case counts as delayed if it ran beyond 24 months or was still unresolved.
                Severity details are optional and improve the estimate.
              </p>
            </div>

            <button type="submit" disabled={loading}
                    style={{ ...styles.predictButton, opacity: loading ? 0.7 : 1 }}>
              {loading ? "⏳ Predicting..." : "✨ Predict Case"}
            </button>
          </form>

          {error && <div style={styles.error}>⚠️ {error}</div>}
        </section>

        {/* ================= RESULT ================= */}
        <section style={styles.card}>
          {!result ? (
            <div style={styles.emptyResult}>
              <div style={styles.emptyIcon}>🔮</div>
              <h3 style={styles.emptyTitle}>Prediction Result</h3>
              <p style={styles.emptyText}>
                Enter the case details and click <b>Predict Case</b> to see the delay risk and expected duration.
              </p>
            </div>
          ) : (
            <>
              <div style={styles.resultHeader}>
                <div style={styles.resultIcon}>📊</div>
                <div>
                  <h3 style={styles.cardTitle}>Prediction Result</h3>
                  <p style={styles.cardSubtitle}>AI-generated case analysis</p>
                  <button className="no-print" onClick={() => window.print()} style={{ marginTop: "8px", padding: "6px 12px", border: "1px solid #cbd5e1", borderRadius: "8px", background: "#fff", color: "#172554", fontSize: "12px", fontWeight: "700", cursor: "pointer" }}>🖨 Save as PDF</button>
                </div>
              </div>

              <div style={styles.resultGrid}>
                <div style={{ ...styles.resultBox, background: result.risk_score >= 0.5 ? "#fff1f2" : result.risk_score >= 0.25 ? "#fffbeb" : "#ecfdf5" }}>
                  <div style={styles.resultLabel}>Delay Risk</div>
                  <div style={{ ...styles.resultValue, color: result.risk_score >= 0.5 ? "#dc2626" : result.risk_score >= 0.25 ? "#d97706" : "#059669" }}>
                    {result.risk_score >= 0.5 ? "Higher risk" : result.risk_score >= 0.25 ? "Moderate risk" : "Lower risk"}
                  </div>
                  <div style={styles.resultSmall}>Estimated chance of delay: <b>{pct(result.risk_score)}</b></div>
                </div>

                <div style={{ ...styles.resultBox, background: "#eff6ff" }}>
                  <div style={styles.resultLabel}>If resolved within 2 years</div>
                  <div style={{ ...styles.durationValue, color: "#2563eb" }}>
                    {result.ontime_duration_months} months
                  </div>
                  <div style={styles.resultSmall}>
                    typical range {result.ontime_duration_range[0]}-{result.ontime_duration_range[1]} months
                  </div>
                </div>

                <div style={{ ...styles.resultBox, background: "#f5f3ff" }}>
                  <div style={styles.resultLabel}>Local benchmark</div>
                  <div style={{ ...styles.durationValue, color: "#7c3aed" }}>{pct(benchShare)}</div>
                  <div style={styles.resultSmall}>
                    of cases in {benchName || "this area"} ran past 24 months or stayed unresolved
                  </div>
                </div>
              </div>

              <div style={styles.explanationCard}>
                <div style={styles.explanationHeader}>💡 Why this score?</div>
                <p style={styles.explanationIntro}>
                  Red bars push the delay risk up, green bars pull it down.
                </p>
                {result.factors.map((f, i) => (
                  <div key={i} style={styles.factorRow}>
                    <div style={styles.factorText}>
                      <b>{f.feature}</b> <span style={{ color: "#64748b" }}>({f.value})</span>
                    </div>
                    <div style={styles.barTrack}>
                      <div style={{
                        ...styles.barFill,
                        width: `${Math.min(100, Math.abs(f.effect) * 400)}%`,
                        background: f.effect > 0 ? "#dc2626" : "#059669",
                      }} />
                    </div>
                    <div style={styles.factorEffect}>{f.effect > 0 ? "+" : ""}{f.effect.toFixed(3)}</div>
                  </div>
                ))}
              </div>
            </>
          )}
        </section>
      </div>

      {result && lastPayload && <WhatIf payload={lastPayload} />}

      {result && lastPayload && (
        <div className="print-only" style={{ marginTop: "16px", fontSize: "12px", color: "#334155", lineHeight: 1.7 }}>
          <h3 style={{ margin: "0 0 6px", color: "#172554" }}>Case summary</h3>
          <div>State: {(options.states.find((s) => String(s.code) === String(lastPayload.state_code)) || {}).label}</div>
          <div>District: {(options.districts.find((d) => d.code === lastPayload.dist_code) || {}).label}</div>
          <div>Case type: {titleCase(lastPayload.type_name_label)}</div>
          <div>Filing month: {MONTHS[(lastPayload.filing_month || 1) - 1]}</div>
          <div>Nature of case: {lastPayload.is_criminal === null || lastPayload.is_criminal === undefined ? "Not provided" : lastPayload.is_criminal === 1 ? "Criminal" : "Civil / other"}</div>
          <div>Sections charged: {lastPayload.number_sections_ipc ?? "Not provided"}</div>
          <div>Offence type: {lastPayload.offence_type ? titleCase(lastPayload.offence_type) : "Not provided"}</div>
          <div>Report date: {new Date().toLocaleDateString()}</div>
          <p style={{ marginTop: "10px" }}>
            Estimates from historical eCourts data (filings 2014-2017, outcomes to March 2020). The risk score is a
            relative model score, not a probability. This is not legal advice.
          </p>
        </div>
      )}

      <div style={styles.disclaimer}>
        <b>⚖ Judicial Case Delay Predictor</b>
        <br />
        The estimated chance of delay is calibrated on 2017 filings and describes historical patterns. Predictions come from
        2014-2017 filings and are estimates, not legal advice or guaranteed outcomes.
      </div>
    </div>
  );
}

const styles = {
  page: { width: "100%" },
  pageHeading: { marginBottom: "22px" },
  heading: { margin: 0, fontSize: "26px", color: "#172554" },
  headingText: { margin: "5px 0 0", color: "#64748b", fontSize: "14px" },
  layout: { display: "grid", gridTemplateColumns: "1fr 1.15fr", gap: "24px" },
  card: { background: "#ffffff", borderRadius: "18px", padding: "25px",
          boxShadow: "0 8px 30px rgba(15, 23, 42, 0.08)", border: "1px solid #e2e8f0" },
  cardHeader: { display: "flex", alignItems: "center", gap: "13px", marginBottom: "24px" },
  resultHeader: { display: "flex", alignItems: "center", gap: "13px", marginBottom: "20px" },
  cardIcon: { fontSize: "30px" },
  resultIcon: { fontSize: "30px" },
  cardTitle: { margin: 0, color: "#172554", fontSize: "21px" },
  cardSubtitle: { margin: "4px 0 0", color: "#64748b", fontSize: "13px" },
  grid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: "18px" },
  field: { display: "flex", flexDirection: "column", gap: "7px" },
  label: { fontSize: "13px", fontWeight: "700", color: "#334155" },
  input: { width: "100%", boxSizing: "border-box", padding: "13px", borderRadius: "10px",
           border: "1px solid #cbd5e1", background: "#f8fafc", fontSize: "14px",
           color: "#1e293b", outline: "none" },
  infoBox: { marginTop: "22px", padding: "15px", borderRadius: "12px",
             background: "#eff6ff", border: "1px solid #dbeafe" },
  infoTitle: { fontWeight: "700", color: "#1e40af", fontSize: "13px" },
  infoText: { margin: "6px 0 0", color: "#475569", fontSize: "12px", lineHeight: "1.5" },
  predictButton: { width: "100%", marginTop: "20px", padding: "15px", border: "none",
                   borderRadius: "11px", background: "linear-gradient(135deg, #172554, #2563eb)",
                   color: "white", fontSize: "16px", fontWeight: "700", cursor: "pointer",
                   boxShadow: "0 7px 18px rgba(37, 99, 235, 0.25)" },
  error: { marginTop: "15px", padding: "12px", borderRadius: "10px", background: "#fef2f2",
           color: "#b91c1c", fontSize: "13px" },
  emptyResult: { minHeight: "390px", display: "flex", flexDirection: "column",
                 justifyContent: "center", alignItems: "center", textAlign: "center", padding: "20px" },
  emptyIcon: { fontSize: "55px", marginBottom: "15px" },
  emptyTitle: { margin: 0, fontSize: "22px", color: "#172554" },
  emptyText: { maxWidth: "360px", color: "#64748b", fontSize: "14px", lineHeight: "1.6" },
  resultGrid: { display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: "12px" },
  resultBox: { padding: "18px", borderRadius: "14px", minHeight: "125px" },
  resultLabel: { fontSize: "12px", fontWeight: "700", color: "#64748b", marginBottom: "12px" },
  resultValue: { fontSize: "20px", fontWeight: "800", lineHeight: "1.2" },
  durationValue: { fontSize: "22px", fontWeight: "800" },
  resultSmall: { marginTop: "9px", color: "#64748b", fontSize: "12px", lineHeight: "1.4" },
  explanationCard: { marginTop: "18px", padding: "19px", borderRadius: "14px",
                     border: "1px solid #e2e8f0", background: "#ffffff" },
  explanationHeader: { fontSize: "19px", fontWeight: "800", color: "#172554" },
  explanationIntro: { fontSize: "13px", color: "#64748b" },
  factorRow: { display: "grid", gridTemplateColumns: "1.4fr 1fr 60px", alignItems: "center",
               gap: "10px", padding: "7px 0", fontSize: "13px", color: "#334155" },
  factorText: { lineHeight: "1.3" },
  barTrack: { height: "9px", background: "#e2e8f0", borderRadius: "6px", overflow: "hidden" },
  barFill: { height: "100%", borderRadius: "6px" },
  factorEffect: { textAlign: "right", fontVariantNumeric: "tabular-nums", color: "#475569" },
  disclaimer: { marginTop: "22px", padding: "16px", textAlign: "center", color: "#64748b",
                fontSize: "12px", lineHeight: "1.6" },
};

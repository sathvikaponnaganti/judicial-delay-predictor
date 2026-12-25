import { useState, useEffect } from "react";
import axios from "axios";
import {
  BarChart, Bar, LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from "recharts";

const API_BASE = "http://127.0.0.1:5000";
const pct = (v) => `${(v * 100).toFixed(0)}%`;
const LINE_COLORS = { "Andhra Pradesh": "#2563eb", Karnataka: "#059669", Telangana: "#dc2626" };

function DistrictTip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const d = payload[0].payload;
  return (
    <div style={styles.tip}>
      <b>{d.district}</b>
      <div>{pct(d.delayed)} ran beyond 24 months or stayed unresolved</div>
      <div>{d.cases.toLocaleString()} cases</div>
    </div>
  );
}

export default function BacklogView() {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    axios.get(`${API_BASE}/api/backlog`)
      .then((res) => setData(res.data))
      .catch((err) => setError("Could not load backlog data: " + err.message));
  }, []);

  if (error) return <div style={styles.error}>⚠️ {error}</div>;
  if (!data) {
    return (
      <div style={styles.loading}>
        <div style={styles.loadingIcon}>📊</div>
        Loading backlog dashboard...
      </div>
    );
  }

  const states = data.by_state.map((s) => ({
    state: s.state_label,
    delayed: Number(s.delayed_share || 0),
    pending: Number(s.pending_share || 0),
    cases: Number(s.case_count || 0),
  }));
  const totalCases = states.reduce((a, s) => a + s.cases, 0);
  const overallDelayed = totalCases
    ? states.reduce((a, s) => a + s.delayed * s.cases, 0) / totalCases
    : 0;

  const topDistricts = data.by_district
    .filter((d) => d.delayed_share !== null && d.delayed_share !== undefined)
    .sort((a, b) => b.delayed_share - a.delayed_share)
    .slice(0, 15)
    .map((d) => ({ district: d.district_label, delayed: Number(d.delayed_share), cases: Number(d.case_count) }));

  const years = [...new Set(data.trend.map((t) => t.year))].sort();
  const trendRows = years.map((y) => {
    const row = { year: String(y) };
    data.trend.filter((t) => t.year === y).forEach((t) => { row[t.state_label] = t.delayed_share; });
    return row;
  });
  const stateNames = states.map((s) => s.state);

  return (
    <div style={styles.page}>
      <div style={styles.headingRow}>
        <div>
          <h2 style={styles.title}>📊 Backlog Dashboard</h2>
          <p style={styles.subtitle}>
            How often cases run beyond two years, by state, year and district.
          </p>
        </div>
        <div style={styles.dataBadge}>📁 eCourts filings 2014-2017</div>
      </div>

      <div style={styles.kpiGrid}>
        <div style={{ ...styles.kpi, background: "#eff6ff" }}>
          <div style={styles.kpiIcon}>📁</div>
          <div>
            <div style={styles.kpiLabel}>Cases analysed</div>
            <div style={styles.kpiValue}>{totalCases.toLocaleString()}</div>
            <div style={styles.kpiSmall}>Filed 2014-2017</div>
          </div>
        </div>
        <div style={{ ...styles.kpi, background: "#f0fdf4" }}>
          <div style={styles.kpiIcon}>⚖️</div>
          <div>
            <div style={styles.kpiLabel}>States covered</div>
            <div style={styles.kpiValue}>{states.length}</div>
            <div style={styles.kpiSmall}>In current dataset</div>
          </div>
        </div>
        <div style={{ ...styles.kpi, background: "#fef2f2" }}>
          <div style={styles.kpiIcon}>⏱️</div>
          <div>
            <div style={styles.kpiLabel}>Beyond 24 months</div>
            <div style={styles.kpiValue}>{pct(overallDelayed)}</div>
            <div style={styles.kpiSmall}>or still unresolved</div>
          </div>
        </div>
        <div style={{ ...styles.kpi, background: "#fff7ed" }}>
          <div style={styles.kpiIcon}>🏛️</div>
          <div>
            <div style={styles.kpiLabel}>Districts covered</div>
            <div style={styles.kpiValue}>{data.by_district.length}</div>
            <div style={styles.kpiSmall}>With 2,000+ cases</div>
          </div>
        </div>
      </div>

      <section style={styles.chartCard}>
        <h3 style={styles.chartTitle}>📍 Delayed and unresolved share by state</h3>
        <p style={styles.chartSubtitle}>
          Delayed means resolved after 24 months or still unresolved when the data ends (March 2020)
        </p>
        <ResponsiveContainer width="100%" height={310}>
          <BarChart data={states} margin={{ top: 20, right: 20, left: 10, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="state" tick={{ fill: "#475569", fontSize: 12 }} />
            <YAxis tickFormatter={pct} tick={{ fill: "#475569", fontSize: 12 }} />
            <Tooltip formatter={(v) => pct(v)} />
            <Legend />
            <Bar dataKey="delayed" name="Delayed (24+ months or unresolved)" fill="#dc2626" radius={[7, 7, 0, 0]} />
            <Bar dataKey="pending" name="No decision recorded" fill="#2563eb" radius={[7, 7, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </section>

      <section style={styles.chartCard}>
        <h3 style={styles.chartTitle}>📈 Delayed share by filing year</h3>
        <p style={styles.chartSubtitle}>
          Every case here had at least 24 months of follow-up, so the years can be compared fairly
        </p>
        <ResponsiveContainer width="100%" height={300}>
          <LineChart data={trendRows} margin={{ top: 20, right: 20, left: 10, bottom: 10 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis dataKey="year" tick={{ fill: "#475569", fontSize: 12 }} />
            <YAxis tickFormatter={pct} domain={[0, 1]} tick={{ fill: "#475569", fontSize: 12 }} />
            <Tooltip formatter={(v) => pct(v)} />
            <Legend />
            {stateNames.map((n) => (
              <Line key={n} type="monotone" dataKey={n} stroke={LINE_COLORS[n] || "#7c3aed"} strokeWidth={2.5} dot={{ r: 4 }} />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </section>

      <section style={styles.chartCard}>
        <h3 style={styles.chartTitle}>🏛️ Districts with the highest delayed share</h3>
        <p style={styles.chartSubtitle}>Top 15 districts by share of cases beyond 24 months or unresolved</p>
        <ResponsiveContainer width="100%" height={500}>
          <BarChart data={topDistricts} layout="vertical" margin={{ top: 10, right: 30, left: 80, bottom: 20 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
            <XAxis type="number" domain={[0, 1]} tickFormatter={pct} tick={{ fill: "#475569", fontSize: 12 }} />
            <YAxis type="category" dataKey="district" interval={0} width={130} tick={{ fill: "#334155", fontSize: 11 }} />
            <Tooltip content={<DistrictTip />} />
            <Bar dataKey="delayed" name="Delayed share" fill="#7c3aed" radius={[0, 7, 7, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </section>

      <div style={styles.note}>
        <b>ℹ️ How to read this</b>
        <br />
        The data covers cases filed in 2014-2017 and tracked until March 2020. Cases with no recorded decision are
        counted as unresolved. Because the data ends in 2020, these figures describe that period, not today.
      </div>
    </div>
  );
}

const styles = {
  page: { width: "100%" },
  headingRow: { display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "24px", gap: "20px" },
  title: { margin: 0, fontSize: "27px", color: "#172554" },
  subtitle: { margin: "6px 0 0", color: "#64748b", fontSize: "14px" },
  dataBadge: { padding: "11px 15px", borderRadius: "10px", background: "#ffffff", border: "1px solid #e2e8f0",
               color: "#475569", fontSize: "12px", fontWeight: "600", whiteSpace: "nowrap" },
  kpiGrid: { display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: "15px", marginBottom: "22px" },
  kpi: { padding: "19px", borderRadius: "15px", display: "flex", gap: "13px", alignItems: "center", border: "1px solid #e2e8f0" },
  kpiIcon: { fontSize: "28px" },
  kpiLabel: { fontSize: "11px", color: "#64748b", fontWeight: "700" },
  kpiValue: { marginTop: "4px", fontSize: "24px", fontWeight: "800", color: "#172554" },
  kpiSmall: { marginTop: "3px", color: "#64748b", fontSize: "10px" },
  chartCard: { background: "#ffffff", borderRadius: "17px", padding: "23px", marginBottom: "22px",
               border: "1px solid #e2e8f0", boxShadow: "0 6px 25px rgba(15,23,42,0.06)" },
  chartTitle: { margin: 0, fontSize: "19px", color: "#172554" },
  chartSubtitle: { margin: "5px 0 10px", fontSize: "12px", color: "#64748b" },
  loading: { minHeight: "400px", display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", color: "#64748b" },
  loadingIcon: { fontSize: "45px", marginBottom: "15px" },
  error: { padding: "18px", borderRadius: "12px", background: "#fef2f2", color: "#b91c1c" },
  note: { padding: "17px", background: "#f8fafc", borderRadius: "12px", border: "1px solid #e2e8f0",
          color: "#64748b", fontSize: "12px", lineHeight: "1.6", marginBottom: "20px" },
  tip: { background: "#fff", border: "1px solid #cbd5e1", borderRadius: "8px", padding: "10px 12px",
         fontSize: "12px", color: "#334155", lineHeight: "1.5" },
};

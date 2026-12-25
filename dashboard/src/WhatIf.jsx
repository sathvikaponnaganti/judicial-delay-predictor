import { useEffect, useState } from "react";
import axios from "axios";
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Cell, CartesianGrid } from "recharts";

const API_BASE = "http://127.0.0.1:5000";
const pct = (v) => `${Math.round(v * 100)}%`;

function RiskChart({ title, note, rows }) {
  return (
    <div style={styles.chartCard}>
      <div style={styles.chartTitle}>{title}</div>
      <div style={styles.chartNote}>{note}</div>
      <ResponsiveContainer width="100%" height={Math.max(170, rows.length * 26)}>
        <BarChart data={rows} layout="vertical" margin={{ left: 8, right: 28 }}>
          <CartesianGrid strokeDasharray="3 3" horizontal={false} />
          <XAxis type="number" domain={[0, 1]} tickFormatter={pct} fontSize={11} />
          <YAxis type="category" dataKey="name" interval={0} width={130} fontSize={11} />
          <Tooltip formatter={(v) => pct(v)} />
          <Bar dataKey="risk" name="Delay risk score" radius={[0, 4, 4, 0]}>
            {rows.map((r, i) => (
              <Cell key={i} fill={r.selected ? "#dc2626" : "#3b6ea5"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default function WhatIf({ payload }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    setData(null);
    setErr(null);
    axios.post(`${API_BASE}/api/whatif`, payload)
      .then((r) => setData(r.data))
      .catch((e) => setErr(e.response?.data?.error || e.message));
  }, [payload]);

  if (err) return <div style={styles.box}>Could not load comparisons: {err}</div>;
  if (!data) return <div style={styles.box}>Loading comparisons...</div>;

  return (
    <div style={styles.wrap}>
      <h3 style={styles.title}>🔍 What-if explorer</h3>
      <p style={styles.sub}>
        The same case, with one thing changed at a time. The red bar is your case. These are model scores
        that reflect historical patterns. A case must be filed in the court that has jurisdiction over it.
      </p>
      <div style={styles.grid}>
        <RiskChart title="Across districts" note="Same case type and severity, different district"
                   rows={data.districts} />
        <RiskChart title="Across common case types" note="Same district and severity, different case type"
                   rows={data.case_types} />
        <RiskChart title="Across severity" note="Same district and case type, different severity inputs"
                   rows={data.severity} />
      </div>
    </div>
  );
}

const styles = {
  wrap: { marginTop: "24px", background: "#ffffff", borderRadius: "18px", padding: "25px",
          boxShadow: "0 8px 30px rgba(15, 23, 42, 0.08)", border: "1px solid #e2e8f0" },
  title: { margin: 0, color: "#172554", fontSize: "21px" },
  sub: { margin: "6px 0 16px", color: "#64748b", fontSize: "13px", lineHeight: "1.5" },
  grid: { display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))", gap: "18px" },
  chartCard: { border: "1px solid #e2e8f0", borderRadius: "14px", padding: "14px", background: "#fafbfd" },
  chartTitle: { fontWeight: "800", color: "#172554", fontSize: "15px" },
  chartNote: { color: "#64748b", fontSize: "12px", marginBottom: "6px" },
  box: { marginTop: "24px", padding: "16px", color: "#64748b", fontSize: "13px" },
};

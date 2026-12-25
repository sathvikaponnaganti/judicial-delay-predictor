import { useEffect, useState } from "react";
import axios from "axios";

const API_BASE = "http://127.0.0.1:5000";
const pct = (v) => `${Math.round(v * 100)}%`;

export default function SimilarCases({ payload }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);

  useEffect(() => {
    setD(null);
    setErr(null);
    axios.post(`${API_BASE}/api/similar`, payload)
      .then((r) => setD(r.data))
      .catch((e) => setErr(e.response?.data?.error || e.message));
  }, [payload]);

  if (err) return <div style={styles.box}>Could not load similar cases: {err}</div>;
  if (!d) return <div style={styles.box}>Loading similar cases...</div>;
  if (!d.level) return <div style={styles.box}>{d.message}</div>;

  const segs = [
    { label: "Within 6 months", v: d.within_6, color: "#059669" },
    { label: "6-12 months", v: d.within_12 - d.within_6, color: "#65a30d" },
    { label: "12-24 months", v: d.within_24 - d.within_12, color: "#d97706" },
    { label: "Beyond 24 months or unresolved", v: d.beyond_24, color: "#dc2626" },
  ];

  return (
    <div style={styles.wrap}>
      <h3 style={styles.title}>📚 Cases like yours</h3>
      <p style={styles.sub}>
        Real outcomes of <b>{d.n.toLocaleString()}</b> cases: <b>{d.scope}</b> ({d.period}).
        {d.level !== "district_type" &&
          " There were too few cases for this exact district and case type, so a broader group is shown."}
      </p>
      <div style={styles.bar}>
        {segs.map((s) => (
          <div key={s.label}
               style={{ width: `${s.v * 100}%`, background: s.color, ...styles.seg }}
               title={`${s.label}: ${pct(s.v)}`}>
            {s.v >= 0.07 ? pct(s.v) : ""}
          </div>
        ))}
      </div>
      <div style={styles.legend}>
        {segs.map((s) => (
          <div key={s.label} style={styles.legendItem}>
            <span style={{ ...styles.dot, background: s.color }} />
            {s.label}: <b>{pct(s.v)}</b>
          </div>
        ))}
      </div>
    </div>
  );
}

const styles = {
  wrap: { marginTop: "24px", background: "#ffffff", borderRadius: "18px", padding: "25px",
          boxShadow: "0 8px 30px rgba(15, 23, 42, 0.08)", border: "1px solid #e2e8f0" },
  title: { margin: 0, color: "#172554", fontSize: "21px" },
  sub: { margin: "6px 0 16px", color: "#64748b", fontSize: "13px", lineHeight: "1.5" },
  bar: { display: "flex", height: "34px", borderRadius: "10px", overflow: "hidden", background: "#e2e8f0" },
  seg: { color: "#fff", fontSize: "12px", fontWeight: "700", display: "flex",
         alignItems: "center", justifyContent: "center" },
  legend: { display: "flex", flexWrap: "wrap", gap: "14px", marginTop: "12px" },
  legendItem: { fontSize: "13px", color: "#334155", display: "flex", alignItems: "center", gap: "6px" },
  dot: { width: "10px", height: "10px", borderRadius: "50%", display: "inline-block" },
  box: { marginTop: "24px", padding: "16px", color: "#64748b", fontSize: "13px" },
};

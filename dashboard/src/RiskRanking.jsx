import { useEffect, useState } from "react";
import axios from "axios";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Cell } from "recharts";

const API_BASE = "http://127.0.0.1:5000";
const pct = (v) => `${Math.round(v * 100)}%`;

export default function RiskRanking() {
  const [d, setD] = useState(null);

  useEffect(() => {
    axios.get(`${API_BASE}/api/lift`).then((r) => setD(r.data)).catch(() => setD(false));
  }, []);

  if (!d) return null;
  const rows = d.deciles.map((r) => ({ group: String(r.decile), rate: r.delayed_rate }));
  const top = d.deciles[d.deciles.length - 1].delayed_rate;
  const bottom = d.deciles[0].delayed_rate;

  return (
    <section style={styles.card}>
      <h3 style={styles.h3}>Does the risk score rank cases well?</h3>
      <p style={styles.text}>
        Test cases were sorted by risk score into ten equal groups. In the highest-risk group (10),{" "}
        <b>{pct(top)}</b> of cases were delayed. In the lowest-risk group (1), only <b>{pct(bottom)}</b> were.
        The average is {pct(d.base_rate)}.
      </p>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={rows} margin={{ top: 10, right: 20, left: 0, bottom: 20 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
          <XAxis dataKey="group" label={{ value: "Risk group (1 = lowest, 10 = highest)", position: "insideBottom", offset: -10, fontSize: 11 }} tick={{ fontSize: 11 }} />
          <YAxis tickFormatter={pct} domain={[0, 1]} tick={{ fontSize: 11 }} />
          <Tooltip formatter={(v) => pct(v)} />
          <ReferenceLine y={d.base_rate} stroke="#475569" strokeDasharray="4 4"
                         label={{ value: `Average ${pct(d.base_rate)}`, position: "insideTopLeft", fontSize: 11, fill: "#475569" }} />
          <Bar dataKey="rate" name="Share delayed" radius={[5, 5, 0, 0]}>
            {rows.map((r, i) => (<Cell key={i} fill={r.rate > d.base_rate ? "#dc2626" : "#2563eb"} />))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <p style={styles.note}>{d.note}</p>
    </section>
  );
}

const styles = {
  card: { background: "#ffffff", borderRadius: "17px", padding: "23px", marginBottom: "22px",
          border: "1px solid #e2e8f0", boxShadow: "0 6px 25px rgba(15,23,42,0.06)" },
  h3: { margin: "0 0 10px", fontSize: "19px", color: "#172554" },
  text: { margin: "0 0 10px", color: "#334155", fontSize: "13px", lineHeight: "1.6" },
  note: { margin: "8px 0 0", color: "#64748b", fontSize: "12px" },
};

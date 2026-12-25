import { useState } from "react";
import PredictionForm from "./PredictionForm";
import BacklogView from "./BacklogView";
import ModelFairness from "./ModelFairness";

const TABS = [
  { id: "predict", label: "🔮 \u00a0 Predict Case" },
  { id: "backlog", label: "📊 \u00a0 Backlog Dashboard" },
  { id: "model", label: "🧪 \u00a0 Model and Fairness" },
];

function App() {
  const [tab, setTab] = useState("predict");

  return (
    <div style={styles.app}>
      <aside style={styles.sidebar}>
        <div style={styles.brand}>
          <div style={styles.logo}>⚖️</div>
          <h1 style={styles.brandTitle}>Judicial Case<br />Predictor</h1>
          <p style={styles.subtitle}>AI-Powered Delay &<br />Duration Prediction</p>
        </div>

        {TABS.map((t) => (
          <button key={t.id} onClick={() => setTab(t.id)}
                  style={{ ...styles.button, ...(tab === t.id ? styles.active : {}) }}>
            {t.label}
          </button>
        ))}
      </aside>

      <div style={styles.main}>
        <header style={styles.header}>
          <h1>Judicial Case Delay Predictor</h1>
          <p>AI-powered prediction of case delay, estimated duration and backlog analysis</p>
        </header>

        <main style={styles.content}>
          {tab === "predict" && <PredictionForm />}
          {tab === "backlog" && <BacklogView />}
          {tab === "model" && <ModelFairness />}
        </main>
      </div>
    </div>
  );
}

const styles = {
  app: { minHeight: "100vh", display: "flex", background: "#f1f5f9", fontFamily: "Arial, sans-serif" },
  sidebar: { width: "235px", minHeight: "100vh", background: "#13264b", padding: "30px 15px", boxSizing: "border-box" },
  brand: { textAlign: "center", color: "white", marginBottom: "35px" },
  logo: { fontSize: "45px" },
  brandTitle: { margin: "8px 0", fontSize: "22px" },
  subtitle: { fontSize: "12px", color: "#cbd5e1", lineHeight: "1.5" },
  button: { width: "100%", padding: "15px", marginBottom: "10px", border: "none", borderRadius: "10px",
            background: "transparent", color: "white", fontSize: "14px", fontWeight: "600",
            textAlign: "left", cursor: "pointer" },
  active: { background: "white", color: "#172554" },
  main: { flex: 1, minWidth: 0 },
  header: { background: "white", padding: "25px 35px", borderBottom: "1px solid #e2e8f0" },
  content: { padding: "30px" },
};

export default App;

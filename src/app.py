import os, json, math
import numpy as np
import pandas as pd
import joblib
import shap
from flask import Flask, request, jsonify
from flask_cors import CORS

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PORT = 5000

app = Flask(__name__)
CORS(app)

print("Loading models...")
clf = joblib.load(os.path.join(HERE, "clf_cal.joblib"))
iso = joblib.load(os.path.join(HERE, "iso_cal.joblib"))
reg = joblib.load(os.path.join(HERE, "reg_final.joblib"))
enc = joblib.load(os.path.join(HERE, "enc_final.joblib"))
MAPS = enc["maps"]
FEATURES = enc["features"]
CAT = set(enc["cat"])
LOG_TARGET = bool(enc.get("log_target", False))
explainer = shap.TreeExplainer(clf)
DISTRICT_SET = set(str(x) for x in MAPS["district_label"])

reg_info = json.load(open(os.path.join(DATA, "final_regression_results.json")))
MAE = reg_info["log_target" if LOG_TARGET else "raw_target"]["mae"]

STATE_LABELS = {2: "Andhra Pradesh", 3: "Karnataka", 29: "Telangana"}
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
LABELS = {"state_code": "State", "district_label": "District", "type_label": "Case type",
          "filing_month": "Filing month", "filing_is_monsoon": "Monsoon-season filing",
          "is_criminal": "Nature of case", "number_sections_ipc": "Sections charged",
          "non_bailable": "Non-bailable offence", "acts_missing": "Legal details not provided"}


def num(x, nd=3):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if (math.isnan(x) or math.isinf(x)) else round(x, nd)


def pretty_district(name):
    name = str(name)
    return "District " + name[4:] if name.startswith("code") else name.title()


dist = pd.read_csv(os.path.join(DATA, "backlog_district.csv"))
dist["display"] = dist["district_name"].map(pretty_district)
dist = dist[dist["cases"] >= 2000].copy()
sy = pd.read_csv(os.path.join(DATA, "backlog_state_year.csv"))
OUT_DT = pd.read_csv(os.path.join(DATA, "outcomes_district_type.csv"))
OUT_ST = pd.read_csv(os.path.join(DATA, "outcomes_state_type.csv"))
OUT_D = pd.read_csv(os.path.join(DATA, "outcomes_district.csv"))
MIN_SIMILAR = 30

tk = pd.read_csv(os.path.join(DATA, "type_name_key.csv"))
tk = tk[tk["year"].between(2014, 2017)].copy()
tk["label"] = tk["type_name_s"].astype(str).str.strip().str.lower()
KNOWN_TYPES = set(str(x) for x in MAPS["type_label"])
cnt = tk[tk["label"].isin(KNOWN_TYPES)].groupby("label")["count"].sum().sort_values(ascending=False)
CASE_TYPES = [t for t in cnt.index if t not in ("unknown", "nan", "")][:80]


def encode(vals):
    cols = {}
    for f in FEATURES:
        if f in CAT:
            cols[f] = [int(pd.Categorical([str(vals[f])], categories=MAPS[f]).codes[0])]
        else:
            cols[f] = [vals[f]]
    return pd.DataFrame(cols)


def show(f, v):
    if f == "state_code":
        return STATE_LABELS.get(int(v), str(v))
    if f == "district_label":
        return pretty_district(str(v).split("_", 1)[-1])
    if f == "type_label":
        return str(v).title()
    if f == "filing_month":
        return MONTHS[int(v) - 1]
    if f == "is_criminal":
        return "Criminal" if int(v) == 1 else "Civil / other"
    if f in ("filing_is_monsoon", "non_bailable", "acts_missing"):
        return "Yes" if int(v) == 1 else "No"
    return str(v)


def parse_severity(p):
    nature = p.get("is_criminal")
    if nature in (None, ""):
        return 0, 0, 0, 1
    is_crim = 1 if int(nature) == 1 else 0
    secs = p.get("number_sections_ipc")
    secs = 0 if secs in (None, "") else max(0, min(int(secs), 40))
    offence = str(p.get("offence_type") or "").lower()
    nonbail = 1 if offence.startswith("non") else 0
    return is_crim, secs, nonbail, 0


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "features": FEATURES})


@app.route("/api/districts")
def districts():
    sc = request.args.get("state_code", type=int)
    d = dist[dist.state_code == sc] if sc is not None else dist.iloc[0:0]
    items = sorted(({"code": r.district_label, "label": r.display} for r in d.itertuples()),
                   key=lambda x: x["label"])
    return jsonify({"states": [{"code": k, "label": v} for k, v in STATE_LABELS.items()],
                    "districts": items, "case_types": CASE_TYPES})


@app.route("/api/predict", methods=["POST"])
def predict():
    p = request.get_json(silent=True) or {}
    try:
        state = int(p.get("state_code"))
        month = int(p.get("filing_month", 1))
        is_crim, secs, nonbail, missing = parse_severity(p)
    except (TypeError, ValueError):
        return jsonify({"error": "Some inputs are not valid numbers."}), 400
    district = str(p.get("dist_code", "")).strip()
    ctype = str(p.get("type_name_label", "")).strip().lower()
    if state not in STATE_LABELS:
        return jsonify({"error": "Please select a state."}), 400
    if not district.startswith(str(state) + "_") or district not in DISTRICT_SET:
        return jsonify({"error": "Please select a district of the chosen state."}), 400
    if ctype not in KNOWN_TYPES and ctype != "unknown":
        return jsonify({"error": "Please select a case type."}), 400
    if not 1 <= month <= 12:
        return jsonify({"error": "Filing month must be between 1 and 12."}), 400

    vals = {"state_code": state, "district_label": district, "type_label": ctype,
            "filing_month": month, "filing_is_monsoon": 1 if month in (6, 7, 8, 9) else 0,
            "is_criminal": is_crim, "number_sections_ipc": secs,
            "non_bailable": nonbail, "acts_missing": missing}
    X = encode(vals)

    raw_score = float(clf.predict_proba(X)[0, 1])
    risk = float(iso.predict([raw_score])[0])
    raw = float(reg.predict(X)[0])
    dur = float(np.expm1(raw)) if LOG_TARGET else raw
    dur = min(max(dur, 0.0), 24.0)
    lo, hi = max(0.0, dur - MAE), min(24.0, dur + MAE)

    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        contrib = np.asarray(sv[1])[0]
    else:
        sv = np.asarray(sv)
        contrib = sv[0, :, 1] if sv.ndim == 3 else sv[0]
    factors = []
    for i in np.argsort(-np.abs(contrib))[:4]:
        c = float(contrib[i])
        if abs(c) < 0.005:
            continue
        f = FEATURES[int(i)]
        value = "Not provided" if (f == "is_criminal" and missing) else show(f, vals[f])
        factors.append({"feature": LABELS.get(f, f), "value": value,
                        "effect": round(c, 3), "direction": "raises" if c > 0 else "lowers"})

    s = sy[sy.state_code == state]
    state_share = float(s["delayed"].sum() / s["cases"].sum()) if len(s) else None
    ctx = {"state_name": STATE_LABELS[state], "state_delayed_share": num(state_share, 4)}
    d = dist[dist.district_label == district]
    if len(d):
        r = d.iloc[0]
        ctx.update({"district_name": r["display"], "district_delayed_share": num(r["delayed_share"], 4),
                    "district_mean_resolved_months": num(r["mean_resolved_months"], 2),
                    "district_cases": int(r["cases"])})

    lines = []
    for f in factors:
        lines.append("- " + f["feature"] + " (" + f["value"] + ") " + f["direction"]
                     + " the delay risk score (" + format(f["effect"], "+.3f") + ")")
    text = ("Delay risk score: " + format(risk, ".0%") + ". It is calibrated on 2017 filings: of cases scored like this one, about this share were delayed.\n\nMain factors:\n" + "\n".join(lines))
    if ctx["state_delayed_share"] is not None:
        text += ("\n\nIn the data, " + format(ctx["state_delayed_share"], ".0%") + " of "
                 + ctx["state_name"] + " cases filed in 2014-2017 ran beyond 24 months or were still unresolved.")

    return jsonify({
        "delay_probability": round(risk, 3),
        "risk_score": round(risk, 3),
        "is_likely_delayed": bool(risk >= 0.5),
        "ontime_duration_months": round(dur, 1),
        "ontime_duration_range": [round(lo, 1), round(hi, 1)],
        "predicted_duration_months": round(dur, 1),
        "predicted_duration_years": round(dur / 12, 2),
        "factors": factors,
        "context": ctx,
        "explanation": text,
    })


def encode_many(rows):
    cols = {}
    for f in FEATURES:
        if f in CAT:
            cols[f] = pd.Categorical([str(r[f]) for r in rows], categories=MAPS[f]).codes.astype("int32")
        else:
            cols[f] = [r[f] for r in rows]
    return pd.DataFrame(cols)


@app.route("/api/whatif", methods=["POST"])
def whatif():
    p = request.get_json(silent=True) or {}
    try:
        state = int(p.get("state_code"))
        month = int(p.get("filing_month", 1))
        is_crim, secs, nonbail, missing = parse_severity(p)
    except (TypeError, ValueError):
        return jsonify({"error": "Some inputs are not valid numbers."}), 400
    district = str(p.get("dist_code", "")).strip()
    ctype = str(p.get("type_name_label", "")).strip().lower()
    if state not in STATE_LABELS or district not in DISTRICT_SET or not (ctype in KNOWN_TYPES or ctype == "unknown"):
        return jsonify({"error": "Please complete the case details first."}), 400
    base = {"state_code": state, "district_label": district, "type_label": ctype,
            "filing_month": month, "filing_is_monsoon": 1 if month in (6, 7, 8, 9) else 0,
            "is_criminal": is_crim, "number_sections_ipc": secs,
            "non_bailable": nonbail, "acts_missing": missing}

    def score(variants):
        rows = [dict(base, **v) for v in variants]
        return iso.predict(clf.predict_proba(encode_many(rows))[:, 1])

    d = dist[dist.state_code == state]
    ds = score([{"district_label": r.district_label} for r in d.itertuples()]) if len(d) else []
    districts = sorted(({"name": r.display, "risk": round(float(x), 3), "selected": r.district_label == district}
                        for r, x in zip(d.itertuples(), ds)), key=lambda t: t["risk"])

    types = list(CASE_TYPES[:10])
    if ctype not in types and ctype != "unknown":
        types.append(ctype)
    ts = score([{"type_label": t} for t in types])
    case_types = sorted(({"name": t.title(), "risk": round(float(x), 3), "selected": t == ctype}
                         for t, x in zip(types, ts)), key=lambda t: t["risk"])

    s_ = secs if secs > 0 else 2
    scen = [("Not provided", dict(is_criminal=0, number_sections_ipc=0, non_bailable=0, acts_missing=1)),
            ("Civil / other", dict(is_criminal=0, number_sections_ipc=0, non_bailable=0, acts_missing=0)),
            ("Criminal, bailable", dict(is_criminal=1, number_sections_ipc=s_, non_bailable=0, acts_missing=0)),
            ("Criminal, non-bailable", dict(is_criminal=1, number_sections_ipc=s_, non_bailable=1, acts_missing=0))]
    idx = 0 if missing else (1 if not is_crim else (3 if nonbail else 2))
    ss = score([v for _, v in scen])
    severity = [{"name": n, "risk": round(float(x), 3), "selected": i == idx}
                for i, ((n, _), x) in enumerate(zip(scen, ss))]
    return jsonify({"districts": districts, "case_types": case_types, "severity": severity})


def lookup(df, **conds):
    m = pd.Series(True, index=df.index)
    for k, v in conds.items():
        m = m & (df[k] == v)
    r = df[m]
    return r.iloc[0] if len(r) else None


@app.route("/api/similar", methods=["POST"])
def similar():
    p = request.get_json(silent=True) or {}
    try:
        state = int(p.get("state_code"))
    except (TypeError, ValueError):
        return jsonify({"error": "Please complete the case details first."}), 400
    district = str(p.get("dist_code", "")).strip()
    ctype = str(p.get("type_name_label", "")).strip().lower()
    dname = pretty_district(district.split("_", 1)[-1])
    tries = []
    if ctype and ctype != "unknown":
        tries.append(("district_type", OUT_DT, {"district_label": district, "type_label": ctype},
                      dname + ", " + ctype.title() + " cases"))
        tries.append(("state_type", OUT_ST, {"state_code": state, "type_label": ctype},
                      STATE_LABELS.get(state, "State") + ", " + ctype.title() + " cases"))
    tries.append(("district", OUT_D, {"district_label": district}, "All cases in " + dname))
    for level, df, conds, scope in tries:
        r = lookup(df, **conds)
        if r is not None and int(r["n"]) >= MIN_SIMILAR:
            n = float(r["n"])
            return jsonify({"level": level, "scope": scope, "n": int(r["n"]),
                            "within_6": round(float(r["r6"]) / n, 4),
                            "within_12": round(float(r["r12"]) / n, 4),
                            "within_24": round(float(r["r24"]) / n, 4),
                            "beyond_24": round(float(r["delayed"]) / n, 4),
                            "period": "2014-2017 filings, outcomes tracked to March 2020"})
    return jsonify({"level": None, "message": "Not enough similar cases in the data."})


@app.route("/api/lift")
def lift():
    t = pd.read_csv(os.path.join(DATA, "lift_table.csv")).sort_values("decile")
    base = float((t["cases"] * t["delayed_rate"]).sum() / t["cases"].sum())
    rows = [{"decile": int(r.decile), "delayed_rate": round(float(r.delayed_rate), 4),
             "lift": round(float(r.lift), 2)} for r in t.itertuples()]
    return jsonify({"base_rate": round(base, 4), "deciles": rows,
                    "note": "Deployed model: trained on 2014-2016 filings, calibrated on half of 2017 and tested on the other half."})


@app.route("/api/backlog")
def backlog():
    by_state = []
    for sc, label in STATE_LABELS.items():
        s = sy[sy.state_code == sc]
        if s.empty:
            continue
        d = dist[dist.state_code == sc]
        rn = d["res_n"].sum()
        mean_res = float((d["mean_resolved_months"].fillna(0) * d["res_n"]).sum() / rn) if rn else None
        cases = int(s["cases"].sum())
        by_state.append({"state_code": sc, "state_label": label, "case_count": cases,
                         "pending_count": int(s["pending"].sum()),
                         "pending_share": num(s["pending"].sum() / cases, 4),
                         "delayed_share": num(s["delayed"].sum() / cases, 4),
                         "avg_duration_months": num(mean_res, 1)})
    by_district = [{"state_code": int(r.state_code), "dist_code": r.district_label,
                    "district_label": r.display, "case_count": int(r.cases),
                    "pending_share": num(r.pending_share, 4), "delayed_share": num(r.delayed_share, 4),
                    "avg_duration_months": num(r.mean_resolved_months, 1)} for r in dist.itertuples()]
    trend = [{"year": int(r.year), "state_label": STATE_LABELS.get(int(r.state_code)),
              "cases": int(r.cases), "pending_share": num(r.pending_share, 4),
              "delayed_share": num(r.delayed_share, 4)} for r in sy.itertuples()]
    return jsonify({"by_state": by_state, "by_district": by_district, "trend": trend})


@app.route("/api/model-info")
def model_info():
    rows = pd.read_csv(os.path.join(DATA, "final_classifier_results.csv")).to_dict("records")
    imp = pd.read_csv(os.path.join(DATA, "final_importance.csv"), index_col=0)
    importance = [{"feature": LABELS.get(i, i), "importance": num(v, 4)}
                  for i, v in imp["importance"].items()]
    return jsonify({"classifier": rows, "regression": reg_info, "importance": importance,
                    "protocol": {"train_years": "2014-2016", "test_year": 2017,
                                 "delay_threshold_months": 24,
                                 "label": "delayed = resolved after 24 months or still unresolved",
                                 "rows_per_year": 700000}})


if __name__ == "__main__":
    app.run(port=PORT, debug=False)

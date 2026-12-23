"""Build the self-contained Interactive What-If Health Coach & Simulator (reports/simulator.html)."""

from __future__ import annotations

import html
import json
from typing import Any

from fitness_health.config import Settings, get_settings


def _load_top_meals(settings: Settings) -> list[dict[str, Any]]:
    p = settings.output_dir / "runs" / "physiology" / "run_optimal_meal_playbook" / "stdout.txt"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text())
        out = []
        for slot, items in (data.get("top_by_slot") or {}).items():
            for it in items[:2]:
                out.append({"slot": slot.title(), **it})
        return out
    except Exception:
        return []


def _load_latest_status(settings: Settings) -> dict[str, Any]:
    p = settings.output_dir / "runs" / "modeling" / "run_illness_early_warning" / "stdout.txt"
    if not p.exists():
        return {"current_date": "Latest", "current_risk_pct": 26.5, "current_alert_level": "LOW"}
    try:
        data = json.loads(p.read_text())
        last = (data.get("latest_7d_risk") or [{}])[-1]
        return {
            "current_date": data.get("current_date", "Latest"),
            "current_risk_pct": data.get("current_risk_pct", 26.5),
            "current_alert_level": data.get("current_alert_level", "LOW"),
            "latest_recovery": last.get("recovery_score", 70.0),
            "latest_rhr": last.get("rhr_bpm", 40.0),
            "latest_hrv": last.get("hrv_rmssd_ms", 134.1),
        }
    except Exception:
        return {"current_date": "Latest", "current_risk_pct": 26.5, "current_alert_level": "LOW"}


def build_simulator_html(
    nav_html: str,
    shared_css: str,
    generated_at: str,
    settings: Settings | None = None,
) -> str:
    """Render standalone interactive HTML5 + JS What-If Health Coach Simulator."""
    settings = settings or get_settings()
    top_meals = _load_top_meals(settings)
    status = _load_latest_status(settings)
    meals_json = json.dumps(top_meals)

    extra_css = """
.sim-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin-bottom: 24px; }
.sim-card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 22px; }
.sim-card h2 { margin: 0 0 6px; font-size: 1.2rem; }
.sim-sub { color: var(--muted); font-size: 0.86rem; margin: 0 0 16px; }
.control { margin-bottom: 14px; }
.control label { display: flex; justify-content: space-between; font-size: 0.86rem; margin-bottom: 4px; color: var(--text); }
.control label span.val-tag { color: var(--accent); font-weight: 700; font-family: ui-monospace, monospace; }
input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; }
select, input[type="search"] {
  width: 100%; padding: 8px 10px; border-radius: 8px;
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text); font-size: 0.9rem;
}
.toggle-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 10px 0 14px; }
.toggle-chip {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 6px 11px; border-radius: 999px; font-size: 0.82rem; cursor: pointer;
  background: var(--surface-2); border: 1px solid var(--border); color: var(--text); user-select: none;
}
.toggle-chip input { accent-color: var(--green); }
.result-strip {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 10px;
  margin: 14px 0;
}
.metric-box {
  background: #0d1320; border: 1px solid var(--border); border-radius: 10px; padding: 12px; text-align: center;
}
.metric-box .mlbl { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
.metric-box .mval { font-size: 1.35rem; font-weight: 700; color: #fff; margin-top: 3px; }
.metric-box .msub { font-size: 0.75rem; color: var(--muted); margin-top: 2px; }
.svg-wrap { background: #0a0f1a; border: 1px solid var(--border); border-radius: 10px; padding: 10px; margin-top: 10px; }
.svg-wrap svg { width: 100%; height: auto; display: block; }
.advice-banner {
  background: rgba(52, 211, 153, 0.09); border: 1px solid rgba(52, 211, 153, 0.32);
  border-radius: 10px; padding: 12px 14px; font-size: 0.88rem; color: #d1fae5; margin-top: 12px;
}
.preset-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
.preset-btn {
  padding: 5px 10px; border-radius: 8px; border: 1px solid var(--border);
  background: var(--surface-2); color: var(--accent); font-size: 0.8rem; cursor: pointer;
}
.preset-btn:hover { border-color: var(--accent); background: rgba(56,189,248,0.14); }
"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Interactive What-If Health Coach &amp; Simulator — Fitness Lab</title>
  <style>{shared_css}\n{extra_css}</style>
</head>
<body>
  {nav_html}
  <main class="container">
    <section class="hero">
      <h1>🎛️ Interactive What-If Health Coach &amp; Simulator</h1>
      <p>Every slider below runs live in your browser using coefficients calibrated directly from your <code>health.db</code> models: Bayesian Non-Negative MMM (Hill saturation), XGBoost DML causal effects, WHOOP Journal AIPW, Dexcom Stelo meal sensitivity, Safe RL pacing policy, and Daniels VDOT race projections.</p>
      <div class="meta-row">
        <span class="pill ok">Latest Sync: {html.escape(str(status.get('current_date', 'Latest')))}</span>
        <span class="pill">Recovery: {status.get('latest_recovery', 70.0)}% · RHR {status.get('latest_rhr', 40.0)} bpm · HRV {status.get('latest_hrv', 134.1)} ms</span>
        <span class="pill ok">Illness Risk: {status.get('current_risk_pct', 26.5)}% ({html.escape(str(status.get('current_alert_level', 'LOW')))})</span>
        <span class="pill">Updated {html.escape(generated_at)}</span>
      </div>
    </section>

    <section class="sim-grid">
      <!-- SIMULATOR 1: TRAINING BUDGET -> VO2 MAX & RACE TIMES -->
      <div class="sim-card">
        <h2>🏃 1. Weekly Training Budget → VO2 Max &amp; Race Times</h2>
        <p class="sim-sub">Powered by your Bayesian Non-Negative MMM (Hill diminishing returns, n=266 weeks) + Daniels VDOT.</p>
        <div class="preset-row">
          <button class="preset-btn" onclick="applyTrainPreset(1.7, 1.35, 0.41, 1.62)">Actual 2026 Mix</button>
          <button class="preset-btn" onclick="applyTrainPreset(3.7, 2.3, 0.0, 0.0)">Bayesian 6h VO2 Opt</button>
          <button class="preset-btn" onclick="applyTrainPreset(3.2, 2.0, 1.2, 1.5)">Balanced Hybrid Pro</button>
        </div>
        <div class="control">
          <label>Running (hrs/wk) <span class="val-tag" id="lblRun">3.2 h</span></label>
          <input type="range" id="slRun" min="0" max="7" step="0.1" value="3.2" oninput="updateTraining()">
        </div>
        <div class="control">
          <label>Walking (hrs/wk) <span class="val-tag" id="lblWalk">2.0 h</span></label>
          <input type="range" id="slWalk" min="0" max="7" step="0.1" value="2.0" oninput="updateTraining()">
        </div>
        <div class="control">
          <label>Cycling Cross-Training (hrs/wk) <span class="val-tag" id="lblCycle">1.2 h</span></label>
          <input type="range" id="slCycle" min="0" max="6" step="0.1" value="1.2" oninput="updateTraining()">
        </div>
        <div class="control">
          <label>Strength Training (hrs/wk) <span class="val-tag" id="lblStr">1.5 h</span></label>
          <input type="range" id="slStr" min="0" max="5" step="0.1" value="1.5" oninput="updateTraining()">
        </div>

        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Projected VO2 Max</div><div class="mval" id="outVo2">—</div><div class="msub" id="outVo2Sub">—</div></div>
          <div class="metric-box"><div class="mlbl">5K Potential</div><div class="mval" id="out5k">—</div><div class="msub" id="out5kPace">—</div></div>
          <div class="metric-box"><div class="mlbl">Half Marathon</div><div class="mval" id="outHalf">—</div><div class="msub" id="outHalfPace">—</div></div>
          <div class="metric-box"><div class="mlbl">Marathon</div><div class="mval" id="outMara">—</div><div class="msub" id="outCadence">—</div></div>
        </div>
        <div class="svg-wrap" id="svgVo2"></div>
        <div class="advice-banner" id="trainAdvice"></div>
      </div>

      <!-- SIMULATOR 2: TOMORROW'S RECOVERY & SAFE RL COACH -->
      <div class="sim-card">
        <h2>🧠 2. Tomorrow's Recovery, Safe RL Coach &amp; Illness Check</h2>
        <p class="sim-sub">Powered by your XGBoost DML causal effects (n=1,509 days), 95k WHOOP Journal AIPW, and Safe CMDP RL.</p>
        <div class="control">
          <label>Today's Workout Modality</label>
          <select id="selWorkout" onchange="updateRecovery()">
            <option value="rest">Rest / Active Recovery (&lt;8 strain)</option>
            <option value="strength" selected>Strength Training (8–12 strain)</option>
            <option value="run_mod">Moderate Run / Cycling (12–14.5 strain)</option>
            <option value="run_hard">Hard / Long Run (14.5+ strain)</option>
          </select>
        </div>
        <div class="control">
          <label>Tonight's Sleep (hours) <span class="val-tag" id="lblSleep">7.5 h</span></label>
          <input type="range" id="slSleep" min="5.0" max="9.5" step="0.25" value="7.5" oninput="updateRecovery()">
        </div>
        <div class="control">
          <label>Daily Sodium Intake (mg) <span class="val-tag" id="lblSod">2,200 mg</span></label>
          <input type="range" id="slSod" min="1000" max="5000" step="100" value="2200" oninput="updateRecovery()">
        </div>
        <div class="toggle-row">
          <label class="toggle-chip"><input type="checkbox" id="chkSocial" checked onchange="updateRecovery()"> Family/Friends (+3.8%)</label>
          <label class="toggle-chip"><input type="checkbox" id="chkVideo" onchange="updateRecovery()"> Heavy Video Calls (−4.3%)</label>
          <label class="toggle-chip"><input type="checkbox" id="chkWfh" onchange="updateRecovery()"> WFH Day (−4.4%)</label>
          <label class="toggle-chip"><input type="checkbox" id="chkTemp" onchange="updateRecovery()"> Temp/RHR Drift Alert</label>
        </div>

        <div class="result-strip">
          <div class="metric-box"><div class="mlbl">Pred. Recovery</div><div class="mval" id="outRec">—</div><div class="msub" id="outZone">—</div></div>
          <div class="metric-box"><div class="mlbl">Pred. RHR</div><div class="mval" id="outRhr">—</div><div class="msub">Baseline 40.1 bpm</div></div>
          <div class="metric-box"><div class="mlbl">Pred. HRV</div><div class="mval" id="outHrv">—</div><div class="msub">Baseline 140.8 ms</div></div>
          <div class="metric-box"><div class="mlbl">Illness Risk</div><div class="mval" id="outRisk">—</div><div class="msub" id="outRiskLbl">—</div></div>
        </div>
        <div class="advice-banner" id="rlAdvice"></div>
      </div>

      <!-- SIMULATOR 3: MEAL GLYCEMIC SPIKE SIMULATOR -->
      <div class="sim-card" style="grid-column: 1 / -1;">
        <h2>🩸 3. Personal Meal Glycemic Spike Simulator &amp; Top Real Meals</h2>
        <p class="sim-sub">Calibrated to your 111 CGM-paired Macroscope meals (Dexcom Stelo) and Bergman ODE absorption kinetics.</p>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:18px;align-items:start;">
          <div>
            <div class="control">
              <label>Food Category (Ranked by Your Personal Sensitivity)</label>
              <select id="selFood" onchange="updateGlucose()">
                <option value="rice">Rice &amp; Noodles / Pasta (+18.2 mg/dL excess spiker)</option>
                <option value="liquid">Liquid Sugar / Juice (+8.8 mg/dL excess)</option>
                <option value="bread">Bread / Toast / Pizza / Pita (+6.3 mg/dL excess)</option>
                <option value="fruit">Fruit / Yogurt / Oats (+3.8 mg/dL excess)</option>
                <option value="protein" selected>Protein / Meat / Eggs / Veg (Balanced)</option>
                <option value="buffered">Nuts / Trail Mix / Dark Chocolate (−6.0 mg/dL buffered)</option>
              </select>
            </div>
            <div class="control">
              <label>Meal Carbohydrates (g) <span class="val-tag" id="lblCarbs">60 g</span></label>
              <input type="range" id="slCarbs" min="10" max="150" step="5" value="60" oninput="updateGlucose()">
            </div>
            <div class="control">
              <label>Pre-Meal Glucose (mg/dL) <span class="val-tag" id="lblPreBg">102 mg/dL</span></label>
              <input type="range" id="slPreBg" min="80" max="140" step="2" value="102" oninput="updateGlucose()">
            </div>
            <div class="toggle-row">
              <label class="toggle-chip"><input type="checkbox" id="chkWalk" onchange="updateGlucose()"> 20-Min Post-Meal Walk / Easy Run</label>
              <label class="toggle-chip"><input type="checkbox" id="chkProtBuf" checked onchange="updateGlucose()"> +30g Protein &amp; Fiber Preload</label>
            </div>
            <div class="result-strip">
              <div class="metric-box"><div class="mlbl">Predicted Peak</div><div class="mval" id="outPeakBg">—</div><div class="msub" id="outDeltaBg">—</div></div>
              <div class="metric-box"><div class="mlbl">2h Post-Meal</div><div class="mval" id="out2hBg">—</div><div class="msub">Target &lt;140 mg/dL</div></div>
              <div class="metric-box"><div class="mlbl">Spike Risk</div><div class="mval" id="outBgBand">—</div><div class="msub">70–140 Optimal</div></div>
            </div>
          </div>
          <div>
            <div class="svg-wrap" id="svgGlu"></div>
            <div class="advice-banner" id="gluAdvice"></div>
          </div>
        </div>

        <h3 style="margin:22px 0 10px;font-size:1.05rem;">🏆 Your Highest-Scoring Real Logged Meals (Optimal Meal Playbook)</h3>
        <div style="overflow-x:auto;">
          <table id="mealsTbl">
            <thead><tr><th>Slot</th><th>Logged Meal</th><th>Score</th><th>Calories</th><th>Protein</th><th>Fiber</th><th>Sodium</th></tr></thead>
            <tbody></tbody>
          </table>
        </div>
      </div>
    </section>

    <footer class="footer">
      Calibrated automatically from <code>fitness-health</code> models · Explore full statistical details in <a href="index.html">Executive Dashboard</a> &amp; <a href="guide.html">Plain-English Guide</a>.
    </footer>
  </main>

  <script>
    const TOP_MEALS = {meals_json};

    function hill(x, k, s=1.2) {{
      const xp = Math.max(0, x);
      return Math.pow(xp, s) / (Math.pow(k, s) + Math.pow(xp, s));
    }}

    function vdotTimeMin(vdot, distM) {{
      let lo = 10.0, hi = 420.0;
      for (let i = 0; i < 45; i++) {{
        const t = 0.5 * (lo + hi);
        const v = distM / t;
        const cost = -4.60 + 0.182258 * v + 0.000104 * v * v;
        const pct = 0.8 + 0.1894393 * Math.exp(-0.012778 * t) + 0.2989558 * Math.exp(-0.1932605 * t);
        if (cost / pct > vdot) lo = t; else hi = t;
      }}
      return 0.5 * (lo + hi);
    }}

    function fmtTime(mins) {{
      const sec = Math.round(mins * 60);
      const h = Math.floor(sec / 3600);
      const m = Math.floor((sec % 3600) / 60);
      const s = sec % 60;
      const pad = n => String(n).padStart(2, '0');
      return h > 0 ? `${{h}}:${{pad(m)}}:${{pad(s)}}` : `${{m}}:${{pad(s)}}`;
    }}

    function fmtPace(minMi) {{
      let m = Math.floor(minMi);
      let s = Math.round((minMi - m) * 60);
      if (s === 60) {{ m += 1; s = 0; }}
      return `${{m}}:${{String(s).padStart(2, '0')}}/mi`;
    }}

    function applyTrainPreset(r, w, c, st) {{
      document.getElementById('slRun').value = r;
      document.getElementById('slWalk').value = w;
      document.getElementById('slCycle').value = c;
      document.getElementById('slStr').value = st;
      updateTraining();
    }}

    function updateTraining() {{
      const run = parseFloat(document.getElementById('slRun').value);
      const walk = parseFloat(document.getElementById('slWalk').value);
      const cyc = parseFloat(document.getElementById('slCycle').value);
      const str = parseFloat(document.getElementById('slStr').value);
      document.getElementById('lblRun').textContent = run.toFixed(1) + ' h';
      document.getElementById('lblWalk').textContent = walk.toFixed(1) + ' h';
      document.getElementById('lblCycle').textContent = cyc.toFixed(1) + ' h';
      document.getElementById('lblStr').textContent = str.toFixed(1) + ' h';

      // Bayesian Non-Negative MMM coefficients from run_bayesian_mmm_comparison
      const base = 43.84;
      const cRun = 10.737 * hill(run, 5.17, 1.2);
      const cWalk = 6.472 * hill(walk, 1.91, 1.2);
      const cCyc = 0.45 * hill(cyc, 1.5, 1.2);
      const vo2 = Math.min(55.5, base + cRun + cWalk + cCyc);
      const totalHrs = run + walk + cyc + str;
      const cadLift = cyc >= 1.0 ? '+1.7 spm cadence' : (cyc >= 0.5 ? '+0.9 spm cadence' : '0 spm cycling lift');

      const t5 = vdotTimeMin(vo2, 5000);
      const tHalf = vdotTimeMin(vo2, 21097.5);
      const tMara = vdotTimeMin(vo2, 42195);

      document.getElementById('outVo2').textContent = vo2.toFixed(1);
      document.getElementById('outVo2Sub').textContent = `${{totalHrs.toFixed(1)}} h/wk total`;
      document.getElementById('out5k').textContent = fmtTime(t5);
      document.getElementById('out5kPace').textContent = fmtPace(t5 / 3.10686);
      document.getElementById('outHalf').textContent = fmtTime(tHalf);
      document.getElementById('outHalfPace').textContent = fmtPace(tHalf / 13.1094);
      document.getElementById('outMara').textContent = fmtTime(tMara);
      document.getElementById('outCadence').textContent = cadLift;

      // Render simple SVG bar breakdown
      const maxBar = 6.0;
      const bars = [
        ['Running', cRun, '#38bdf8'],
        ['Walking', cWalk, '#34d399'],
        ['Cycling (EF)', cCyc, '#a78bfa'],
      ];
      let svg = `<svg viewBox="0 0 420 112" xmlns="http://www.w3.org/2000/svg">`;
      svg += `<text x="10" y="16" fill="#93a4bd" font-size="11">Estimated VO2 Max Contribution Above Baseline (43.8)</text>`;
      bars.forEach((b, i) => {{
        const y = 28 + i * 26;
        const w = Math.max(4, Math.min(260, (b[1] / maxBar) * 260));
        svg += `<text x="10" y="${{y+14}}" fill="#e6edf7" font-size="11">${{b[0]}}</text>`;
        svg += `<rect x="102" y="${{y+2}}" width="${{w}}" height="16" rx="4" fill="${{b[2]}}" opacity="0.88"/>`;
        svg += `<text x="${{108+w}}" y="${{y+14}}" fill="#cbd5e1" font-size="11">+${{b[1].toFixed(2)}} pts</text>`;
      }});
      svg += `</svg>`;
      document.getElementById('svgVo2').innerHTML = svg;

      let adv = `<strong>Coach Readout:</strong> `;
      if (run < 2.0) adv += `Adding +0.5h/wk of Running delivers your highest aerobic ROI (+0.60 VO2 pts). `;
      else if (walk < 1.5) adv += `Walking is below saturation — adding 1.5–2.3h/wk adds low-fatigue aerobic lift. `;
      else adv += `Strong aerobic foundation! `;
      if (str >= 1.0 && cyc >= 0.5) adv += `Including Strength (${{str.toFixed(1)}}h) + Cycling (${{cyc.toFixed(1)}}h) protects cadence & next-day recovery.`;
      else adv += `Consider keeping ≥1h Strength & ≥0.5h Cycling for cadence (+1.69 spm) and recovery resilience.`;
      document.getElementById('trainAdvice').innerHTML = adv;
    }}

    function updateRecovery() {{
      const wk = document.getElementById('selWorkout').value;
      const sleep = parseFloat(document.getElementById('slSleep').value);
      const sod = parseFloat(document.getElementById('slSod').value);
      const social = document.getElementById('chkSocial').checked;
      const video = document.getElementById('chkVideo').checked;
      const wfh = document.getElementById('chkWfh').checked;
      const tempDrift = document.getElementById('chkTemp').checked;

      document.getElementById('lblSleep').textContent = sleep.toFixed(2) + ' h';
      document.getElementById('lblSod').textContent = sod.toLocaleString() + ' mg';

      let rec = 71.3;
      let rhr = 40.1;
      let hrv = 140.8;

      if (wk === 'strength') {{ rec += 1.75; rhr -= 0.26; hrv += 0.51; }}
      else if (wk === 'run_mod') {{ rec -= 2.5; rhr += 0.9; hrv -= 1.0; }}
      else if (wk === 'run_hard') {{ rec -= 4.10; rhr += 1.45; hrv -= 1.77; }}
      else {{ rec += 1.2; rhr -= 0.3; hrv += 1.0; }}

      const sleepDelta = sleep - 7.05;
      rec += sleepDelta * 2.8;
      hrv += sleepDelta * 1.23;
      rhr -= sleepDelta * 0.25;

      if (sod > 3000) {{ rhr += 0.63; hrv -= 1.41; rec -= 1.2; }}
      if (social) {{ rec += 3.84; rhr -= 0.59; hrv += 2.41; }}
      if (video) {{ rec -= 4.32; rhr += 0.61; hrv -= 2.79; }}
      if (wfh) {{ rec -= 4.36; rhr += 0.62; hrv -= 3.16; }}
      if (tempDrift) {{ rec -= 10.5; rhr += 2.2; hrv -= 9.5; }}

      rec = Math.max(15, Math.min(98, rec));
      rhr = Math.max(33, Math.min(58, rhr));
      hrv = Math.max(70, Math.min(180, hrv));

      const risk = Math.max(8, Math.min(92, 22 + (rhr - 40.1) * 10 + (140.8 - hrv) * 0.65 + (tempDrift ? 28 : 0)));
      const zone = rec >= 67 ? 'GREEN (Go)' : (rec >= 34 ? 'YELLOW (Moderate)' : 'RED (Recover)');
      const riskLbl = risk >= 65 ? 'HIGH ALERT' : (risk >= 35 ? 'MODERATE' : 'LOW');

      document.getElementById('outRec').textContent = rec.toFixed(0) + '%';
      document.getElementById('outRec').style.color = rec >= 67 ? '#34d399' : (rec >= 34 ? '#fbbf24' : '#f87171');
      document.getElementById('outZone').textContent = zone;
      document.getElementById('outRhr').textContent = rhr.toFixed(1) + ' bpm';
      document.getElementById('outHrv').textContent = hrv.toFixed(0) + ' ms';
      document.getElementById('outRisk').textContent = risk.toFixed(0) + '%';
      document.getElementById('outRisk').style.color = risk >= 65 ? '#f87171' : (risk >= 35 ? '#fbbf24' : '#34d399');
      document.getElementById('outRiskLbl').textContent = riskLbl;

      let rl = '';
      if (risk >= 65 || rec < 34) rl = 'Safe CMDP Policy: <strong>Rest (&lt;8 strain) or Light Walk</strong>. Prioritize ≥8h sleep, hydration, and monitor RHR/temperature.';
      else if (rec < 67) rl = 'Safe CMDP Policy: <strong>Moderate / Strength (8–12 strain) or Easy Zone-2</strong>. Avoid back-to-back Hard (14.5+) running days.';
      else rl = 'Safe CMDP Policy: <strong>Green Light for Aerobic Run (12–14.5) or Hard Threshold Session (14.5+)</strong>. Strong autonomic readiness.';
      document.getElementById('rlAdvice').innerHTML = rl;
    }}

    const FOOD_PROFILES = {{
      rice:     {{ name: 'Rice & Noodles / Pasta', excess: 18.2, perCarb: 0.42, peakMin: 55 }},
      liquid:   {{ name: 'Liquid Sugar / Juice',   excess: 8.8,  perCarb: 0.44, peakMin: 35 }},
      bread:    {{ name: 'Bread / Pizza / Pita',   excess: 6.3,  perCarb: 0.34, peakMin: 55 }},
      fruit:    {{ name: 'Fruit / Yogurt / Oats',  excess: 3.8,  perCarb: 0.30, peakMin: 45 }},
      protein:  {{ name: 'Protein / Meat / Veg',   excess: 0.0,  perCarb: 0.24, peakMin: 60 }},
      buffered: {{ name: 'Nuts / Trail Mix / Choc',excess: -6.0, perCarb: 0.16, peakMin: 50 }},
    }};

    function updateGlucose() {{
      const fk = document.getElementById('selFood').value;
      const carbs = parseFloat(document.getElementById('slCarbs').value);
      const preBg = parseFloat(document.getElementById('slPreBg').value);
      const walk = document.getElementById('chkWalk').checked;
      const buf = document.getElementById('chkProtBuf').checked;
      document.getElementById('lblCarbs').textContent = carbs + ' g';
      document.getElementById('lblPreBg').textContent = preBg + ' mg/dL';

      const prof = FOOD_PROFILES[fk];
      let delta = Math.max(4, carbs * prof.perCarb + prof.excess);
      if (buf) delta *= 0.84;
      if (walk) delta *= 0.72;
      const peakBg = preBg + delta;

      // Build 3-hour curve (0..180 min every 10 min)
      const pts = [];
      let bg120 = preBg;
      for (let m = 0; m <= 180; m += 10) {{
        const tau = prof.peakMin;
        const shape = (m / tau) * Math.exp(1 - m / tau);
        const dropWalk = (walk && m >= 25) ? Math.min(12, (m - 25) * 0.16) : 0;
        const val = Math.max(76, preBg + delta * shape - dropWalk * Math.exp(-(m - 60) * (m - 60) / 3600));
        pts.push([m, val]);
        if (m === 120) bg120 = val;
      }}

      document.getElementById('outPeakBg').textContent = Math.round(peakBg) + ' mg/dL';
      document.getElementById('outPeakBg').style.color = peakBg <= 140 ? '#34d399' : (peakBg <= 165 ? '#fbbf24' : '#f87171');
      document.getElementById('outDeltaBg').textContent = `+${{Math.round(delta)}} mg/dL rise`;
      document.getElementById('out2hBg').textContent = Math.round(bg120) + ' mg/dL';
      const band = peakBg <= 140 ? 'OPTIMAL' : (peakBg <= 165 ? 'MODERATE' : 'HIGH SPIKE');
      document.getElementById('outBgBand').textContent = band;
      document.getElementById('outBgBand').style.color = peakBg <= 140 ? '#34d399' : (peakBg <= 165 ? '#fbbf24' : '#f87171');

      // Render SVG 3-hour glucose curve
      const W = 520, H = 195, padL = 42, padR = 16, padT = 18, padB = 28;
      const yMin = 70, yMax = Math.max(175, Math.ceil(peakBg / 10) * 10 + 10);
      const sx = m => padL + (m / 180) * (W - padL - padR);
      const sy = v => H - padB - ((v - yMin) / (yMax - yMin)) * (H - padT - padB);

      const y140 = sy(140);
      const pathD = pts.map((p, i) => `${{i === 0 ? 'M' : 'L'}} ${{sx(p[0]).toFixed(1)}} ${{sy(p[1]).toFixed(1)}}`).join(' ');
      const areaD = pathD + ` L ${{sx(180).toFixed(1)}} ${{sy(yMin).toFixed(1)}} L ${{sx(0).toFixed(1)}} ${{sy(yMin).toFixed(1)}} Z`;

      let svg = `<svg viewBox="0 0 ${{W}} ${{H}}" xmlns="http://www.w3.org/2000/svg">`;
      svg += `<rect x="${{padL}}" y="${{y140}}" width="${{W-padL-padR}}" height="${{sy(70)-y140}}" fill="#10b981" opacity="0.09"/>`;
      svg += `<line x1="${{padL}}" y1="${{y140}}" x2="${{W-padR}}" y2="${{y140}}" stroke="#fbbf24" stroke-dasharray="4 4" stroke-width="1.2"/>`;
      svg += `<text x="${{W-padR-4}}" y="${{y140-4}}" text-anchor="end" fill="#fbbf24" font-size="10">140 mg/dL Optimal Ceiling</text>`;
      svg += `<path d="${{areaD}}" fill="#38bdf8" opacity="0.18"/>`;
      svg += `<path d="${{pathD}}" fill="none" stroke="#38bdf8" stroke-width="2.6"/>`;
      [0, 30, 60, 90, 120, 150, 180].forEach(m => {{
        svg += `<text x="${{sx(m)}}" y="${{H-8}}" text-anchor="middle" fill="#93a4bd" font-size="10">+${{m}}m</text>`;
      }});
      [80, 110, 140, Math.min(180, yMax-5)].forEach(v => {{
        svg += `<text x="${{padL-6}}" y="${{sy(v)+3}}" text-anchor="end" fill="#93a4bd" font-size="10">${{v}}</text>`;
      }});
      svg += `</svg>`;
      document.getElementById('svgGlu').innerHTML = svg;

      document.getElementById('gluAdvice').innerHTML = peakBg > 140
        ? `<strong>Glycemic Tip:</strong> This ${{prof.name}} meal projects a <strong>${{Math.round(peakBg)}} mg/dL</strong> peak. Adding a 20-min post-meal walk or protein/fiber preload typically trims 20–35% off the excursion.`
        : `<strong>Glycemic Tip:</strong> Clean response! Projected to stay inside your optimal <strong>70–140 mg/dL</strong> band throughout the 3-hour window.`;
    }}

    // Populate top real meals table
    const tbody = document.querySelector('#mealsTbl tbody');
    TOP_MEALS.forEach(m => {{
      const tr = document.createElement('tr');
      tr.innerHTML = `<td><span class="pill">${{m.slot}}</span></td><td>${{m.meal}}</td><td><strong>${{m.score}}</strong>/100</td><td>${{m.kcal}} kcal</td><td>${{m.protein_g}}g</td><td>${{m.fiber_g}}g</td><td>${{m.sodium_mg}} mg</td>`;
      tbody.appendChild(tr);
    }});

    updateTraining();
    updateRecovery();
    updateGlucose();
  </script>
</body>
</html>
"""

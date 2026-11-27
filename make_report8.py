"""
Build an interactive HTML report from the files train_lgbm8.py saves in
./model_output8, and open it in your browser.

Runs automatically at the end of train_lgbm8.py. You can also run it alone:
    python make_report8.py

Output: model_output8/report.html  (charts load Plotly from the internet)
"""

import json
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("model_output8")
MODELS = {  # column -> (label, colour)
    "ensemble_weighted": ("Ensemble (weighted)", "#1a9e5a"),
    "ensemble_avg": ("Ensemble (50/50)", "#7a4fd1"),
    "lear": ("LEAR (LASSO)", "#c77700"),
    "lightgbm_change": ("LightGBM (change)", "#0b6bcb"),
    "lightgbm": ("LightGBM (level)", "#e4002b"),
    "naive_yesterday": ("Naive: yesterday", "#7a8794"),
    "naive_last_week": ("Naive: last week", "#b9c2cb"),
}


def clean(values):
    """Turn a pandas/numpy sequence into JSON-safe Python (NaN -> None)."""
    return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else v
            for v in (x.item() if hasattr(x, "item") else x for x in values)]


def build(open_browser=True):
    pred_path = OUT / "predictions.csv"
    if not pred_path.exists():
        raise SystemExit(f"{pred_path} not found - run train_lgbm8.py first.")

    df = pd.read_csv(pred_path, index_col=0, parse_dates=True).dropna(subset=["actual"])
    models = [m for m in MODELS if m in df]

    # ---- Summary metrics ----
    metrics = []
    for m in models:
        err = (df[m] - df["actual"]).dropna()
        metrics.append({"key": m, "model": MODELS[m][0], "mae": float(err.abs().mean()),
                        "rmse": float(np.sqrt((err ** 2).mean())),
                        "bias": float(err.mean())})
    lgb = [x for x in metrics if not x["key"].startswith("naive")]
    best = min(lgb, key=lambda x: x["mae"])            # best non-naive model
    lgb_mae, best_key = best["mae"], best["key"]
    best_naive = min(x["mae"] for x in metrics if x["key"].startswith("naive"))

    # ---- Error by hour of day ----
    by_hour = {m: clean((df[m] - df["actual"]).abs().groupby(df.index.hour).mean().round(2))
               for m in models}

    # ---- Error by day + worst days ----
    daily = pd.DataFrame({m: (df[m] - df["actual"]).abs() for m in models})
    daily = daily.groupby(df.index.date).mean()
    day_price = df["actual"].groupby(df.index.date).agg(["mean", "min", "max"])
    worst = daily[best_key].sort_values(ascending=False).head(10)
    worst_rows = [{
        "date": str(d),
        "mae": round(float(worst[d]), 1),
        "naive": round(float(daily.loc[d, "naive_yesterday"]), 1) if "naive_yesterday" in daily else None,
        "mean": round(float(day_price.loc[d, "mean"]), 1),
        "min": round(float(day_price.loc[d, "min"]), 1),
        "max": round(float(day_price.loc[d, "max"]), 1),
    } for d in worst.index]

    # ---- Feature importance (optional) ----
    imp = []
    imp_path = OUT / "feature_importance.csv"
    if imp_path.exists():
        s = pd.read_csv(imp_path, index_col=0).iloc[:, 0].sort_values(ascending=False).head(15)
        imp = [{"feature": str(k), "value": float(v)} for k, v in s.items()]

    data = {
        "period": f"{df.index.min():%d %b %Y} – {df.index.max():%d %b %Y}",
        "hours": len(df),
        "improvement": round(100 * (1 - lgb_mae / best_naive), 1),
        "lgb_mae": round(lgb_mae, 1),
        "best_key": best_key,
        "best_label": MODELS[best_key][0],
        "best_bias": round(best["bias"], 1),
        "best_naive_mae": round(best_naive, 1),
        "metrics": metrics,
        "models": [{"key": m, "label": MODELS[m][0], "color": MODELS[m][1]} for m in models],
        "time": [t.strftime("%Y-%m-%d %H:%M") for t in df.index],
        "series": {c: clean(df[c].round(2)) for c in ["actual"] + models},
        "by_hour": by_hour,
        "days": [str(d) for d in daily.index],
        "daily": {m: clean(daily[m].round(2)) for m in models},
        "worst": worst_rows,
        "importance": imp,
    }

    html = TEMPLATE.replace("__DATA__", json.dumps(data))
    path = OUT / "report.html"
    path.write_text(html, encoding="utf-8")
    print(f"Report saved: {path.resolve()}")
    if open_browser:
        webbrowser.open(path.resolve().as_uri())


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>EE price forecast report</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--bg:#fff;--ink:#111;--mute:#666;--line:#e3e3e3;--red:#e4002b}
@media(prefers-color-scheme:dark){:root{--bg:#0e0e0e;--ink:#eee;--mute:#999;--line:#2a2a2a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,Segoe UI,Arial,sans-serif}
main{max-width:1240px;margin:auto;padding:32px max(4vw,16px) 64px}
header{border-top:6px solid var(--ink);padding-top:18px}
h1{font-size:clamp(28px,4vw,44px);line-height:1.05;margin:0 0 8px}
h2{font-size:20px;margin:40px 0 4px}
.sub{color:var(--mute);margin:0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px;margin:28px 0}
.kpi{border-top:2px solid var(--line);padding-top:10px}
.kpi b{display:block;font-size:clamp(30px,4vw,44px);line-height:1.1}
.kpi.hi b{color:var(--red)}
.kpi span{color:var(--mute);font-size:14px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:24px}
.chart{min-height:360px}
.note{color:var(--mute);font-size:14px;margin:0 0 8px}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}
th{color:var(--mute);font-weight:600}
.scroll{overflow-x:auto}
</style></head><body><main>
<header>
  <h1 id="title"></h1>
  <p class="sub" id="sub"></p>
</header>
<section class="kpis" id="kpis"></section>

<h2>Actual vs forecast</h2>
<p class="note">Drag the slider below the chart to zoom. Click legend items to hide or show a line.</p>
<div id="ts" class="chart" style="min-height:460px"></div>

<div class="grid">
  <div><h2>Error by model</h2><p class="note">MAE and RMSE: lower is better. Bias below zero means forecasts are too low on average.</p><div id="bars" class="chart"></div></div>
  <div><h2>Error by hour of day</h2><p class="note">Mean absolute error for each hour (local time).</p><div id="hours" class="chart"></div></div>
  <div><h2>Daily error</h2><p class="note">Mean absolute error per day; tall bars are the hard days.</p><div id="daily" class="chart"></div></div>
  <div><h2>Forecast vs actual</h2><p class="note">Best model; points on the diagonal are perfect forecasts.</p><div id="scatter" class="chart"></div></div>
</div>

<h2>Ten hardest days for the best model</h2>
<p class="note">Prices in EUR/MWh.</p>
<div class="scroll"><table id="worst"></table></div>

<div id="impBlock"><h2>What the model relies on</h2>
<p class="note">LightGBM feature importance (how often each input is used in the trees), top 15.</p>
<div id="imp" class="chart" style="min-height:440px"></div></div>
</main>
<script>
{
const D = __DATA__;
const dark = matchMedia('(prefers-color-scheme: dark)').matches;
const ink = dark ? '#eee' : '#111', grid = dark ? '#2a2a2a' : '#e3e3e3';
const base = {paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
  font:{color:ink, family:'system-ui,Segoe UI,Arial'}, margin:{l:56,r:16,t:16,b:48},
  xaxis:{gridcolor:grid, zeroline:false}, yaxis:{gridcolor:grid, zeroline:false},
  legend:{orientation:'h', y:1.1}};
const cfg = {responsive:true, displaylogo:false};
const L = (extra) => Object.assign({}, base, extra);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = v => v == null ? '–' : v.toFixed(1);

document.getElementById('title').textContent =
  `${D.best_label} beats the best naive forecast by ${D.improvement}%`;
document.getElementById('sub').textContent =
  `Estonian day-ahead price, test period ${D.period} (${D.hours.toLocaleString()} hours)`;

document.getElementById('kpis').innerHTML = [
  ['hi', `${D.improvement}%`, 'improvement over best naive (MAE)'],
  ['', `€${D.lgb_mae}`, `${D.best_label} mean absolute error, per MWh`],
  ['', `€${D.best_naive_mae}`, 'best naive mean absolute error, per MWh'],
  ['', `${D.best_bias > 0 ? '+' : ''}€${D.best_bias}`, `${D.best_label} bias (negative = too low)`],
].map(([c,v,t]) => `<div class="kpi ${c}"><b>${esc(v)}</b><span>${esc(t)}</span></div>`).join('');

// Time series
const ts = [{x:D.time, y:D.series.actual, name:'Actual', line:{color:ink, width:1.6}}]
  .concat(D.models.map(m => ({x:D.time, y:D.series[m.key], name:m.label,
     line:{color:m.color, width:m.key===D.best_key?1.8:1},
     visible: (m.key===D.best_key || m.key==='naive_yesterday') ? true : 'legendonly'})));
Plotly.newPlot('ts', ts, L({yaxis:{title:'EUR/MWh', gridcolor:grid},
  xaxis:{gridcolor:grid, rangeslider:{visible:true}, type:'date'}}), cfg);

// MAE / RMSE / bias bars
const barCol = {mae: D.metrics.map(m => m.key===D.best_key ? '#e4002b' : ink),
                rmse: dark ? '#555' : '#bbb', bias: '#0b6bcb'};
Plotly.newPlot('bars', ['mae','rmse','bias'].map(k => ({
  type:'bar', name:k.toUpperCase(), x:D.metrics.map(m=>m.model), y:D.metrics.map(m=>m[k]),
  marker:{color: barCol[k]},
  text:D.metrics.map(m=>m[k].toFixed(1)), textposition:'outside'})),
  L({barmode:'group', yaxis:{title:'EUR/MWh', gridcolor:grid, zeroline:true, zerolinecolor:ink}}), cfg);

// Error by hour
Plotly.newPlot('hours', D.models.map(m => ({x:[...Array(24).keys()], y:D.by_hour[m.key],
  name:m.label, mode:'lines+markers', line:{color:m.color}})),
  L({xaxis:{title:'Hour', dtick:3, gridcolor:grid}, yaxis:{title:'MAE, EUR/MWh', gridcolor:grid}}), cfg);

// Daily error
Plotly.newPlot('daily', [{type:'bar', x:D.days, y:D.daily[D.best_key], name:D.best_label, marker:{color:'#e4002b'}},
  {x:D.days, y:D.daily.naive_yesterday, name:'Naive: yesterday', mode:'lines', line:{color:'#7a8794'}}]
  .filter(t => t.y), L({yaxis:{title:'MAE, EUR/MWh', gridcolor:grid}}), cfg);

// Scatter
const a = D.series.actual, p = D.series[D.best_key];
const vals = a.concat(p).filter(v => v != null);
const lo = Math.min(...vals), hi = Math.max(...vals);
Plotly.newPlot('scatter', [
  {x:a, y:p, mode:'markers', type:'scattergl', name:'Hours', marker:{size:4, color:'#e4002b', opacity:.35}},
  {x:[lo,hi], y:[lo,hi], mode:'lines', name:'Perfect', line:{color:ink, dash:'dot', width:1}}],
  L({xaxis:{title:'Actual, EUR/MWh', gridcolor:grid}, yaxis:{title:'Forecast, EUR/MWh', gridcolor:grid}, showlegend:false}), cfg);

// Worst days table
document.getElementById('worst').innerHTML =
  '<tr><th>Date</th><th>Model MAE</th><th>Naive MAE</th><th>Mean price</th><th>Min</th><th>Max</th></tr>' +
  D.worst.map(r => `<tr><td>${esc(r.date)}</td><td>${fmt(r.mae)}</td><td>${fmt(r.naive)}</td>
    <td>${fmt(r.mean)}</td><td>${fmt(r.min)}</td><td>${fmt(r.max)}</td></tr>`).join('');

// Feature importance
if (D.importance.length) {
  const imp = D.importance.slice().reverse();
  Plotly.newPlot('imp', [{type:'bar', orientation:'h', x:imp.map(d=>d.value), y:imp.map(d=>d.feature),
    marker:{color:imp.map((d,i)=> i>=imp.length-3 ? '#e4002b' : (dark?'#666':'#999'))}}],
    L({margin:{l:180,r:16,t:16,b:40}, xaxis:{gridcolor:grid}, yaxis:{automargin:true}}), cfg);
} else {
  document.getElementById('impBlock').style.display = 'none';
}
}
</script></body></html>
"""

if __name__ == "__main__":
    build()
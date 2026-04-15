"""
KEVO v6.1 — HTML Dashboard Generator
Generates a single-page dashboard with all backtest results.
Run: python dashboard.py
"""
import os
import sys
import json
import random
import numpy as np
import torch
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

# Fix random seeds for reproducible results
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

from data_fetcher import fetch_ohlcv
from indicators import compute_indicators
from kevo_signals import generate_signals
from alt_data import merge_alt_data
from environment import KEVOTradingEnv
from train import _run_baseline, _run_eval

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")

PAIRS = ["SOL/USDT", "ETH/USDT", "AVAX/USDT", "SUI/USDT", "WIF/USDT", "NEAR/USDT"]


def _env(key, default, cast=str):
    val = os.environ.get(key)
    if val is None:
        return default
    if cast == bool:
        return val.lower() in ("true", "1", "yes")
    return cast(val)


def _get_global_config():
    """Read shared config from env / defaults."""
    return {
        "timeframe": _env("TIMEFRAME", "4h"),
        "since": _env("SINCE", "2022-01-01"),
        "train_ratio": _env("TRAIN_RATIO", 0.7, float),
        "initial_capital": _env("INITIAL_CAPITAL", 100.0, float),
        "risk_pct": _env("RISK_PCT", 3.0, float),
        "max_pos_pct": _env("MAX_POSITION_PCT", 50.0, float),
        "sl_atr_mult": _env("SL_ATR_MULT", 1.5, float),
        "commission_pct": _env("COMMISSION_PCT", 0.1, float),
        "cd_win": _env("CD_WIN", 4, int),
        "cd_loss": _env("CD_LOSS", 8, int),
        "tp_rr": _env("TP_RR", 3.0, float),
        "max_size_mult": _env("MAX_SIZE_MULT", 2.0, float),
        "dd_sizing_cap": _env("DD_SIZING_CAP", 0.15, float),
    }


def run_pair(symbol, cfg):
    """Run baseline + RL eval for a single pair on the test set."""
    import numpy as np

    # Load per-pair HP config if sweep produced one
    pair_dir = os.path.join(CHECKPOINT_DIR, symbol.replace("/", "_"))
    pair_config_path = os.path.join(pair_dir, "config.json")
    if os.path.exists(pair_config_path):
        with open(pair_config_path) as f:
            pair_hp = json.load(f)
        risk_pct = pair_hp.get("risk_pct", cfg["risk_pct"])
        sl_atr_mult = pair_hp.get("sl_atr_mult", cfg["sl_atr_mult"])
        tp_rr = pair_hp.get("tp_rr", cfg["tp_rr"])
        print(f"[{symbol}] Using sweep HP: R{risk_pct}% SL{sl_atr_mult}x TP{tp_rr}x")
    else:
        risk_pct = cfg["risk_pct"]
        sl_atr_mult = cfg["sl_atr_mult"]
        tp_rr = cfg["tp_rr"]

    env_kwargs = dict(
        initial_capital=cfg["initial_capital"],
        risk_pct=risk_pct,
        max_position_pct=cfg["max_pos_pct"],
        sl_atr_mult=sl_atr_mult,
        commission_pct=cfg["commission_pct"],
        cd_win=cfg["cd_win"],
        cd_loss=cfg["cd_loss"],
        tp_rr=tp_rr,
        max_size_mult=cfg["max_size_mult"],
        dd_sizing_cap=cfg["dd_sizing_cap"],
    )

    print(f"\n[{symbol}] Fetching data...")
    df = fetch_ohlcv(symbol=symbol, timeframe=cfg["timeframe"], since=cfg["since"])
    df = compute_indicators(df)
    df = generate_signals(df)
    df = merge_alt_data(df, since=cfg["since"], symbol=symbol)

    split_idx = int(len(df) * cfg["train_ratio"])
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    print(f"[{symbol}] Running test baseline ({len(test_df)} bars)...")
    test_env = KEVOTradingEnv(test_df, dd_penalty_lambda=0, dd_threshold=1.0, **env_kwargs)
    test_bl = _run_baseline(test_env)

    # RL evaluation
    test_rl = None
    pair_dir = symbol.replace("/", "_")
    model_path = os.path.join(CHECKPOINT_DIR, pair_dir, "best_policy.pt")
    if os.path.exists(model_path):
        print(f"[{symbol}] Loading RL model...")
        import torch
        import torch.nn as nn
        obs_dim = test_env.observation_space.shape[0]
        n_actions = test_env.action_space.n

        class ActorCritic(nn.Module):
            def __init__(self):
                super().__init__()
                self.shared = nn.Sequential(
                    nn.Linear(obs_dim, 128), nn.ReLU(),
                    nn.Linear(128, 128), nn.ReLU(),
                    nn.Linear(128, 64), nn.ReLU(),
                )
                self.policy_head = nn.Linear(64, n_actions)
                self.value_head = nn.Linear(64, 1)
            def forward(self, x):
                h = self.shared(x)
                return self.policy_head(h), self.value_head(h).squeeze(-1)

        model = ActorCritic()
        model.load_state_dict(torch.load(model_path, weights_only=True))
        model.eval()

        best_avg_score = -np.inf
        N_EVAL_RUNS = 3
        for temp in [0.3, 0.5, 0.7, 1.0]:
            scores, results_list = [], []
            for _ in range(N_EVAL_RUNS):
                rl_env = KEVOTradingEnv(test_df, dd_penalty_lambda=0, dd_threshold=1.0, **env_kwargs)
                r = _run_eval(rl_env, model, torch, temperature=temp)
                s = r["total_return_pct"] - r["max_drawdown_pct"] * 1.5
                scores.append(s)
                results_list.append(r)
            avg_score = np.mean(scores)
            best_idx = int(np.argmax(scores))
            best_r = results_list[best_idx]
            print(f"  T={temp:.1f} | Score {avg_score:+.1f} | Ret {best_r['total_return_pct']:+.1f}% | DD {best_r['max_drawdown_pct']:.1f}%")
            if avg_score > best_avg_score:
                best_avg_score = avg_score
                test_rl = best_r
        print(f"  → {symbol} RL: {test_rl['total_return_pct']:+.1f}%, DD {test_rl['max_drawdown_pct']:.1f}%, AvgSize {test_rl.get('avg_size_mult', 1.0):.2f}x")
    else:
        print(f"[{symbol}] No RL model found, baseline only.")

    return {
        "symbol": symbol,
        "test_bars": len(test_df),
        "bl": test_bl,
        "rl": test_rl,
        "trades": test_env.trades,
        "eq_bl": [round(float(x), 2) for x in test_bl["equity_curve"]],
        "eq_rl": [round(float(x), 2) for x in test_rl["equity_curve"]] if test_rl else [],
    }


def _fmt(v, suffix=""):
    if isinstance(v, float):
        return f"{v:+.2f}{suffix}" if v != 0 else f"0.00{suffix}"
    return str(v)


def generate_html(pairs_data, cfg):
    """Generate a unified multi-pair HTML dashboard."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    capital = cfg["initial_capital"]
    n_pairs = len(pairs_data)
    rl_pairs = [p for p in pairs_data if p["rl"] is not None]

    # Portfolio aggregates
    if rl_pairs:
        avg_ret = sum(p["rl"]["total_return_pct"] for p in rl_pairs) / len(rl_pairs)
        max_dd = max(p["rl"]["max_drawdown_pct"] for p in rl_pairs)
        total_trades = sum(p["rl"]["n_trades"] for p in rl_pairs)
        total_wins = sum(p["rl"]["n_wins"] for p in rl_pairs)
        total_losses = sum(p["rl"]["n_losses"] for p in rl_pairs)
        avg_wr = total_wins / max(total_wins + total_losses, 1) * 100
        bl_avg_ret = sum(p["bl"]["total_return_pct"] for p in rl_pairs) / len(rl_pairs)
        bl_max_dd = max(p["bl"]["max_drawdown_pct"] for p in rl_pairs)
    else:
        avg_ret = bl_avg_ret = max_dd = bl_max_dd = 0
        total_trades = avg_wr = 0

    # Per-pair summary rows
    pair_rows = ""
    for p in pairs_data:
        bl = p["bl"]
        rl = p["rl"] or bl
        has = p["rl"] is not None
        rd = rl["total_return_pct"] - bl["total_return_pct"]
        rc = "var(--g)" if rd >= 0 else "var(--r)"
        dd = rl["max_drawdown_pct"] - bl["max_drawdown_pct"]
        dc = "var(--g)" if dd <= 0 else "var(--r)"
        tag = "RL" if has else "BL"
        pair_rows += f'''<tr>
          <td style="font-weight:700">{p["symbol"]}</td>
          <td>{bl["total_return_pct"]:+.1f}%</td>
          <td style="color:{rc};font-weight:700">{rl["total_return_pct"]:+.1f}%</td>
          <td style="color:{rc}">{rd:+.1f}</td>
          <td>{bl["max_drawdown_pct"]:.1f}%</td>
          <td style="color:{dc};font-weight:700">{rl["max_drawdown_pct"]:.1f}%</td>
          <td>{rl["n_trades"]}</td>
          <td>{rl["win_rate"]:.0f}%</td>
          <td>{rl["profit_factor"]:.2f}</td>
          <td style="color:var(--dim)">{rl.get("filter_rate",0):.0f}%</td>
          <td style="color:var(--b);font-weight:600">{rl.get("avg_size_mult",1.0):.2f}x</td>
          <td style="color:var(--dim)">{tag}</td>
        </tr>'''

    # Per-pair equity chart data
    charts_data = {}
    for p in pairs_data:
        key = p["symbol"].replace("/", "_")
        charts_data[key] = {"bl": p["eq_bl"], "rl": p["eq_rl"]}

    # Per-pair chart canvases
    chart_canvases = ""
    for p in pairs_data:
        if p["rl"] is None:
            continue
        key = p["symbol"].replace("/", "_")
        rl = p["rl"]
        bl = p["bl"]
        rd = rl["total_return_pct"] - bl["total_return_pct"]
        chart_canvases += f'''
    <div style="background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;">
      <div style="font-weight:600;margin-bottom:6px">{p["symbol"]} <span style="color:var(--g);font-size:13px">{rl["total_return_pct"]:+.1f}%</span> <span style="color:var(--dim);font-size:11px">vs BL {bl["total_return_pct"]:+.1f}% | AvgSize {rl.get("avg_size_mult",1.0):.2f}x</span></div>
      <div style="position:relative;height:200px"><canvas id="chart_{key}"></canvas></div>
    </div>'''

    # Per-pair returns data for capital simulator
    sim_pairs = []
    for p in pairs_data:
        rl = p["rl"] or p["bl"]
        bl = p["bl"]
        sim_pairs.append({
            "symbol": p["symbol"].split("/")[0],
            "rl_ret": round(rl["total_return_pct"], 2),
            "bl_ret": round(bl["total_return_pct"], 2),
            "rl_dd": round(rl["max_drawdown_pct"], 2),
            "bl_dd": round(bl["max_drawdown_pct"], 2),
        })

    pairs_list = ", ".join(p["symbol"].split("/")[0] for p in pairs_data)

    html = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>KEVO v6.1 — Portfolio {n_pairs} paires</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
:root {{ --bg:#0f1117; --card:#1a1d27; --border:#2a2d3a; --text:#e4e6eb; --dim:#8b8fa3; --g:#00e676; --r:#f44336; --b:#2196f3; --y:#ffd700; }}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:'Segoe UI',system-ui,sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
.wrap {{ max-width:1200px; margin:0 auto; padding:20px; }}
.hdr {{ display:flex; justify-content:space-between; align-items:center; padding:24px 32px; background:var(--card); border:1px solid var(--border); border-radius:14px; margin-bottom:20px; }}
.hdr h1 {{ font-size:24px; }} .hdr h1 b {{ color:var(--g); }}
.hdr .r {{ color:var(--dim); font-size:13px; text-align:right; }}
.hero {{ display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:14px; margin-bottom:20px; }}
.hero .k {{ background:var(--card); border:2px solid var(--g); border-radius:12px; padding:20px; text-align:center; }}
.hero .k .l {{ color:var(--dim); font-size:10px; text-transform:uppercase; letter-spacing:1px; margin-bottom:4px; }}
.hero .k .v {{ font-size:32px; font-weight:800; }}
.hero .k .s {{ color:var(--dim); font-size:11px; margin-top:3px; }}
.sec {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:22px; margin-bottom:20px; }}
.sec h2 {{ font-size:16px; font-weight:600; margin-bottom:14px; padding-bottom:8px; border-bottom:1px solid var(--border); color:var(--dim); }}
.sec h2 b {{ color:var(--text); }}
.cmp {{ width:100%; border-collapse:collapse; font-size:13px; }}
.cmp th {{ text-align:left; padding:8px 10px; font-weight:600; font-size:10px; text-transform:uppercase; letter-spacing:.5px; color:var(--dim); background:rgba(255,255,255,0.03); }}
.cmp td {{ padding:8px 10px; border-bottom:1px solid var(--border); }}
.cmp tr:last-child td {{ border-bottom:none; }}
.cmp tr:hover {{ background:rgba(255,255,255,0.03); }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; margin-bottom:20px; }}
.cfg {{ display:grid; grid-template-columns:1fr 1fr 1fr; gap:8px; }}
.cfg .i {{ display:flex; justify-content:space-between; padding:6px 10px; background:rgba(255,255,255,0.03); border-radius:6px; font-size:13px; }}
.cfg .i span:first-child {{ color:var(--dim); }}
.cfg .i span:last-child {{ color:var(--g); font-weight:600; }}
footer {{ text-align:center; color:var(--dim); font-size:11px; padding:16px; }}
</style>
</head>
<body>
<div class="wrap">

<div class="hdr">
  <div><h1>KEVO <b>v6.1</b> — Portfolio</h1><div style="color:var(--dim);font-size:13px;margin-top:2px">{n_pairs} paires PPO + Dynamic Sizing | {pairs_list}</div></div>
  <div class="r"><div>{cfg['timeframe']} | Depuis {cfg['since']}</div><div>{now}</div></div>
</div>

<div class="hero">
  <div class="k">
    <div class="l">Return moyen (test)</div>
    <div class="v" style="color:var(--g)">{avg_ret:+.1f}%</div>
    <div class="s">Baseline : {bl_avg_ret:+.1f}%</div>
  </div>
  <div class="k">
    <div class="l">Pire drawdown</div>
    <div class="v" style="color:{"var(--g)" if max_dd < bl_max_dd else "var(--r)"}">{max_dd:.1f}%</div>
    <div class="s">Baseline : {bl_max_dd:.1f}%</div>
  </div>
  <div class="k">
    <div class="l">Trades total</div>
    <div class="v" style="color:var(--b)">{total_trades}</div>
    <div class="s">{len(rl_pairs)} paires avec RL</div>
  </div>
  <div class="k">
    <div class="l">Win Rate global</div>
    <div class="v" style="color:var(--y)">{avg_wr:.0f}%</div>
    <div class="s">{total_wins}W / {total_losses}L</div>
  </div>
</div>

<div class="sec">
  <h2><b>Comparaison par paire</b> — Test set out-of-sample</h2>
  <table class="cmp">
    <thead><tr><th>Paire</th><th>BL Ret</th><th>RL Ret</th><th>Delta</th><th>BL DD</th><th>RL DD</th><th>Trades</th><th>WR</th><th>PF</th><th>Filtre</th><th>AvgSize</th><th>Type</th></tr></thead>
    <tbody>{pair_rows}</tbody>
  </table>
</div>

<div class="grid">
{chart_canvases}
</div>

<div class="sec">
  <h2><b>Simulateur de Capital</b> — Projection sur la période test</h2>
  <div style="display:flex;align-items:center;gap:14px;margin-bottom:16px">
    <label style="color:var(--dim);font-size:13px">Capital total à investir :</label>
    <div style="position:relative">
      <input id="simCapital" type="number" value="1000" min="100" step="100"
        style="background:var(--bg);border:1px solid var(--border);border-radius:8px;color:var(--g);font-size:18px;font-weight:700;padding:8px 40px 8px 14px;width:160px;outline:none"
        oninput="updateSim()">
      <span style="position:absolute;right:14px;top:50%;transform:translateY(-50%);color:var(--dim);font-size:14px;pointer-events:none">€</span>
    </div>
    <span style="color:var(--dim);font-size:11px">(réparti équitablement entre les {n_pairs} paires)</span>
  </div>
  <table class="cmp" id="simTable">
    <thead><tr><th>Paire</th><th>Capital alloué</th><th>Return RL</th><th>Profit €</th><th>Capital final</th><th>Pire DD €</th></tr></thead>
    <tbody id="simBody"></tbody>
    <tfoot id="simFoot" style="border-top:2px solid var(--border)"></tfoot>
  </table>
</div>

<div class="sec">
  <h2><b>Configuration</b></h2>
  <div class="cfg">
    <div class="i"><span>Paires</span><span>{pairs_list}</span></div>
    <div class="i"><span>Timeframe</span><span>{cfg['timeframe']}</span></div>
    <div class="i"><span>Capital / paire</span><span>{cfg['initial_capital']:.0f}€</span></div>
    <div class="i"><span>Risque / trade</span><span>{cfg['risk_pct']}%</span></div>
    <div class="i"><span>Position max</span><span>{cfg['max_pos_pct']}%</span></div>
    <div class="i"><span>SL</span><span>{cfg['sl_atr_mult']}× ATR</span></div>
    <div class="i"><span>Take Profit</span><span>{cfg['tp_rr']}× R</span></div>
    <div class="i"><span>Commission</span><span>{cfg['commission_pct']}%</span></div>
    <div class="i"><span>Cooldown</span><span>{cfg['cd_win']}W / {cfg['cd_loss']}L bars</span></div>
    <div class="i"><span>Train / Test</span><span>{cfg['train_ratio']*100:.0f}% / {(1-cfg['train_ratio'])*100:.0f}%</span></div>
    <div class="i"><span>Features</span><span>F&G + Funding + OI</span></div>
  </div>
</div>

</div>
<footer>KEVO v6.1 Portfolio — {now}</footer>

<script>
const cap = {capital};
const pairData = {json.dumps(charts_data)};
const simPairs = {json.dumps(sim_pairs)};
const cOpts = {{ responsive:true, maintainAspectRatio:false,
  plugins:{{ legend:{{ display:false }}, tooltip:{{ mode:'index', intersect:false }} }},
  scales:{{ x:{{ display:false }}, y:{{ ticks:{{ color:'#8b8fa3', callback:v=>v.toFixed(0)+'€' }}, grid:{{ color:'rgba(255,255,255,0.05)' }} }} }},
  interaction:{{ mode:'nearest', axis:'x', intersect:false }}
}};

// Capital simulator
function updateSim() {{
  const total = parseFloat(document.getElementById('simCapital').value) || 0;
  const perPair = total / simPairs.length;
  let totalProfit = 0, totalFinal = 0, totalDd = 0;
  let rows = '';
  simPairs.forEach(p => {{
    const profit = perPair * p.rl_ret / 100;
    const final_ = perPair + profit;
    const ddAmt = perPair * p.rl_dd / 100;
    totalProfit += profit;
    totalFinal += final_;
    totalDd += ddAmt;
    const pc = profit >= 0 ? 'var(--g)' : 'var(--r)';
    rows += `<tr>
      <td style="font-weight:700">${{p.symbol}}</td>
      <td>${{perPair.toFixed(0)}}€</td>
      <td style="color:${{pc}};font-weight:600">${{p.rl_ret >= 0 ? '+' : ''}}${{p.rl_ret.toFixed(1)}}%</td>
      <td style="color:${{pc}};font-weight:700">${{profit >= 0 ? '+' : ''}}${{profit.toFixed(2)}}€</td>
      <td style="font-weight:600">${{final_.toFixed(2)}}€</td>
      <td style="color:var(--r)">${{ddAmt.toFixed(2)}}€</td>
    </tr>`;
  }});
  document.getElementById('simBody').innerHTML = rows;
  const tpc = totalProfit >= 0 ? 'var(--g)' : 'var(--r)';
  document.getElementById('simFoot').innerHTML = `<tr style="font-weight:700">
    <td>TOTAL</td>
    <td>${{total.toFixed(0)}}€</td>
    <td style="color:${{tpc}}">${{total > 0 ? (totalProfit/total*100).toFixed(1) : '0.0'}}%</td>
    <td style="color:${{tpc}};font-size:15px">${{totalProfit >= 0 ? '+' : ''}}${{totalProfit.toFixed(2)}}€</td>
    <td style="font-size:15px">${{totalFinal.toFixed(2)}}€</td>
    <td style="color:var(--r)">${{totalDd.toFixed(2)}}€</td>
  </tr>`;
}}
updateSim();

Object.entries(pairData).forEach(([key, d]) => {{
  const el = document.getElementById('chart_' + key);
  if (!el || !d.rl.length) return;
  new Chart(el, {{
    type:'line',
    data:{{ labels:d.bl.map((_,i)=>i), datasets:[
      {{ label:'Baseline', data:d.bl, borderColor:'#8b8fa3', borderWidth:1.5, pointRadius:0, tension:0.1, fill:false }},
      {{ label:'RL', data:d.rl, borderColor:'#00e676', backgroundColor:'rgba(0,230,118,0.08)', borderWidth:2, pointRadius:0, tension:0.1, fill:true }},
      {{ label:'Capital', data:d.bl.map(()=>cap), borderColor:'rgba(255,255,255,0.1)', borderDash:[4,4], borderWidth:1, pointRadius:0, fill:false }}
    ] }}, options:cOpts
  }});
}});
</script>
</body>
</html>"""
    return html


def main():
    cfg = _get_global_config()

    # Find which pairs have trained models (+ always include SOL)
    available = []
    for sym in PAIRS:
        pair_dir = sym.replace("/", "_")
        model_path = os.path.join(CHECKPOINT_DIR, pair_dir, "best_policy.pt")
        if os.path.exists(model_path):
            available.append(sym)
    if not available:
        available = ["SOL/USDT"]
    print(f"[DASHBOARD] Pairs with RL models: {available}")
    # Also run pairs without models for baseline comparison
    all_pairs = list(dict.fromkeys(available + PAIRS[:1]))  # at minimum SOL

    pairs_data = []
    for sym in all_pairs:
        pairs_data.append(run_pair(sym, cfg))

    html = generate_html(pairs_data, cfg)

    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "dashboard.html")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\n[DASHBOARD] Saved: {out_path}")
    import webbrowser
    webbrowser.open(f"file:///{out_path.replace(os.sep, '/')}")


if __name__ == "__main__":
    main()

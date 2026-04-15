"""Quick diagnostic: run baseline with Pine's exact params and dump trade details."""
import sys
sys.path.insert(0, ".")

from data_fetcher import fetch_ohlcv
from indicators import compute_indicators
from kevo_signals import generate_signals
from environment import KEVOTradingEnv
from train import _run_baseline

# Fetch full data
df = fetch_ohlcv()
df = compute_indicators(df)
df = generate_signals(df)

print(f"Total bars: {len(df)}")
print(f"Signals: L={int(df['signal_long'].sum())} S={int(df['signal_short'].sum())} Total={int((df['signal'] != 0).sum())}")

# Run baseline with Pine's EXACT defaults
env = KEVOTradingEnv(
    df,
    initial_capital=100.0,
    risk_pct=3.0,          # Pine default
    sl_atr_mult=1.5,       # Pine default
    sl_max_pct=8.0,        # Pine default
    commission_pct=0.1,    # Pine default
    max_position_pct=50.0, # Pine default
    dd_penalty_lambda=0,
    dd_threshold=1.0,
    cd_win=4,
    cd_loss=8,
)

results = _run_baseline(env)

print(f"\n=== BASELINE (Pine params: risk=3%, max_pos=50%, sl_atr=1.5) ===")
print(f"Return: {results['total_return_pct']:+.1f}%")
print(f"MaxDD:  {results['max_drawdown_pct']:.1f}%")
print(f"Trades: {results['n_trades']}")
print(f"WR:     {results['win_rate']:.0f}%")
print(f"PF:     {results['profit_factor']:.2f}")

# Dump all trades
print(f"\n{'#':>3} {'Side':>5} {'Entry':>10} {'Exit':>10} {'PnL%':>8} {'Reason':>10}")
print("-" * 55)
wins = 0
losses = 0
total_win_pnl = 0.0
total_loss_pnl = 0.0
for i, t in enumerate(env.trades):
    side = "LONG" if t["side"] == 1 else "SHORT"
    pnl_pct = t["pnl_pct"]
    if pnl_pct > 0:
        wins += 1
        total_win_pnl += pnl_pct
    else:
        losses += 1
        total_loss_pnl += pnl_pct
    print(f"{i+1:3d} {side:>5} {t['entry_price']:10.2f} {t['exit_price']:10.2f} {pnl_pct:+8.2f}% {t['reason']:>10}")

print(f"\nWins: {wins} (avg {total_win_pnl/max(wins,1):.2f}%)")
print(f"Losses: {losses} (avg {total_loss_pnl/max(losses,1):.2f}%)")
print(f"Total PnL: {total_win_pnl + total_loss_pnl:+.2f}%")

# Sweep tp_rr to find optimal value
print(f"\n{'TP_RR':<10} {'Return':>8} {'MaxDD':>8} {'Trades':>7} {'WR':>5} {'PF':>6} {'TPs':>5} {'SLs':>5}")
print("-" * 70)
for tp_rr in [0, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]:
    dfv = fetch_ohlcv()
    dfv = compute_indicators(dfv)
    dfv = generate_signals(dfv)
    envv = KEVOTradingEnv(dfv, initial_capital=100.0, risk_pct=3.0, sl_atr_mult=1.5,
                          sl_max_pct=8.0, commission_pct=0.1, max_position_pct=50.0,
                          dd_penalty_lambda=0, dd_threshold=1.0, cd_win=4, cd_loss=8,
                          tp_rr=tp_rr)
    rv = _run_baseline(envv)
    n_tp = sum(1 for t in envv.trades if t["reason"] == "tp")
    n_sl = sum(1 for t in envv.trades if t["reason"] == "trail_sl")
    label = "Trail only" if tp_rr == 0 else f"{tp_rr}×R"
    print(f"{label:<10} {rv['total_return_pct']:+7.1f}% {rv['max_drawdown_pct']:7.1f}% {rv['n_trades']:7d} {rv['win_rate']:4.0f}% {rv['profit_factor']:5.2f} {n_tp:5d} {n_sl:5d}")

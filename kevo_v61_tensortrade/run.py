"""
KEVO v6.1 — Main Entry Point
Run the full pipeline: fetch data → compute indicators → train RL → backtest → visualize.

Usage:
    python run.py                    # Full pipeline (train + eval + charts)
    python run.py --eval-only        # Skip training, load saved model
    python run.py --episodes 500     # Custom episode count
    python run.py --since 2022-01-01 # Custom start date
"""

import argparse
import os
import sys

# Add parent dir to path for imports
sys.path.insert(0, os.path.dirname(__file__))

# Load .env config (pip install python-dotenv)
try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass  # dotenv not installed, use CLI args only

def _env(key, default, cast=str):
    """Read from env with type casting, fallback to default."""
    val = os.environ.get(key)
    if val is None:
        return default
    if cast == bool:
        return val.lower() in ("true", "1", "yes")
    return cast(val)

from data_fetcher import fetch_ohlcv
from indicators import compute_indicators
from kevo_signals import generate_signals, count_signals
from alt_data import merge_alt_data
from train import train_simple, prepare_data
from visualize import (
    plot_equity_comparison,
    plot_trades_on_chart,
    plot_training_progress,
    print_comparison_table,
)


def main():
    parser = argparse.ArgumentParser(description="KEVO v6.1 — RL Signal Filter")
    parser.add_argument("--symbol", default=_env("SYMBOL", "SOL/USDT"), help="Trading pair")
    parser.add_argument("--timeframe", default=_env("TIMEFRAME", "4h"), help="Candle timeframe")
    parser.add_argument("--since", default=_env("SINCE", "2023-01-01"), help="Start date YYYY-MM-DD")
    parser.add_argument("--episodes", type=int, default=_env("EPISODES", 1000, int), help="Training episodes")
    parser.add_argument("--dd-lambda", type=float, default=_env("DD_LAMBDA", 1.0, float), help="DD penalty weight")
    parser.add_argument("--dd-threshold", type=float, default=_env("DD_THRESHOLD", 0.10, float), help="DD threshold before penalty")
    parser.add_argument("--lr", type=float, default=_env("LEARNING_RATE", 3e-4, float), help="Learning rate")
    parser.add_argument("--risk-pct", type=float, default=_env("RISK_PCT", 3.0, float), help="Risk per trade (pct of equity)")
    parser.add_argument("--max-pos-pct", type=float, default=_env("MAX_POSITION_PCT", 50.0, float), help="Max position size (pct of equity)")
    parser.add_argument("--initial-capital", type=float, default=_env("INITIAL_CAPITAL", 100.0, float), help="Initial capital (EUR)")
    parser.add_argument("--sl-atr-mult", type=float, default=_env("SL_ATR_MULT", 1.5, float), help="SL ATR multiplier")
    parser.add_argument("--commission-pct", type=float, default=_env("COMMISSION_PCT", 0.1, float), help="Commission pct")
    parser.add_argument("--cd-win", type=int, default=_env("CD_WIN", 4, int), help="Cooldown bars after win")
    parser.add_argument("--cd-loss", type=int, default=_env("CD_LOSS", 8, int), help="Cooldown bars after loss")
    parser.add_argument("--tp-rr", type=float, default=_env("TP_RR", 3.0, float), help="TP at N x R (0=disabled)")
    parser.add_argument("--train-ratio", type=float, default=_env("TRAIN_RATIO", 0.7, float), help="Train/test split ratio")
    parser.add_argument("--eval-only", action="store_true", help="Skip training, load saved model")
    parser.add_argument("--no-charts", action="store_true", help="Skip chart generation")
    args = parser.parse_args()

    print("=" * 65)
    print("  KEVO v6.1 — RL-Filtered Pure Trend Strategy")
    print("  SOL/USDT 4H | TensorTrade-inspired RL Pipeline")
    print("=" * 65)

    # ── 1. Data ──
    print("\n[1/5] Fetching and preparing data...")
    train_df, test_df = prepare_data(
        symbol=args.symbol,
        timeframe=args.timeframe,
        since=args.since,
        train_ratio=args.train_ratio,
    )

    print(f"\n[DATA] Train signal summary: {count_signals(train_df)}")
    print(f"[DATA] Test signal summary:  {count_signals(test_df)}")

    # ── 2. Train ──
    if not args.eval_only:
        print(f"\n[2/5] Training RL agent ({args.episodes} episodes)...")
        output = train_simple(
            train_df,
            test_df,
            n_episodes=args.episodes,
            dd_penalty_lambda=args.dd_lambda,
            dd_threshold=args.dd_threshold,
            learning_rate=args.lr,
            risk_pct=args.risk_pct,
            max_position_pct=args.max_pos_pct,
            initial_capital=args.initial_capital,
            sl_atr_mult=args.sl_atr_mult,
            commission_pct=args.commission_pct,
            cd_win=args.cd_win,
            cd_loss=args.cd_loss,
            tp_rr=args.tp_rr,
        )
    else:
        print("\n[2/5] Skipping training (--eval-only)")
        # TODO: load saved model and run eval
        print("[ERROR] --eval-only not yet implemented. Run without flag.")
        return

    # ── 2b. Full-period baseline (compare with Pine Script) ──
    from environment import KEVOTradingEnv
    from train import _run_baseline

    full_df = fetch_ohlcv(symbol=args.symbol, timeframe=args.timeframe, since=args.since)
    full_df = compute_indicators(full_df)
    full_df = generate_signals(full_df)
    full_df = merge_alt_data(full_df, since=args.since, symbol=args.symbol)
    full_env = KEVOTradingEnv(full_df, dd_penalty_lambda=0, dd_threshold=1.0,
                               initial_capital=args.initial_capital,
                               risk_pct=args.risk_pct, max_position_pct=args.max_pos_pct,
                               sl_atr_mult=args.sl_atr_mult, commission_pct=args.commission_pct,
                               cd_win=args.cd_win, cd_loss=args.cd_loss,
                               tp_rr=args.tp_rr)
    full_bl = _run_baseline(full_env)
    print(f"\n[FULL PERIOD] v6 baseline on ALL data ({len(full_df)} bars):")
    print(f"  Return: {full_bl['total_return_pct']:+.1f}% | MaxDD: {full_bl['max_drawdown_pct']:.1f}% | "
          f"Trades: {full_bl['n_trades']} | WR: {full_bl['win_rate']:.0f}% | PF: {full_bl['profit_factor']:.2f}")

    # ── 3. Compare (test set) ──
    print("\n[3/5] Comparing v6 baseline vs v6.1 RL-filtered (test set)...")
    bl = output["test_baseline"]
    rl = output["test_rl"]
    print_comparison_table(bl, rl)

    # ── 4. Visualize ──
    if not args.no_charts:
        print("\n[4/5] Generating charts...")

        # Full data for chart (test set)
        full_test_df = fetch_ohlcv(symbol=args.symbol, timeframe=args.timeframe, since=args.since)
        full_test_df = compute_indicators(full_test_df)
        full_test_df = generate_signals(full_test_df)
        full_test_df = merge_alt_data(full_test_df, since=args.since, symbol=args.symbol)
        split_idx = int(len(full_test_df) * args.train_ratio)
        chart_df = full_test_df.iloc[split_idx:].reset_index(drop=True)

        plot_equity_comparison(bl, rl)
        plot_trades_on_chart(chart_df, rl, title="KEVO v6.1 RL — Trades on Chart")
        plot_training_progress(output["training_log"])
    else:
        print("\n[4/5] Skipping charts (--no-charts)")

    # ── 5. Summary ──
    print("\n[5/5] Done!")
    print(f"\n  v6  Return: {bl['total_return_pct']:+.1f}%  |  MaxDD: {bl['max_drawdown_pct']:.1f}%")
    print(f"  v6.1 Return: {rl['total_return_pct']:+.1f}%  |  MaxDD: {rl['max_drawdown_pct']:.1f}%")

    dd_improvement = bl["max_drawdown_pct"] - rl["max_drawdown_pct"]
    ret_delta = rl["total_return_pct"] - bl["total_return_pct"]
    print(f"\n  DD Reduction: {dd_improvement:+.1f}pp")
    print(f"  Return Delta: {ret_delta:+.1f}pp")
    print(f"  Filter Rate:  {rl['filter_rate']:.0f}% of signals skipped by RL agent")

    print("\n  Charts saved in: results/")
    print("  Model saved in:  checkpoints/")
    print()


if __name__ == "__main__":
    main()

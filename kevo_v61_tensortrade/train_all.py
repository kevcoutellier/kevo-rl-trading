"""
KEVO v6.1 — Train all pairs sequentially.
Each pair gets its own RL agent saved in checkpoints/{PAIR}/.

Usage:
    python train_all.py                  # train all 5 pairs, 200 episodes each
    python train_all.py --episodes 500   # more episodes
    python train_all.py --pairs SOL/USDT ETH/USDT  # specific pairs only
"""

import argparse
import time
from train import prepare_data, train_simple

PAIRS = [
    "SOL/USDT",
    "ETH/USDT",
    "AVAX/USDT",
    "SUI/USDT",
    "WIF/USDT",
    "NEAR/USDT",
]


def main():
    parser = argparse.ArgumentParser(description="Train KEVO v6.1 RL for multiple pairs")
    parser.add_argument("--pairs", nargs="+", default=PAIRS, help="Pairs to train")
    parser.add_argument("--episodes", type=int, default=200, help="Episodes per pair")
    parser.add_argument("--since", default="2022-01-01")
    args = parser.parse_args()

    total_t0 = time.time()
    results = {}

    for i, symbol in enumerate(args.pairs, 1):
        print(f"\n{'='*60}")
        print(f"  [{i}/{len(args.pairs)}] Training {symbol}")
        print(f"{'='*60}\n")

        t0 = time.time()
        train_df, test_df = prepare_data(symbol=symbol, since=args.since)
        output = train_simple(
            train_df,
            test_df,
            symbol=symbol,
            n_episodes=args.episodes,
            dd_penalty_lambda=2.0,
            dd_threshold=0.10,
        )

        bl = output["test_baseline"]
        rl = output["test_rl"]
        elapsed = time.time() - t0

        results[symbol] = {
            "bl_return": bl["total_return_pct"],
            "bl_dd": bl["max_drawdown_pct"],
            "rl_return": rl["total_return_pct"],
            "rl_dd": rl["max_drawdown_pct"],
            "rl_trades": rl["n_trades"],
            "rl_wr": rl["win_rate"],
            "rl_pf": rl["profit_factor"],
            "time": elapsed,
        }
        print(f"\n  {symbol} done in {elapsed:.0f}s")

    # Summary
    total_elapsed = time.time() - total_t0
    print(f"\n\n{'='*70}")
    print(f"  SUMMARY — {len(args.pairs)} pairs trained in {total_elapsed:.0f}s")
    print(f"{'='*70}")
    print(f"\n{'Pair':<12} {'BL Return':>10} {'RL Return':>10} {'RL DD':>8} {'Trades':>7} {'WR':>6} {'PF':>6}")
    print("-" * 70)
    for sym, r in results.items():
        print(f"{sym:<12} {r['bl_return']:>+9.1f}% {r['rl_return']:>+9.1f}% {r['rl_dd']:>7.1f}% {r['rl_trades']:>7} {r['rl_wr']:>5.0f}% {r['rl_pf']:>5.2f}")

    # Combined portfolio estimate (equal allocation)
    n = len(results)
    if n > 0:
        avg_ret = sum(r["rl_return"] for r in results.values()) / n
        max_dd = max(r["rl_dd"] for r in results.values())
        avg_wr = sum(r["rl_wr"] for r in results.values()) / n
        print(f"\n{'PORTFOLIO':<12} {'':>10} {avg_ret:>+9.1f}% {max_dd:>7.1f}% {'':>7} {avg_wr:>5.0f}%")
        print(f"  (equal weight, worst-case DD)")


if __name__ == "__main__":
    main()

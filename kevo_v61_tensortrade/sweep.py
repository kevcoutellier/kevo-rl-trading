"""
KEVO v6.1 — Hyperparameter Sweep
Tests different risk%, SL, TP combinations per pair.
Uses early stopping from train.py.

Usage:
    python sweep.py                          # sweep all pairs
    python sweep.py --pairs SOL/USDT         # single pair
    python sweep.py --episodes 300           # more episodes per config
"""

import argparse
import time
import json
import os
import shutil
import numpy as np
from datetime import datetime
from train import prepare_data, train_simple

PAIRS = ["SOL/USDT", "ETH/USDT", "AVAX/USDT", "SUI/USDT", "WIF/USDT", "NEAR/USDT"]
SEEDS = [42, 123, 456]
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")

# HP grid — small but targeted
HP_GRID = [
    {"risk_pct": 3.0, "sl_atr_mult": 1.5, "tp_rr": 6.0},   # current default
    {"risk_pct": 5.0, "sl_atr_mult": 1.5, "tp_rr": 6.0},   # more aggressive risk
    {"risk_pct": 3.0, "sl_atr_mult": 1.0, "tp_rr": 6.0},   # tighter SL
    {"risk_pct": 3.0, "sl_atr_mult": 2.0, "tp_rr": 6.0},   # wider SL
    {"risk_pct": 5.0, "sl_atr_mult": 1.0, "tp_rr": 6.0},   # aggressive + tight SL
    {"risk_pct": 5.0, "sl_atr_mult": 1.5, "tp_rr": 4.0},   # aggressive + lower TP
    {"risk_pct": 3.0, "sl_atr_mult": 1.5, "tp_rr": 4.0},   # lower TP
    {"risk_pct": 5.0, "sl_atr_mult": 2.0, "tp_rr": 8.0},   # wide SL + high TP
]


def main():
    parser = argparse.ArgumentParser(description="KEVO v6.1 HP Sweep")
    parser.add_argument("--pairs", nargs="+", default=PAIRS)
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--since", default="2022-01-01")
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS,
                        help="Seeds for multi-seed training (default: 42 123 456)")
    args = parser.parse_args()
    n_seeds = len(args.seeds)

    total_t0 = time.time()
    all_results = {}

    for sym in args.pairs:
        print(f"\n{'='*70}")
        print(f"  SWEEP: {sym} — {len(HP_GRID)} configs × {n_seeds} seeds")
        print(f"{'='*70}")

        train_df, test_df = prepare_data(symbol=sym, since=args.since)
        best_config = None
        best_score = -np.inf
        pair_results = []

        pair_dir = os.path.join(CHECKPOINT_DIR, sym.replace("/", "_"))
        os.makedirs(pair_dir, exist_ok=True)
        best_ckpt_path = os.path.join(pair_dir, "best_policy.pt")

        for i, hp in enumerate(HP_GRID):
            label = f"R{hp['risk_pct']}% SL{hp['sl_atr_mult']}x TP{hp['tp_rr']}x"
            print(f"\n  [{i+1}/{len(HP_GRID)}] {label}")

            cfg_best_score = -np.inf
            cfg_best_result = None

            for si, seed in enumerate(args.seeds):
                if n_seeds > 1:
                    print(f"    seed {seed} ({si+1}/{n_seeds})", end=" ", flush=True)

                t0 = time.time()
                output = train_simple(
                    train_df, test_df,
                    symbol=sym,
                    n_episodes=args.episodes,
                    dd_penalty_lambda=2.0,
                    dd_threshold=0.10,
                    risk_pct=hp["risk_pct"],
                    sl_atr_mult=hp["sl_atr_mult"],
                    tp_rr=hp["tp_rr"],
                    max_size_mult=2.0,
                    dd_sizing_cap=0.15,
                    seed=seed,
                    verbose=(n_seeds == 1),
                )
                elapsed = time.time() - t0

                rl = output["test_rl"]
                bl = output["test_baseline"]
                score = rl["total_return_pct"] - rl["max_drawdown_pct"] * 1.5

                if n_seeds > 1:
                    print(f"→ {rl['total_return_pct']:+.1f}% DD {rl['max_drawdown_pct']:.1f}% Score {score:+.1f} ({elapsed:.0f}s)")

                if score > cfg_best_score:
                    cfg_best_score = score
                    cfg_best_result = {
                        "hp": hp,
                        "label": label,
                        "seed": seed,
                        "rl_return": rl["total_return_pct"],
                        "rl_dd": rl["max_drawdown_pct"],
                        "rl_trades": rl["n_trades"],
                        "rl_wr": rl["win_rate"],
                        "rl_pf": rl["profit_factor"],
                        "bl_return": bl["total_return_pct"],
                        "score": score,
                        "time": elapsed,
                    }
                    # Save this seed's checkpoint as config best
                    if os.path.exists(best_ckpt_path):
                        shutil.copy2(best_ckpt_path, os.path.join(pair_dir, "cfg_best.pt"))
                else:
                    # Restore previous config best (overwritten by train_simple)
                    cfg_best_pt = os.path.join(pair_dir, "cfg_best.pt")
                    if os.path.exists(cfg_best_pt):
                        shutil.copy2(cfg_best_pt, best_ckpt_path)

            # Best result across all seeds for this config
            result = cfg_best_result
            pair_results.append(result)
            seed_note = f" (seed {result['seed']})" if n_seeds > 1 else ""
            print(f"  → {label}: RL {result['rl_return']:+.1f}% | DD {result['rl_dd']:.1f}% | Score {result['score']:+.1f}{seed_note} | {result['time']:.0f}s")

            # Clean up config temp file
            cfg_best_pt = os.path.join(pair_dir, "cfg_best.pt")

            if result["score"] > best_score:
                best_score = result["score"]
                best_config = result
                # Save as overall best for this pair
                if os.path.exists(cfg_best_pt):
                    shutil.copy2(cfg_best_pt, os.path.join(pair_dir, "sweep_best.pt"))
                elif os.path.exists(best_ckpt_path):
                    shutil.copy2(best_ckpt_path, os.path.join(pair_dir, "sweep_best.pt"))
            else:
                # Restore previous overall best
                sweep_best = os.path.join(pair_dir, "sweep_best.pt")
                if os.path.exists(sweep_best):
                    shutil.copy2(sweep_best, best_ckpt_path)

            # Clean up config temp
            if os.path.exists(cfg_best_pt):
                os.remove(cfg_best_pt)

        # Clean up temp file and save best HP config
        sweep_best = os.path.join(pair_dir, "sweep_best.pt")
        if os.path.exists(sweep_best):
            shutil.copy2(sweep_best, best_ckpt_path)
            os.remove(sweep_best)

        # Save best HP config alongside checkpoint
        with open(os.path.join(pair_dir, "config.json"), "w") as f:
            json.dump(best_config["hp"], f, indent=2)

        all_results[sym] = {
            "best": best_config,
            "all": pair_results,
        }

        print(f"\n  ★ BEST for {sym}: {best_config['label']}")
        print(f"    Return: {best_config['rl_return']:+.1f}% | DD: {best_config['rl_dd']:.1f}% | Score: {best_score:+.1f}")

    # Summary
    total_elapsed = time.time() - total_t0
    seed_str = f" × {n_seeds} seeds" if n_seeds > 1 else ""
    print(f"\n\n{'='*70}")
    print(f"  SWEEP SUMMARY — {len(args.pairs)} pairs × {len(HP_GRID)} configs{seed_str} in {total_elapsed:.0f}s")
    print(f"{'='*70}")
    print(f"\n{'Pair':<12} {'Best Config':<24} {'Return':>8} {'DD':>6} {'Trades':>7} {'WR':>5} {'PF':>5}")
    print("-" * 70)
    for sym, data in all_results.items():
        b = data["best"]
        print(f"{sym:<12} {b['label']:<24} {b['rl_return']:>+7.1f}% {b['rl_dd']:>5.1f}% {b['rl_trades']:>7} {b['rl_wr']:>4.0f}% {b['rl_pf']:>4.2f}")

    # Save results (overwrite current)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "sweep_results.json")
    json_results = {}
    for sym, data in all_results.items():
        json_results[sym] = {
            "best": {k: v for k, v in data["best"].items()},
            "all": [{k: v for k, v in r.items()} for r in data["all"]],
        }
    with open(out_path, "w") as f:
        json.dump(json_results, f, indent=2)
    print(f"\n[SAVED] {out_path}")

    # Append to history log (never overwritten)
    history_path = os.path.join(RESULTS_DIR, "history.jsonl")
    history_entry = {
        "timestamp": datetime.now().isoformat(),
        "since": args.since,
        "episodes": args.episodes,
        "seeds": args.seeds,
        "pairs": {},
    }
    for sym, data in all_results.items():
        b = data["best"]
        history_entry["pairs"][sym] = {
            "config": b["label"],
            "seed": b.get("seed"),
            "return": b["rl_return"],
            "dd": b["rl_dd"],
            "trades": b["rl_trades"],
            "wr": b["rl_wr"],
            "pf": b["rl_pf"],
            "score": b["score"],
        }
    with open(history_path, "a") as f:
        f.write(json.dumps(history_entry) + "\n")
    print(f"[HISTORY] Appended to {history_path}")


if __name__ == "__main__":
    main()

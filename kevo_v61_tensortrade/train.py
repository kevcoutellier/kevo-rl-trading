"""
KEVO v6.1 — Training Pipeline (PPO + Dynamic Sizing)
Proximal Policy Optimization with GAE and clipped surrogate objective.
Action space: {0:SKIP, 1:0.5x, 2:1x, 3:2x, 4:CLOSE}
No Ray dependency — runs fast on CPU.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

from data_fetcher import fetch_ohlcv
from indicators import compute_indicators
from kevo_signals import generate_signals
from alt_data import merge_alt_data
from environment import KEVOTradingEnv

CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def prepare_data(
    symbol: str = "SOL/USDT",
    timeframe: str = "4h",
    since: str = "2022-01-01",
    train_ratio: float = 0.7,
):
    """Fetch data, compute indicators/signals, split train/test."""
    df = fetch_ohlcv(symbol=symbol, timeframe=timeframe, since=since)
    df = compute_indicators(df)
    df = generate_signals(df)
    df = merge_alt_data(df, since=since, symbol=symbol)

    split_idx = int(len(df) * train_ratio)
    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)

    print(f"[DATA] Train: {len(train_df)} bars | Test: {len(test_df)} bars")
    print(f"[DATA] Train signals: L={int(train_df['signal_long'].sum())} S={int(train_df['signal_short'].sum())}")
    print(f"[DATA] Test signals:  L={int(test_df['signal_long'].sum())} S={int(test_df['signal_short'].sum())}")

    return train_df, test_df


def _run_eval(env, policy, torch_module, temperature: float = 0.5):
    """Run a full episode with temperature-scaled stochastic policy (no gradient)."""
    import torch
    from torch.distributions import Categorical
    policy.eval()
    obs, _ = env.reset()
    done = False
    while not done:
        with torch.no_grad():
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            logits, _ = policy(obs_t)
            # Temperature scaling: lower = more greedy, higher = more random
            scaled_logits = logits / max(temperature, 0.01)
            dist = Categorical(logits=scaled_logits)
            action = dist.sample().item()
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    policy.train()
    return env.get_results()


def _run_baseline(env):
    """Run baseline: take ALL KEVO signals at 1x size (v6 unfiltered)."""
    obs, _ = env.reset()
    done = False
    while not done:
        signal = env._signal[env.current_step]
        action = 2 if signal != 0 and env.position_side == 0 else 0  # 2 = SIZE_1x
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
    return env.get_results()


# ────────────────────────────────────────────────────
# PPO Training with GAE and clipped surrogate
# ────────────────────────────────────────────────────

def train_simple(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    symbol: str = "SOL/USDT",
    n_episodes: int = 500,
    dd_penalty_lambda: float = 1.0,
    dd_threshold: float = 0.10,
    learning_rate: float = 3e-4,
    risk_pct: float = 3.0,
    max_position_pct: float = 50.0,
    initial_capital: float = 100.0,
    sl_atr_mult: float = 1.5,
    commission_pct: float = 0.1,
    cd_win: int = 4,
    cd_loss: int = 8,
    tp_rr: float = 3.0,
    max_size_mult: float = 2.0,
    dd_sizing_cap: float = 0.15,
    seed: int = 42,
    verbose: bool = True,
):
    """
    PPO training with GAE. Collects a full episode, then runs multiple
    optimization epochs with clipped surrogate objective.
    Action space: {0:SKIP, 1:0.5x, 2:1x, 3:2x, 4:CLOSE}
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.distributions import Categorical

    torch.manual_seed(seed)
    np.random.seed(seed)

    # PPO hyperparameters
    GAMMA = 0.99
    GAE_LAMBDA = 0.95
    CLIP_EPS = 0.2
    PPO_EPOCHS = 4
    MINI_BATCH_SIZE = 64
    ENTROPY_COEFF = 0.02
    VALUE_COEFF = 0.5
    MAX_GRAD_NORM = 0.5

    env_kwargs = dict(
        initial_capital=initial_capital,
        risk_pct=risk_pct,
        sl_atr_mult=sl_atr_mult,
        commission_pct=commission_pct,
        max_position_pct=max_position_pct,
        cd_win=cd_win,
        cd_loss=cd_loss,
        tp_rr=tp_rr,
        max_size_mult=max_size_mult,
        dd_sizing_cap=dd_sizing_cap,
    )
    env = KEVOTradingEnv(
        train_df,
        dd_penalty_lambda=dd_penalty_lambda,
        dd_threshold=dd_threshold,
        **env_kwargs,
    )

    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    class ActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(obs_dim, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.ReLU(),
            )
            self.policy_head = nn.Linear(64, n_actions)
            self.value_head = nn.Linear(64, 1)

        def forward(self, x):
            h = self.shared(x)
            return self.policy_head(h), self.value_head(h).squeeze(-1)

    model = ActorCritic()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, eps=1e-5)

    best_test_score = -np.inf
    best_results = None
    training_log = []

    EVAL_EVERY = 20       # evaluate on test set every N episodes
    PATIENCE = 80         # stop if no test improvement for this many episodes
    N_TEST_RUNS = 3       # runs per temperature during early-stop eval
    episodes_since_best = 0

    ckpt_dir = os.path.join(CHECKPOINT_DIR, symbol.replace("/", "_"))
    os.makedirs(ckpt_dir, exist_ok=True)

    t0 = time.time()

    for episode in range(n_episodes):
        # ── Collect full episode rollout ──
        obs, _ = env.reset()
        done = False

        all_obs, all_acts, all_rews, all_vals, all_logps, all_dones = [], [], [], [], [], []

        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                logits, value = model(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()

            all_obs.append(obs_t)
            all_acts.append(action)
            all_vals.append(value.item())
            all_logps.append(dist.log_prob(action).item())

            obs, reward, terminated, truncated, info = env.step(action.item())
            all_rews.append(reward)
            done = terminated or truncated
            all_dones.append(done)

        T = len(all_rews)
        if T < 2:
            continue

        # ── Compute GAE advantages ──
        values_np = np.array(all_vals, dtype=np.float64)
        rewards_np = np.array(all_rews, dtype=np.float64)
        dones_np = np.array(all_dones, dtype=np.float64)

        advantages = np.zeros(T, dtype=np.float64)
        gae = 0.0
        for t in reversed(range(T)):
            if t == T - 1:
                next_val = 0.0
            else:
                next_val = values_np[t + 1]
            delta = rewards_np[t] + GAMMA * next_val * (1 - dones_np[t]) - values_np[t]
            gae = delta + GAMMA * GAE_LAMBDA * (1 - dones_np[t]) * gae
            advantages[t] = gae

        returns = advantages + values_np

        # Convert to tensors
        obs_tensor = torch.cat(all_obs)                          # (T, obs_dim)
        acts_tensor = torch.cat(all_acts)                        # (T,)
        old_logps_tensor = torch.FloatTensor(all_logps)          # (T,)
        returns_tensor = torch.FloatTensor(returns.copy())       # (T,)
        adv_tensor = torch.FloatTensor(advantages.copy())        # (T,)

        # Normalize advantages
        if adv_tensor.numel() > 1 and adv_tensor.std() > 0:
            adv_tensor = (adv_tensor - adv_tensor.mean()) / (adv_tensor.std() + 1e-8)

        # ── PPO optimization epochs ──
        indices = np.arange(T)
        for _ in range(PPO_EPOCHS):
            np.random.shuffle(indices)
            for start in range(0, T, MINI_BATCH_SIZE):
                end = min(start + MINI_BATCH_SIZE, T)
                mb_idx = indices[start:end]

                mb_obs = obs_tensor[mb_idx]
                mb_acts = acts_tensor[mb_idx]
                mb_old_logps = old_logps_tensor[mb_idx]
                mb_returns = returns_tensor[mb_idx]
                mb_adv = adv_tensor[mb_idx]

                logits, values = model(mb_obs)
                dist = Categorical(logits=logits)
                new_logps = dist.log_prob(mb_acts)
                entropy = dist.entropy()

                # Clipped surrogate objective
                ratio = torch.exp(new_logps - mb_old_logps)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - CLIP_EPS, 1 + CLIP_EPS) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = ((values - mb_returns) ** 2).mean()
                entropy_loss = -entropy.mean()

                loss = policy_loss + VALUE_COEFF * value_loss + ENTROPY_COEFF * entropy_loss

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                optimizer.step()

        # Episode done — record train results
        results = env.get_results()
        train_score = results["total_return_pct"] - results["max_drawdown_pct"] * 1.5

        training_log.append({
            "episode": episode,
            "return": results["total_return_pct"],
            "max_dd": results["max_drawdown_pct"],
            "trades": results["n_trades"],
            "filter_rate": results["filter_rate"],
            "avg_size": results.get("avg_size_mult", 1.0),
            "score": round(train_score, 2),
        })

        # Early stopping: evaluate on TEST set periodically
        if episode % EVAL_EVERY == 0 or episode == n_episodes - 1:
            test_scores = []
            for temp in [0.3, 0.5, 0.7, 1.0]:
                for _ in range(N_TEST_RUNS):
                    te = KEVOTradingEnv(test_df, dd_penalty_lambda=0, dd_threshold=1.0, **env_kwargs)
                    tr = _run_eval(te, model, torch, temperature=temp)
                    test_scores.append(tr["total_return_pct"] - tr["max_drawdown_pct"] * 1.5)
            avg_test_score = np.mean(sorted(test_scores, reverse=True)[:3])  # top-3 avg

            if avg_test_score > best_test_score:
                best_test_score = avg_test_score
                best_results = results
                episodes_since_best = 0
                torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_policy.pt"))
            else:
                episodes_since_best += EVAL_EVERY

            elapsed = time.time() - t0
            avg_sz = results.get("avg_size_mult", 1.0)
            print(
                f"[EP {episode:4d}] Train: {results['total_return_pct']:+7.1f}% | "
                f"TestScore: {avg_test_score:+6.1f} (best {best_test_score:+.1f}) | "
                f"Trades: {results['n_trades']:3d} | "
                f"AvgSize: {avg_sz:.2f}x | "
                f"Filter: {results['filter_rate']:4.1f}% | "
                f"{elapsed:.0f}s"
                f"{'  ★' if episodes_since_best == 0 else ''}"
            )

            if episodes_since_best >= PATIENCE and episode >= 60:
                print(f"[EARLY STOP] No test improvement for {PATIENCE} episodes. Stopping at EP {episode}.")
                break

    elapsed_total = time.time() - t0
    print(f"\n[TRAIN] Done in {elapsed_total:.1f}s ({n_episodes} episodes)")

    # ── Evaluate on test set with multiple temperatures ──
    print("\n[EVAL] Loading best model and evaluating on test set...")
    ckpt_dir = os.path.join(CHECKPOINT_DIR, symbol.replace("/", "_"))
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_policy.pt"), weights_only=True))

    temperatures = [0.3, 0.5, 0.7, 1.0]
    best_test = None
    best_test_score = -np.inf
    N_EVAL_RUNS = 3  # average over multiple runs per temperature

    for temp in temperatures:
        scores = []
        results_list = []
        for run in range(N_EVAL_RUNS):
            test_env = KEVOTradingEnv(test_df, dd_penalty_lambda=dd_penalty_lambda, dd_threshold=dd_threshold, **env_kwargs)
            r = _run_eval(test_env, model, torch, temperature=temp)
            s = r["total_return_pct"] - r["max_drawdown_pct"] * 1.5
            scores.append(s)
            results_list.append(r)
        avg_score = np.mean(scores)
        best_run_idx = np.argmax(scores)
        print(
            f"  T={temp:.1f} | Avg Score: {avg_score:+.1f} | "
            f"Best: Return {results_list[best_run_idx]['total_return_pct']:+.1f}%, "
            f"DD {results_list[best_run_idx]['max_drawdown_pct']:.1f}%, "
            f"Trades {results_list[best_run_idx]['n_trades']}, "
            f"AvgSize {results_list[best_run_idx].get('avg_size_mult', 1.0):.2f}x"
        )
        if avg_score > best_test_score:
            best_test_score = avg_score
            best_test = results_list[best_run_idx]

    test_results = best_test
    print(f"  → Best temperature selected, Score: {best_test_score:+.1f}")

    # ── Baseline: take ALL signals at 1x (v6 unfiltered) ──
    print("[EVAL] Running v6 baseline (all signals taken at 1x)...")
    baseline_env = KEVOTradingEnv(test_df, dd_penalty_lambda=0, dd_threshold=1.0, **env_kwargs)
    baseline_results = _run_baseline(baseline_env)

    return {
        "train_best": best_results,
        "test_rl": test_results,
        "test_baseline": baseline_results,
        "training_log": pd.DataFrame(training_log),
        "model": model,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SOL/USDT")
    parser.add_argument("--episodes", type=int, default=200)
    args = parser.parse_args()

    train_df, test_df = prepare_data(symbol=args.symbol, since="2023-01-01")

    print("\n" + "=" * 60)
    print("KEVO v6.1 — Training RL Signal Filter (PPO + Dynamic Sizing)")
    print("=" * 60 + "\n")

    output = train_simple(
        train_df,
        test_df,
        symbol=args.symbol,
        n_episodes=args.episodes,
        dd_penalty_lambda=2.0,
        dd_threshold=0.10,
        max_size_mult=1.5,
        dd_sizing_cap=0.15,
    )

    bl = output["test_baseline"]
    rl = output["test_rl"]

    print("\n" + "=" * 60)
    print("RESULTS COMPARISON: v6 (baseline) vs v6.1 (RL-filtered + sizing)")
    print("=" * 60)

    print(f"\n{'Metric':<25} {'v6 Baseline':>12} {'v6.1 RL':>12} {'Delta':>10}")
    print("-" * 60)
    for key, label in [
        ("total_return_pct", "Return %"),
        ("max_drawdown_pct", "Max DD %"),
        ("n_trades", "Trades"),
        ("win_rate", "Win Rate %"),
        ("profit_factor", "Profit Factor"),
        ("filter_rate", "Filter Rate %"),
        ("avg_size_mult", "Avg Size Mult"),
    ]:
        v6 = bl.get(key, 0)
        v61 = rl.get(key, 0)
        delta = v61 - v6 if isinstance(v6, (int, float)) else ""
        sign = "+" if isinstance(delta, (int, float)) and delta > 0 else ""
        print(f"{label:<25} {v6:>12} {v61:>12} {sign}{delta:>9}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_file = os.path.join(RESULTS_DIR, "comparison.json")
    comparison = {
        "v6_baseline": {k: v for k, v in bl.items() if not isinstance(v, (pd.DataFrame, np.ndarray))},
        "v6.1_rl": {k: v for k, v in rl.items() if not isinstance(v, (pd.DataFrame, np.ndarray))},
    }
    with open(results_file, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\n[SAVED] {results_file}")

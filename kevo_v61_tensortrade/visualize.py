"""
KEVO v6.1 — Visualization
Full interactive charts: equity curve, drawdown, trades overlay, comparison v6 vs v6.1.
"""

import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")


def plot_equity_comparison(
    baseline_results: dict,
    rl_results: dict,
    title: str = "KEVO v6 vs v6.1 — Equity Curve",
    save: bool = True,
):
    """Plot equity curves side by side with drawdown overlay."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.7, 0.3],
        subplot_titles=["Equity Curve", "Drawdown"],
    )

    # Equity curves
    eq_bl = baseline_results["equity_curve"]
    eq_rl = rl_results["equity_curve"]

    fig.add_trace(
        go.Scatter(
            y=eq_bl, name="v6 Baseline",
            line=dict(color="#F44336", width=2),
            opacity=0.8,
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            y=eq_rl, name="v6.1 RL-Filtered",
            line=dict(color="#00E676", width=2),
        ),
        row=1, col=1,
    )

    # Drawdown curves
    dd_bl = baseline_results["dd_curve"] * 100
    dd_rl = rl_results["dd_curve"] * 100

    fig.add_trace(
        go.Scatter(
            y=-dd_bl, name="DD v6",
            fill="tozeroy",
            fillcolor="rgba(244,67,54,0.2)",
            line=dict(color="#F44336", width=1),
        ),
        row=2, col=1,
    )
    fig.add_trace(
        go.Scatter(
            y=-dd_rl, name="DD v6.1",
            fill="tozeroy",
            fillcolor="rgba(0,230,118,0.2)",
            line=dict(color="#00E676", width=1),
        ),
        row=2, col=1,
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        template="plotly_dark",
        height=700,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_yaxes(title_text="Equity (€)", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig.update_xaxes(title_text="Bar", row=2, col=1)

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "equity_comparison.html")
        fig.write_html(path)
        print(f"[VIZ] Saved: {path}")

    fig.show()
    return fig


def plot_trades_on_chart(
    df: pd.DataFrame,
    results: dict,
    title: str = "KEVO v6.1 — Trades on Chart",
    save: bool = True,
):
    """Plot OHLC chart with trade entries/exits and EMAs."""
    trades_df = results.get("trades", pd.DataFrame())

    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.6, 0.2, 0.2],
        subplot_titles=["Price + Trades", "MACD", "ADX"],
    )

    # Candlestick
    fig.add_trace(
        go.Candlestick(
            open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="SOL/USDT",
            increasing_line_color="#00E676",
            decreasing_line_color="#F44336",
        ),
        row=1, col=1,
    )

    # EMAs
    for col, color, name in [
        ("ema20", "#FFD700", "EMA20"),
        ("ema50", "#FF6B35", "EMA50"),
    ]:
        if col in df.columns:
            fig.add_trace(
                go.Scatter(y=df[col], name=name, line=dict(color=color, width=1), opacity=0.7),
                row=1, col=1,
            )

    # Trade markers
    if len(trades_df) > 0:
        # Entries
        for _, trade in trades_df.iterrows():
            entry_bar = int(trade["entry_bar"])
            exit_bar = int(trade["exit_bar"])
            is_long = trade["side"] == 1
            is_win = trade["pnl"] > 0

            marker_color = "#00E676" if is_win else "#F44336"
            entry_symbol = "triangle-up" if is_long else "triangle-down"

            fig.add_trace(
                go.Scatter(
                    x=[entry_bar], y=[trade["entry_price"]],
                    mode="markers",
                    marker=dict(symbol=entry_symbol, size=10, color=marker_color),
                    name=f"{'L' if is_long else 'S'} {trade['pnl']:+.2f}€",
                    showlegend=False,
                    hovertext=f"{'LONG' if is_long else 'SHORT'} | PnL: {trade['pnl']:+.2f}€ | {trade['reason']}",
                ),
                row=1, col=1,
            )

            # Exit marker
            fig.add_trace(
                go.Scatter(
                    x=[exit_bar], y=[trade["exit_price"]],
                    mode="markers",
                    marker=dict(symbol="x", size=8, color=marker_color),
                    showlegend=False,
                ),
                row=1, col=1,
            )

    # MACD
    if "macd_hist" in df.columns:
        colors = ["#00E676" if v >= 0 else "#F44336" for v in df["macd_hist"]]
        fig.add_trace(
            go.Bar(y=df["macd_hist"], name="MACD Hist", marker_color=colors, opacity=0.6),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(y=df["macd_line"], name="MACD", line=dict(color="#2196F3", width=1)),
            row=2, col=1,
        )
        fig.add_trace(
            go.Scatter(y=df["macd_signal"], name="Signal", line=dict(color="#FF9800", width=1)),
            row=2, col=1,
        )

    # ADX
    if "adx" in df.columns:
        fig.add_trace(
            go.Scatter(y=df["adx"], name="ADX", line=dict(color="#9C27B0", width=2)),
            row=3, col=1,
        )
        fig.add_hline(y=20, line_dash="dash", line_color="gray", opacity=0.5, row=3, col=1)

    fig.update_layout(
        title=dict(text=title, font=dict(size=18)),
        template="plotly_dark",
        height=900,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "trades_chart.html")
        fig.write_html(path)
        print(f"[VIZ] Saved: {path}")

    fig.show()
    return fig


def plot_training_progress(training_log: pd.DataFrame, save: bool = True):
    """Plot training metrics over episodes."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=["Return %", "Max Drawdown %", "Score (Return - 2×DD)", "Filter Rate %"],
        vertical_spacing=0.12,
        horizontal_spacing=0.1,
    )

    # Smoothed curves
    window = max(len(training_log) // 20, 5)

    for col_name, row, col, color in [
        ("return", 1, 1, "#00E676"),
        ("max_dd", 1, 2, "#F44336"),
        ("score", 2, 1, "#2196F3"),
        ("filter_rate", 2, 2, "#FFD700"),
    ]:
        # Raw
        fig.add_trace(
            go.Scatter(
                x=training_log["episode"], y=training_log[col_name],
                mode="lines", opacity=0.2, line=dict(color=color, width=1),
                showlegend=False,
            ),
            row=row, col=col,
        )
        # Smoothed
        smoothed = training_log[col_name].rolling(window, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=training_log["episode"], y=smoothed,
                mode="lines", line=dict(color=color, width=2),
                name=col_name,
            ),
            row=row, col=col,
        )

    fig.update_layout(
        title=dict(text="KEVO v6.1 — Training Progress", font=dict(size=18)),
        template="plotly_dark",
        height=600,
        showlegend=False,
    )

    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "training_progress.html")
        fig.write_html(path)
        print(f"[VIZ] Saved: {path}")

    fig.show()
    return fig


def print_comparison_table(baseline: dict, rl: dict):
    """Print a formatted comparison table to console."""
    print("\n" + "=" * 65)
    print("  KEVO v6 (Baseline) vs v6.1 (RL-Filtered) — Test Set")
    print("=" * 65)

    metrics = [
        ("Total Return %", "total_return_pct", False),
        ("Max Drawdown %", "max_drawdown_pct", True),
        ("Trades", "n_trades", None),
        ("Wins", "n_wins", None),
        ("Losses", "n_losses", None),
        ("Win Rate %", "win_rate", False),
        ("Profit Factor", "profit_factor", False),
        ("Final Equity €", "final_equity", False),
        ("Signals Seen", "signals_seen", None),
        ("Signals Taken", "signals_taken", None),
        ("Signals Skipped", "signals_skipped", None),
        ("Filter Rate %", "filter_rate", None),
    ]

    print(f"\n  {'Metric':<22} {'v6':>10} {'v6.1':>10} {'Delta':>10}")
    print("  " + "-" * 55)

    for label, key, lower_is_better in metrics:
        v6 = baseline.get(key, "—")
        v61 = rl.get(key, "—")
        if isinstance(v6, (int, float)) and isinstance(v61, (int, float)):
            delta = v61 - v6
            sign = "+" if delta > 0 else ""
            # Color hint
            if lower_is_better is True:
                indicator = "✓" if delta < 0 else "✗"
            elif lower_is_better is False:
                indicator = "✓" if delta > 0 else "✗"
            else:
                indicator = " "
            print(f"  {label:<22} {v6:>10} {v61:>10} {sign}{delta:>8.1f} {indicator}")
        else:
            print(f"  {label:<22} {v6:>10} {v61:>10}")

    print()

"""
Backtest engine for ptbn walk-forward model outputs.

Pure pandas/numpy, no DB access. Takes a price frame plus the fold results
produced by train_lr_walk_forward / train_rf_walk_forward and answers one
question: does acting on the model's most confident bars make money after costs,
and is that better than chance?

Trade rule (mirrors the label in labeling.py so the backtest tests what the
model was trained to predict):
  - signal at bar i (features known at close of bar i)
  - fill at close of bar i + entry_delay (conservative: the loader only has closes)
  - take profit at entry + tp_atr * ATR[i]   (checked on closes, like the label)
  - optional stop at entry - sl_atr * ATR[i] (checked on closes)
  - otherwise time exit at close of bar entry + horizon
  - costs: (fee_bps + slippage_bps) per side, charged on both sides
  - one position at a time (no overlapping trades)
  - windows containing timestamp gaps are skipped

Signal threshold is causal: for each fold, the cut-off at bar t is the
(1 - top_frac) quantile of the out-of-sample probabilities seen BEFORE t in
that fold. The first `warmup` bars of each fold never trade.

Null model: circularly shift each fold's signal by a random offset. That keeps
the signal's clustering and frequency but breaks its alignment with prices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

REASON_TIME, REASON_TP, REASON_SL = 0, 1, 2


@dataclass(frozen=True)
class BacktestConfig:
    horizon: int = 15            # max holding period in bars (label N_CANDLES_AHEAD)
    tp_atr: float = 1.0          # take-profit distance in ATRs (label ATR_MULTIPLIER)
    sl_atr: float | None = 1.0   # stop distance in ATRs; None = no stop
    entry_delay: int = 1         # bars between signal and fill
    fee_bps: float = 10.0        # per side (about Binance spot taker)
    slippage_bps: float = 1.0    # per side
    top_frac: float = 0.10       # act on the top X fraction of confidence
    warmup: int = 200            # bars per fold used only to learn the threshold
    max_gap_minutes: float = 3.0  # tolerated slack, same as labeling.py

    @property
    def round_trip_cost_bps(self) -> float:
        return 2.0 * (self.fee_bps + self.slippage_bps)


# --------------------------------------------------------------------------
# per-bar outcomes: "if a trade were entered off bar i, how would it end?"
# --------------------------------------------------------------------------
def compute_bar_outcomes(prices: pd.DataFrame, cfg: BacktestConfig) -> dict[str, np.ndarray]:
    for col in ("timestamp", "close", "atr"):
        if col not in prices:
            raise ValueError(f"prices must contain '{col}'")

    close = prices["close"].to_numpy(float)
    atr = prices["atr"].to_numpy(float)
    ts = pd.to_datetime(prices["timestamp"]).to_numpy("datetime64[ns]").astype("int64")
    n, H, d = len(close), cfg.horizon, cfg.entry_delay

    pad = np.concatenate([close, np.full(d + H, np.nan)])
    entry = pad[d:d + n]
    fut = np.stack([pad[d + h: d + h + n] for h in range(1, H + 1)], axis=1)  # (n, H)

    tp_px = entry + cfg.tp_atr * atr
    hit_tp = fut >= tp_px[:, None]
    first_tp = np.where(hit_tp.any(axis=1), hit_tp.argmax(axis=1), H)

    if cfg.sl_atr is None:
        first_sl = np.full(n, H)
    else:
        sl_px = entry - cfg.sl_atr * atr
        hit_sl = fut <= sl_px[:, None]
        first_sl = np.where(hit_sl.any(axis=1), hit_sl.argmax(axis=1), H)

    exit_h = np.minimum(first_tp, first_sl)
    reason = np.full(n, REASON_TIME)
    reason[(first_tp < first_sl) & (first_tp < H)] = REASON_TP
    reason[(first_sl < first_tp) & (first_sl < H)] = REASON_SL
    exit_h = np.where(exit_h >= H, H - 1, exit_h)  # time exit at last bar of window

    rows = np.arange(n)
    exit_px = fut[rows, exit_h]
    gross_bps = (exit_px / entry - 1.0) * 1e4
    exit_pos = rows + d + exit_h + 1

    # validity: full forward window exists and no timestamp gaps
    in_range = rows + d + H < n
    j = np.where(in_range, rows + d + H, 0)
    k = np.where(in_range, rows + d, 0)
    span_min = (ts[j] - ts[k]) / 6e10
    lag_min = (ts[k] - ts[rows]) / 6e10
    ok = (
        in_range
        & (span_min <= H + cfg.max_gap_minutes)
        & (lag_min <= d + cfg.max_gap_minutes)
        & np.isfinite(entry)
        & np.isfinite(atr)
        & np.isfinite(gross_bps)
    )
    exit_pos = np.where(ok, exit_pos, 0)

    return {
        "ok": ok,
        "gross_bps": gross_bps,
        "net_bps": gross_bps - cfg.round_trip_cost_bps,
        "exit_pos": exit_pos,
        "reason": reason,
    }


# --------------------------------------------------------------------------
# signal + trade selection
# --------------------------------------------------------------------------
def causal_top_signal(proba: np.ndarray, cfg: BacktestConfig) -> np.ndarray:
    """True where proba is in the top `top_frac` of probabilities seen strictly before."""
    s = pd.Series(np.asarray(proba, float))
    thr = s.expanding(min_periods=cfg.warmup).quantile(1.0 - cfg.top_frac).shift(1)
    return ((s >= thr) & thr.notna()).to_numpy()


def select_trades(sig_pos: np.ndarray, exit_pos: np.ndarray, entry_delay: int) -> np.ndarray:
    """Greedy non-overlapping selection: skip signals while a position is open."""
    chosen: list[int] = []
    free_from = -(10 ** 9)
    for p in sig_pos:
        if p < free_from:
            continue
        chosen.append(int(p))
        free_from = exit_pos[p] - entry_delay + 1  # next entry must be after this exit
    return np.asarray(chosen, dtype=int)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def _summarize(net: np.ndarray, gross: np.ndarray, reasons: np.ndarray,
               hold_bars: float, n_oos_bars: int) -> dict[str, Any]:
    n = len(net)
    if n == 0:
        return {"n_trades": 0}
    mean_net = float(net.mean())
    std = float(net.std(ddof=1)) if n > 1 else float("nan")
    cum = np.cumsum(net)
    dd = cum - np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return {
        "n_trades": int(n),
        "mean_gross_bps": float(gross.mean()),
        "mean_net_bps": mean_net,
        "median_net_bps": float(np.median(net)),
        "t_stat_net": float(mean_net / (std / np.sqrt(n))) if n > 1 and std > 0 else None,
        "win_rate_net": float((net > 0).mean()),
        "tp_rate": float((reasons == REASON_TP).mean()),
        "sl_rate": float((reasons == REASON_SL).mean()),
        "time_exit_rate": float((reasons == REASON_TIME).mean()),
        "total_net_bps": float(net.sum()),
        "max_drawdown_bps": float(dd.min()),
        "exposure": float(hold_bars / max(n_oos_bars, 1)),
        "breakeven_fee_bps_per_side": float(gross.mean() / 2.0),
    }


# --------------------------------------------------------------------------
# main entry point
# --------------------------------------------------------------------------
def run_backtest(
    prices: pd.DataFrame,
    fold_results: list[dict],
    cfg: BacktestConfig,
    n_perm: int = 300,
    seed: int = 0,
) -> dict[str, Any]:
    """
    prices: frame with unique index and columns timestamp, close, atr (use
            build_training_dataset(..., include_label=False) then reset_index(drop=True)).
    fold_results: output of train_lr_walk_forward / train_rf_walk_forward
                  (needs fold, test_index, y_pred_proba).
    """
    if not prices.index.is_unique:
        raise ValueError("prices.index must be unique (call reset_index(drop=True))")

    oc = compute_bar_outcomes(prices, cfg)
    ts = pd.to_datetime(prices["timestamp"]).to_numpy("datetime64[ns]")
    d, H = cfg.entry_delay, cfg.horizon

    folds = []
    for fr in fold_results:
        pos = prices.index.get_indexer(fr["test_index"])
        if (pos < 0).any():
            raise ValueError("test_index contains labels missing from prices")
        sig = causal_top_signal(fr["y_pred_proba"], cfg)
        folds.append({"fold": fr["fold"], "pos": pos, "sig": sig})

    trade_frames, fold_rows = [], []
    all_net, all_gross, all_reason, hold_total, n_oos = [], [], [], 0.0, 0
    for f in folds:
        usable = f["pos"][f["sig"] & oc["ok"][f["pos"]]]
        ch = select_trades(usable, oc["exit_pos"], d)
        n_oos += len(f["pos"])
        if len(ch):
            hold = (oc["exit_pos"][ch] - (ch + d) + 1).sum()
            hold_total += hold
            all_net.append(oc["net_bps"][ch])
            all_gross.append(oc["gross_bps"][ch])
            all_reason.append(oc["reason"][ch])
            trade_frames.append(pd.DataFrame({
                "fold": f["fold"],
                "signal_time": ts[ch],
                "entry_time": ts[ch + d],
                "exit_time": ts[oc["exit_pos"][ch]],
                "gross_bps": oc["gross_bps"][ch],
                "net_bps": oc["net_bps"][ch],
                "exit_reason": np.array(["time", "tp", "sl"])[oc["reason"][ch]],
            }))
        fold_rows.append({
            "fold": f["fold"],
            "n_signal_bars": int(f["sig"].sum()),
            "n_trades": int(len(ch)),
            "mean_net_bps": float(oc["net_bps"][ch].mean()) if len(ch) else None,
        })

    net = np.concatenate(all_net) if all_net else np.array([])
    gross = np.concatenate(all_gross) if all_gross else np.array([])
    reasons = np.concatenate(all_reason) if all_reason else np.array([], dtype=int)
    summary = _summarize(net, gross, reasons, hold_total, n_oos)

    # baselines
    oos_pos = np.concatenate([f["pos"] for f in folds])
    oos_ok = oos_pos[oc["ok"][oos_pos]]
    close = prices["close"].to_numpy(float)
    summary["baseline_all_bars_mean_gross_bps"] = float(oc["gross_bps"][oos_ok].mean())
    summary["baseline_all_bars_mean_net_bps"] = float(oc["net_bps"][oos_ok].mean())
    summary["baseline_buy_hold_net_bps"] = float(
        (close[oos_pos.max()] / close[oos_pos.min()] - 1.0) * 1e4 - cfg.round_trip_cost_bps
    )

    # permutation test (circular shift of each fold's signal)
    if len(net) and n_perm > 0:
        rng = np.random.default_rng(seed)
        null = []
        for _ in range(n_perm):
            nets = []
            for f in folds:
                m = len(f["sig"])
                if m <= 4 * H:
                    continue
                rolled = np.roll(f["sig"], int(rng.integers(2 * H, m - 2 * H)))
                p = f["pos"][rolled & oc["ok"][f["pos"]]]
                nets.append(oc["net_bps"][select_trades(p, oc["exit_pos"], d)])
            allnet = np.concatenate(nets) if nets else np.array([])
            if len(allnet):
                null.append(allnet.mean())
        null = np.asarray(null)
        if len(null):
            summary["perm_n"] = int(len(null))
            summary["perm_null_mean_net_bps"] = float(null.mean())
            summary["perm_null_p05_p95_bps"] = [float(np.percentile(null, 5)),
                                               float(np.percentile(null, 95))]
            summary["perm_p_value"] = float((1 + (null >= summary["mean_net_bps"]).sum()) / (1 + len(null)))

    return {
        "config": asdict(cfg),
        "summary": summary,
        "per_fold": fold_rows,
        "trades": pd.concat(trade_frames, ignore_index=True) if trade_frames else pd.DataFrame(),
    }

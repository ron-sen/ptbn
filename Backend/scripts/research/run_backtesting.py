"""
Runs the walk-forward LR and RF models through the backtest engine.

Place at   Backend/scripts/research/run_backtest.py
Engine at  Backend/app/ml/backtest/engine.py   (add an empty __init__.py there
           if your other app/ml packages have one)

Run from Backend/ with the DB reachable from your machine, e.g. in PowerShell:
    $env:DATABASE_URL = "postgresql+asyncpg://postgres:<password>@localhost:5433/sentrix"
    python scripts/research/run_backtest.py
"""

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# make `app` importable no matter where this is launched from
_here = Path(__file__).resolve()
for _parent in _here.parents:
    if (_parent / "app").is_dir():
        sys.path.insert(0, str(_parent))
        break

import pandas as pd

from app.db.connection import get_celery_sessionmaker
from app.ml.ml_models.dataset import (
    ATR_MULTIPLIER,
    N_CANDLES_AHEAD,
    build_training_dataset,
)
from app.ml.ml_models.labeling import compute_forward_return_label
from app.ml.ml_models.train_lr import train_lr_walk_forward
from app.ml.ml_models.train_rf import train_rf_walk_forward
from app.ml.backtesting.engine import BacktestConfig, run_backtest

ASSET_ID = 1

TOP_FRACS = (0.05, 0.10, 0.20)
# name -> (fee_bps per side, slippage_bps per side)
COST_SCENARIOS = {
    "zero_cost": (0.0, 0.0),
    "maker_2bps": (2.0, 0.5),
    "taker_10bps": (10.0, 1.0),
}
N_PERM = 200
PRIMARY = (0.10, "taker_10bps")  # trades CSV saved for this scenario


async def load_prices() -> pd.DataFrame:
    engine, session_factory = get_celery_sessionmaker()
    async with session_factory() as db:
        prices = await build_training_dataset(db, asset_id=ASSET_ID, include_label=False)
    await engine.dispose()
    return prices.reset_index(drop=True)  # unique 0..n-1 index = positions


def build_labeled(prices: pd.DataFrame) -> pd.DataFrame:
    labels = compute_forward_return_label(
        prices, n_candles_ahead=N_CANDLES_AHEAD, atr_multiplier=ATR_MULTIPLIER
    )
    df = prices.assign(label=labels).dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    return df[["timestamp", "rsi", "ppo", "atr_pct", "label"]]  # index kept = prices positions


async def main():
    prices = await load_prices()
    df = build_labeled(prices)

    atr_bps = float((prices["atr"] / prices["close"] * 1e4).median())
    print(f"\nbars: {len(prices)}  labeled rows: {len(df)}")
    print(f"median ATR: {atr_bps:.1f} bps of price")
    for name, (fee, slip) in COST_SCENARIOS.items():
        print(f"  round-trip cost [{name}]: {2 * (fee + slip):.1f} bps")
    print("A trade that hits a 1-ATR take-profit earns about the median ATR above, before costs.\n")

    models = {
        "LR": train_lr_walk_forward(df),
        "RF": train_rf_walk_forward(df),
    }

    rows, primary_trades = [], {}
    for model_name, folds in models.items():
        for top_frac in TOP_FRACS:
            for scen, (fee, slip) in COST_SCENARIOS.items():
                cfg = BacktestConfig(
                    horizon=N_CANDLES_AHEAD,
                    tp_atr=ATR_MULTIPLIER,
                    top_frac=top_frac,
                    fee_bps=fee,
                    slippage_bps=slip,
                )
                res = run_backtest(prices, folds, cfg, n_perm=N_PERM)
                s = res["summary"]
                rows.append({
                    "model": model_name,
                    "top_frac": top_frac,
                    "costs": scen,
                    "n_trades": s.get("n_trades", 0),
                    "tp_rate": s.get("tp_rate"),
                    "gross_bps": s.get("mean_gross_bps"),
                    "net_bps": s.get("mean_net_bps"),
                    "all_bars_gross_bps": s.get("baseline_all_bars_mean_gross_bps"),
                    "perm_p": s.get("perm_p_value"),
                    "max_dd_bps": s.get("max_drawdown_bps"),
                    "summary": s,
                    "per_fold": res["per_fold"],
                })
                if (top_frac, scen) == PRIMARY and len(res["trades"]):
                    primary_trades[model_name] = res["trades"]

    table = pd.DataFrame(rows)
    show = table.drop(columns=["summary", "per_fold"])
    with pd.option_context("display.width", 200, "display.max_columns", None,
                           "display.float_format", "{:.3f}".format):
        print(show.to_string(index=False))

    print(
        "\nHow to read this: 'gross_bps' vs 'all_bars_gross_bps' is the model's selection edge "
        "(before costs). 'perm_p' is the chance a shifted random signal does at least as well. "
        "18 configs were tried, so treat any single p-value below ~0.05 as a lead, not a result."
    )

    out_dir = _here.parent / "results"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    with open(out_dir / f"backtest_{stamp}.json", "w") as f:
        json.dump(
            {
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "asset_id": ASSET_ID,
                "n_bars": int(len(prices)),
                "median_atr_bps": atr_bps,
                "n_perm": N_PERM,
                "results": rows,
            },
            f, indent=2, default=str,
        )
    for model_name, trades in primary_trades.items():
        trades.to_csv(out_dir / f"trades_{model_name}_{stamp}.csv", index=False)
    print(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    asyncio.run(main())

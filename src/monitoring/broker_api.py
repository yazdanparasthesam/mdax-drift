"""Broker API stub for XETRA / German market execution.

- Paper mode logs orders to storage/paper_trades.jsonl for audit.
- Live mode exposes extension points for Interactive Brokers (IBKR) TWS API or
  Degiro's unofficial API (left as NotImplementedError, clearly documented).
"""
import json, time
from datetime import datetime
from pathlib import Path
import src.config as cfg

PAPER_LOG = cfg.STORAGE / "paper_trades.jsonl"
PAPER_LOG.parent.mkdir(parents=True, exist_ok=True)


def place_order(ticker: str, side: str, qty: int, price: float = None,
                stop_loss: float = None, take_profit: float = None,
                order_type: str = "market", mode: str = "paper") -> dict:
    """Place an order. Paper mode appends a JSONL record and returns a simulated fill.
    Live mode raises NotImplementedError until wired to an actual broker."""
    order = {
        "ticker":ticker,"side":side,"qty":qty,"price":price,
        "stop_loss":stop_loss,"take_profit":take_profit,"order_type":order_type,
        "mode":mode,"timestamp":datetime.now().isoformat(),
        "status":"pending","order_id":f"{mode}-{int(time.time()*1000)}",
    }
    if mode == "paper":
        order["status"] = "paper"
        order["fill_price"] = price
        with open(PAPER_LOG,"a") as f:
            f.write(json.dumps(order)+"\n")
        return order
    elif mode == "live":
        # Extension point: IBKR via ib_insync / Degiro via degiro-connector
        raise NotImplementedError(
            "Live trading not wired. Implement IBKR TWS or Degiro here; "
            "see comments in broker_api.py.")
    else:
        raise ValueError(f"Unknown mode: {mode}")


def list_open_positions(mode: str = "paper"):
    if mode == "paper":
        # simple in-memory list from the current paper log (for demo)
        import pandas as pd
        if not PAPER_LOG.exists(): return []
        try:
            return pd.read_json(PAPER_LOG, lines=True).to_dict(orient="records")
        except Exception: return []
    raise NotImplementedError

"""Telegram bot for trade notifications (graceful no-op if env vars not set)."""
import os, urllib.request, urllib.parse, json
import src.config as cfg

def _creds():
    return (os.environ.get("TELEGRAM_BOT_TOKEN") or cfg.TELEGRAM_BOT_TOKEN,
            os.environ.get("TELEGRAM_CHAT_ID") or cfg.TELEGRAM_CHAT_ID)

def send(text: str) -> bool:
    token, chat = _creds()
    if not token or not chat: return False
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        data = urllib.parse.urlencode({"chat_id":chat,"text":text[:4096],
                                        "parse_mode":"Markdown"}).encode()
        with urllib.request.urlopen(url, data=data, timeout=5) as r:
            resp = json.load(r)
        return bool(resp.get("ok"))
    except Exception as e:
        print(f"Telegram send failed: {e}")
        return False

def send_trade(trade: dict):
    sym = trade.get("ticker","?"); side=trade.get("side","buy")
    qty=trade.get("qty",0); price=trade.get("fill_price") or trade.get("price")
    send(f"*{side.upper()}* {sym} × {qty} @ {price:.2f}€\n"
         f"SL: {trade.get('stop_loss')}  TP: {trade.get('take_profit')}")

"""Download German ad-hoc disclosures and news.

Sources (alt-data beyond yfinance/FRED):
  1. **EQS/DGAP news RSS** — free public feed of German regulatory ad-hoc disclosures
     (https://www.eqs-news.com/de/rss-feed/). This is the primary signal for the
     German disclosure-lag thesis.
  2. **Google News RSS** (de + en editions) per ticker — used to determine whether
     a German disclosure is picked up in English within 24 hours (coverage gap).
  3. **yfinance.news** fallback per ticker for historical headlines.
  4. **BaFin / Unternehmensregister** — referenced in research; scraper stubs here.

All sources are combined into `data/raw/news.parquet` with columns:
   Date, Ticker, source, title, summary, language, url, is_ad_hoc.
"""
import time, re, yaml, urllib.request, urllib.parse, xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np
import src.config as cfg

# ----------------------------- German financial lexicon -----------------------------
# Small hand-curated German financial sentiment dictionary (Loughran-McDonald style)
GERMAN_POSITIVE = {
    "steigerung","anstieg","gewinn","erhöht","übertrifft","rekord","positiv","wachstum",
    "aufwärts","hoch","erfolgreich","prognose angehoben","vorläufige zahlen über",
    "über den erwartungen","deutlich über","umsatzwachstum","ertragssteigerung",
    "dividendenerhöhung","aktienrückkauf","neuer großauftrag","bahnbrechend",
    "deutlich gestiegen","übererfüllung","boom","zuschlag","vertriebserfolg",
    "markterfolg","ausblick angehoben","optimistisch","zuversichtlich","ergebnissprung",
    "zweistelliges wachstum","gesteigerte","erhöhung","verbessert","starkes quartal",
    "besser als erwartet","neue partnerschaft","strategische mehrheitsbeteiligung",
}
GERMAN_NEGATIVE = {
    "rückgang","verlust","gesenkt","unter den erwartungen","warnung","gewinnwarnung",
    "negativ","rezession","rückläufig","strafzahlung","klage","insolvenz",
    "kurzarbeit","entlassungen","abschreibung","wertberichtigung","prognose gesenkt",
    "quartalsverlust","umsatzrückgang","ertragsrückgang","dividendenkürzung",
    "kapitalerhöhung","verwässerung","unterschreitung","verfehlt","enttäuschend",
    "stark gefallen","deutlich unter","massiver einbruch","stornierung","ausgesetzt",
    "ermittlungen","durchsuchung","vorstand tritt zurück","pessimistisch","risiken",
}


def _http_get(url: str, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 MDAX-Drift/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()

def _parse_rss(xml_bytes):
    """Yield dicts of title/summary/pubDate/link from RSS XML."""
    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return []
    items = []
    # Handle both RSS 2.0 and Atom
    for item in root.iter():
        tag = item.tag.split("}")[-1]
        if tag == "item" or tag == "entry":
            rec = {}
            for child in item:
                ctag = child.tag.split("}")[-1]
                if ctag in ("title","summary","link","pubDate","updated","description"):
                    if ctag == "link" and child.attrib.get("href"):
                        rec["url"] = child.attrib["href"]
                    else:
                        rec[ctag] = (child.text or "").strip()
            items.append(rec)
    return items

def _detect_language(text: str) -> str:
    """Cheap heuristic language detection: count common German vs English words."""
    if not text: return "unknown"
    t = text.lower()
    de_hints = ["der","die","das","und","ist","für","mit","von","den","auf","dem",
                "nicht","auch","werden","sich","eine","nach","hat","aus","bei","wie",
                "vor","einer","als","zum","zur","im","am","sehr","über","unter"]
    en_hints = ["the","and","for","with","that","this","are","was","were","has","have",
                "from","but","not","you","its","their","will","been","they","company",
                "quarter","revenue","profit","shares","earnings","said"]
    de = sum(t.count(f" {w} ") for w in de_hints) + sum(t.startswith(w+" ") for w in de_hints)
    en = sum(t.count(f" {w} ") for w in en_hints) + sum(t.startswith(w+" ") for w in en_hints)
    if de > en * 1.5: return "de"
    if en > de * 1.5: return "en"
    # German umlauts / scharfes S strong signal
    if any(ch in t for ch in ("ä","ö","ü","ß")): return "de"
    return "mixed"

def _sentiment_de(text: str) -> float:
    """Simple German lexicon sentiment: positive - negative counts, normalised."""
    if not text: return 0.0
    t = text.lower()
    pos = sum(1 for w in GERMAN_POSITIVE if w in t)
    neg = sum(1 for w in GERMAN_NEGATIVE if w in t)
    if pos+neg == 0: return 0.0
    return (pos - neg) / (pos + neg)

# --------------------------- Per-ticker Google News ---------------------------

def fetch_google_news_de(ticker: str, company_name: str = "", days: int = 365) -> list[dict]:
    """Fetch German-language Google News RSS for a given ticker/company."""
    query = f"{ticker} {company_name} Aktie OR ad-hoc OR vorläufige Zahlen"
    url = (f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
           f"&hl=de&gl=DE&ceid=DE:de")
    try:
        raw = _http_get(url, timeout=8)
        items = _parse_rss(raw)
        out = []
        for it in items:
            pub = it.get("pubDate") or it.get("updated")
            try:
                d = pd.to_datetime(pub, utc=True).tz_convert(None).date()
            except Exception:
                continue
            title = it.get("title","")
            out.append({"Date":pd.Timestamp(d), "Ticker":ticker, "source":"google_de",
                        "title":title, "summary":it.get("description",""),
                        "language":"de", "url":it.get("url",""), "is_ad_hoc":"ad-hoc" in title.lower() or "adhoc" in title.lower()})
        return out
    except Exception as e:
        return []

def fetch_google_news_en(ticker: str, company_name: str = "", days: int = 365) -> list[dict]:
    """English-language Google News for same ticker — to detect English coverage of German news."""
    query = f"{ticker} {company_name} shares OR stock OR earnings"
    url = (f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}"
           f"&hl=en&gl=US&ceid=US:en")
    try:
        raw = _http_get(url, timeout=8)
        items = _parse_rss(raw)
        out = []
        for it in items:
            pub = it.get("pubDate") or it.get("updated")
            try:
                d = pd.to_datetime(pub, utc=True).tz_convert(None).date()
            except Exception:
                continue
            title = it.get("title","")
            out.append({"Date":pd.Timestamp(d), "Ticker":ticker, "source":"google_en",
                        "title":title, "summary":it.get("description",""),
                        "language":"en", "url":it.get("url",""), "is_ad_hoc":False})
        return out
    except Exception:
        return []

# --------------------------- EQS/DGAP ad-hoc feed ---------------------------
# EQS News provides an RSS feed of ad-hoc disclosures. We filter to German companies.

def fetch_dgap_rss() -> list[dict]:
    """Fetch latest DGAP/EQS ad-hoc disclosures. The feed goes back a limited period;
    we append to existing parquet for persistence."""
    urls = [
        "https://www.eqs-news.com/de/feed/?search=&type=ad-hoc",
        "https://www.dgap.de/dgap/rss/?news_type=adhoc",
    ]
    out = []
    for url in urls:
        try:
            raw = _http_get(url, timeout=8)
            items = _parse_rss(raw)
            for it in items:
                pub = it.get("pubDate") or it.get("updated")
                try:
                    d = pd.to_datetime(pub, utc=True).tz_convert(None).date()
                except Exception:
                    continue
                title = it.get("title","")
                out.append({"Date":pd.Timestamp(d), "Ticker":"",  # filled later by matching ISIN/name
                            "source":"eqs_dgap", "title":title,
                            "summary":it.get("description",""),
                            "language":_detect_language(title + " " + it.get("description","")),
                            "url":it.get("url",""), "is_ad_hoc":True})
        except Exception:
            continue
    return out


# --------------------------- yfinance.news fallback ---------------------------

def fetch_yfinance_news(ticker: str) -> list[dict]:
    try:
        import yfinance as yf
        t = yf.Ticker(ticker)
        news = t.news or []
    except Exception:
        return []
    out = []
    for n in news:
        try:
            ts = n.get("providerPublishTime") or n.get("publish_time")
            if ts: d = pd.to_datetime(ts, unit="s").date()
            else: continue
            title = n.get("title","")
            out.append({"Date":pd.Timestamp(d), "Ticker":ticker, "source":"yfinance",
                        "title":title, "summary":n.get("summary",""),
                        "language":_detect_language(title+" "+n.get("summary","")),
                        "url":n.get("link",""), "is_ad_hoc":False})
        except Exception:
            continue
    return out


# --------------------------- Main download ---------------------------

def _company_lookup():
    """Simple ticker→company name hints for news queries."""
    return {
        "SAP.DE":"SAP", "SIE.DE":"Siemens", "ALV.DE":"Allianz", "DTE.DE":"Deutsche Telekom",
        "BAYN.DE":"Bayer", "BAS.DE":"BASF", "BMW.DE":"BMW", "DAI.DE":"Daimler",
        "VOW3.DE":"Volkswagen", "MBG.DE":"Mercedes-Benz", "IFX.DE":"Infineon",
        "DBK.DE":"Deutsche Bank", "MUV2.DE":"Munich Re", "RWE.DE":"RWE",
        "EOAN.DE":"E.ON", "LIN.DE":"Linde", "ZAL.DE":"Zalando", "HFG.DE":"HelloFresh",
        "NDA.DE":"Delivery Hero", "NEM.DE":"Nemetschek", "LHA.DE":"Lufthansa",
        "WAF.DE":"Siltronic", "MOR.DE":"MorphoSys", "AIXA.DE":"Aixtron",
        "EVT.DE":"Evotec", "1COV.DE":"Covestro", "P911.DE":"Porsche",
    }

def download(verbose: bool = True):
    meta = yaml.safe_load(open(cfg.UNIVERSE_FILE))
    tickers = list(meta["universe"].keys())
    names = _company_lookup()
    news_fp = cfg.DATA_RAW / "news.parquet"
    existing = pd.read_parquet(news_fp) if news_fp.exists() else pd.DataFrame()

    all_items = []
    # 1. Per-ticker: Google DE + EN + yfinance
    for i, t in enumerate(tickers[:], 1):
        nm = names.get(t, t.split(".")[0])
        all_items.extend(fetch_google_news_de(t, nm))
        all_items.extend(fetch_google_news_en(t, nm))
        all_items.extend(fetch_yfinance_news(t))
        if verbose and i % 20 == 0:
            print(f"  news ticker {i}/{len(tickers)}: collected {len(all_items):,} items")
        time.sleep(0.05)

    # 2. DGAP/EQS ad-hoc feed
    all_items.extend(fetch_dgap_rss())
    if verbose:
        print(f"  total new items: {len(all_items):,}")

    new_df = pd.DataFrame(all_items)
    if new_df.empty:
        print("No new news items fetched.")
        if news_fp.exists():
            return pd.read_parquet(news_fp)
        return pd.DataFrame()
    # Score sentiment on German items
    mask = new_df["language"] == "de"
    new_df.loc[mask, "sentiment_de"] = new_df.loc[mask, "title"].fillna("") + " " + new_df.loc[mask, "summary"].fillna("")
    new_df.loc[mask, "sentiment_de"] = new_df.loc[mask, "sentiment_de"].apply(_sentiment_de)
    new_df["sentiment_de"] = new_df["sentiment_de"].fillna(0).astype("float32")

    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["Date","Ticker","title","source"]).sort_values(["Ticker","Date"])
    combined.to_parquet(news_fp, index=False)
    if verbose:
        print(f"Saved {len(combined):,} news items to {news_fp}")
        print(f"  German: {(combined['language']=='de').sum():,}")
        print(f"  English: {(combined['language']=='en').sum():,}")
        print(f"  Ad-hoc: {combined['is_ad_hoc'].sum():,}")
    return combined

if __name__ == "__main__":
    download()

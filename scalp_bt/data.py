"""데이터 받기: 야후 파이낸스 1시간봉(최근 약 2년) + 일봉. 코스피(.KS) 없으면 코스닥(.KQ) 자동 시도."""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).parent / "cache"
TZ = "Asia/Seoul"


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    idx = df.index
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    df.index = idx.tz_convert(TZ)
    df = df[(df["close"] > 0) & df["close"].notna()]
    return df[~df.index.duplicated(keep="last")].sort_index()


def _download(sym: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.Ticker(sym).history(period=period, interval=interval, auto_adjust=True, actions=False)
            return _clean(df)
        except Exception as e:  # 일시적 차단·네트워크 오류 재시도
            print(f"  {sym} {interval} 재시도 {attempt + 1}: {e}")
            time.sleep(3 * (attempt + 1))
    return pd.DataFrame()


def load(code: str, use_cache: bool = True):
    """반환: (1시간봉, 일봉, 야후 심볼) 또는 (None, None, None)."""
    CACHE.mkdir(exist_ok=True)
    today = dt.date.today().isoformat()
    f1, fd = CACHE / f"{code}_{today}_1h.csv", CACHE / f"{code}_{today}_1d.csv"
    if use_cache and f1.exists() and fd.exists():
        h1 = pd.read_csv(f1, index_col=0, parse_dates=True)
        d1 = pd.read_csv(fd, index_col=0, parse_dates=True)
        h1.index = pd.to_datetime(h1.index, utc=True).tz_convert(TZ)
        d1.index = pd.to_datetime(d1.index, utc=True).tz_convert(TZ)
        return h1, d1, code
    for suf in (".KS", ".KQ"):
        sym = code + suf
        h1 = _download(sym, "730d", "60m")
        if len(h1) < 300:
            continue
        d1 = _download(sym, "5y", "1d")
        if len(d1) < 150:
            continue
        # 장중 봉만 (09~15시)
        h1 = h1[(h1.index.hour >= 9) & (h1.index.hour <= 15)]
        h1.index = h1.index.floor("h")
        h1 = h1[~h1.index.duplicated(keep="last")]
        h1.to_csv(f1)
        d1.to_csv(fd)
        return h1, d1, sym
    return None, None, None


def read_universe(path: Path):
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        out.append((parts[0], parts[1] if len(parts) > 1 else parts[0]))
    return out
